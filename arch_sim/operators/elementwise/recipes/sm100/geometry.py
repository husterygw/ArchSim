"""Row CTAs for vLLM activations and flat grids for pointwise expressions."""

from arch_sim.operators.common import divup

# FP arithmetic and transcendentals per output, excluding index calculation.
OPS = {
    "add": (1, 0),
    "sigmoid_mul": (3, 1),
    "sigmoid_broadcast_mul": (3, 1),
    "silu_mul": (4, 1),
    "silu_mul_clamp": (7, 1),
    "swiglu_oai": (9, 1),
    "situ_mul": (10, 3),
}


def elementwise(g, op, backend, table):
    n, d = g.rows, g.width
    total = n * d
    alu, sfu = OPS[op]
    g.ops.update(alu=total * alu, exp2=total * sfu)
    broadcast = op == "sigmoid_broadcast_mul"
    g.read = g.tensor("x", n, d) + g.tensor("other", n, 1 if broadcast else d)
    g.write = g.tensor("out", n, d)
    if op == "add":
        g.grid(divup(total, 1024), 128, 16)
        g.route = "aten_add"
    elif backend == "inductor":
        observed = g.layout(table, op, str(d))
        span, threads, regs = observed[0] if observed else (256, 128, 16)
        g.grid(divup(total, span), threads, regs)
        g.route = "inductor_pointwise"
    else:
        packed = op.startswith("silu") and d % 8 == 0
        lanes = 8 if packed else 1
        g.grid(n, min(d // lanes, 1024), 27 if packed else 32)
        g.route = "vllm_packed" if packed else "vllm_scalar"
        g.serial_passes = divup(d, g.threads * lanes)
        # Instruction envelope from the local SM100 binary. The packed
        # path runs four paired BF16 lanes and interleaves integer moves.
        if packed:
            g.ops["issue_slots"] = total * (23 if op == "silu_mul_clamp" else 20)
        elif op == "situ_mul":
            # Both beta values positive. The positive-beta branch has a
            # 53-slot scalar tail (107..159) or two items in slots 196..295.
            g.ops["issue_slots"] = n * (64 * g.threads + divup(d, 2) * 100)
        elif op == "swiglu_oai":
            # 4-element vector loop and scalar tail.
            g.ops["issue_slots"] = n * (32 * g.threads + divup(d, 4) * 140)
            g.serial_passes = divup(d, 4 * g.threads)
        else:
            g.ops["issue_slots"] = 40 * total
