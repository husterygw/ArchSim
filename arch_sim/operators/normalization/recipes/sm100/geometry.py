"""Inductor row reduction and the two distinct Q/K fusion layouts."""

from arch_sim.hardware.arch.sm100.instructions import WARP_SIZE
from arch_sim.operators.common import Unsupported, divup
from arch_sim.operators.common.reduction import reduction


def norm(g, residual, gemma):
    n, d = g.rows, g.width
    streams = 1 + residual
    x = g.tensor("x", n, d)
    g.tensor("weight", d)
    if residual:
        g.tensor("residual", n, d)
        # The native Inductor graph returns two distinct allocations.
        g.tensor("residual_out", n, d)
    g.tensor("y", n, d)
    g.read = x * streams + 2 * d
    g.write = x * streams
    # A wide non-persistent reduction reloads its source in the output pass.
    wide = d > 256
    g.reload = x * streams if wide else 0
    threads = 512 if wide else 64
    packed = residual and d == 128
    regs = (40 if residual else 30) if d > 4096 else (30 if residual else 24)
    g.grid(divup(n, 32) if packed else n, threads, 144 if packed else regs)
    g.ops.update(reduction(n, d, threads, WARP_SIZE))
    g.ops["alu"] = n * d * (3 + gemma + residual) + 2 * n
    g.serial_passes = streams if wide else 0
    g.route = "inductor_row_reduce" if wide else "inductor_persistent"


def rotary(g, w, fused, table):
    h, k, d, r = [g.dim(w, key) for key in ("q_heads", "kv_heads", "head_dim", "rope_dim")]
    gate = w.get("copy_gate", False)
    if type(gate) != bool or h % k or r > d or r % 2 or (gate and not fused):
        raise ValueError("invalid Q/K head or rotary dimensions")
    if d not in (64, 128, 256) or (fused and not gate and (r != d or d != 128)):
        raise Unsupported("unsupported head size or ungated partial RoPE")
    n = g.rows
    heads = h + k
    g.width = heads * d
    g.tensor("qkv", n, (h * (1 + gate) + 2 * k) * d)
    g.tensor("cos_sin", n, r)
    g.tensor("positions", n, encoding="int64")
    g.read = n * (2 * r + 8)
    g.ops.update(alu=3 * n * heads * r, integer=n)
    if fused:
        g.read += g.tensor("weights", 2, d)
        g.ops["alu"] += n * heads * d * (3 + gate)
        g.ops.update(
            reduction(n * heads, d, max(1, d // 64) * 32 if gate else 32, WARP_SIZE, warp_only=not gate)
        )
        g.write = 2 * n * (heads + h * gate) * d
        if gate:
            g.tensor("q", n, h * d)
            g.tensor("k", n, k * d)
            g.tensor("gate", n, h * d)
            g.grid(n * heads, max(1, d // 64) * 32, 30)
            g.route = "triton_qk_gate"
            g.serial_passes = 4
        else:
            g.grid(divup(n * heads, 8), 256, 32)
            g.route = "trtllm_qk_rope"
            # Common path through the store at SASS slot 254, less the
            # alternate 128..192 branch. Eight heads share a block.
            g.ops["issue_slots"] = g.blocks * g.threads * (255 - 64)
            g.aliases["rotated_qk"] = "qkv"
        g.read += g.write
    elif w.get("backend", "inductor") == "inductor":
        # Compiled forward_static produces two consecutive output kernels.
        key = f"{h}_{k}_{d}_{r}"
        blocks = g.layout(table, "rope", key)
        qblock, kblock = blocks or [[256, 128, 32], [256, 128, 32]]
        g.grid(
            divup(n * h * d, qblock[0]) + divup(n * k * d, kblock[0]),
            max(qblock[1], kblock[1]),
            max(qblock[2], kblock[2]),
        )
        g.launches = 2
        g.route = "inductor_q_then_k"
        g.write = g.tensor("q", n, h * d) + g.tensor("k", n, k * d)
        g.read += g.write + n * (2 * r + 8)
    else:
        g.grid(n, min(512, h * r // 2), 31)
        g.write = 2 * n * heads * r
        g.read += g.write
        g.aliases["rotated_qk"] = "qkv"
        g.route = "rotary_embedding"
        g.serial_passes = divup(h * r, 2 * g.threads) + divup(k * r, 2 * g.threads)
        # Separate Q and K loops. Includes setup, index divmod and predicates.
        g.ops["issue_slots"] = n * sum(
            64 * min(g.threads, count * r // 2) + 32 * count * r // 2 for count in (h, k)
        )
    g.reload = 2 * n * r * (heads - 1)
