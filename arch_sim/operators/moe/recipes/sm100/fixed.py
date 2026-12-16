"""Rank-local grouped work, visitor order and graph activation/weight identity."""

from arch_sim.core.codec import digest
from arch_sim.core.plan import ComputePrecision, TaskProviderSpec
from arch_sim.core.validate import integer, require
from arch_sim.hardware.arch.sm100.instructions import MMA_BF16
from arch_sim.operators.common import Unsupported, amount, check_fields, divup, tensor
from arch_sim.operators.common.recipes.sm100.tiles import matmul
from arch_sim.operators.moe import LOCAL, execution, experts


def tiles(exps, n, order):
    def one(e, m, j):
        return [e["id"], e["weight"], m, j, min(128, e["rows"] - m * 128), min(64, n - j * 64)]

    if order == "interleaved":
        for m in range(divup(max(x["rows"] for x in exps), 128)):
            for j in range(divup(n, 64)):
                for e in exps:
                    if m * 128 < e["rows"]:
                        yield one(e, m, j)
    else:
        for e in exps:
            for m in range(divup(e["rows"], 128)):
                for j in range(divup(n, 64)):
                    yield one(e, m, j)


def geometry(q, boundary, sm):
    check_fields(
        q,
        "hidden_size intermediate_size histogram experts precision layout stage_shapes order mapping workers schedule cache banks execution local_assignments",
    )
    h, i = integer(q["hidden_size"]), integer(q["intermediate_size"])
    if q.get("precision", "bf16") != "bf16" or q.get("layout", "pointer_array") != "pointer_array":
        raise Unsupported("fixed grouped BF16 pointer array only")
    if boundary not in (LOCAL, "prepared_w13", "prepared_w2"):
        raise Unsupported("unverified MoE boundary")
    exps = experts(q)
    order, mapping = q.get("order", "expert"), q.get("mapping", "lookup")
    require(
        (order, mapping) in [("expert", "lookup"), ("expert", "indexed"), ("interleaved", "indexed")],
        "bad visitor",
    )
    schedule = q.get("schedule", "direct")
    require(schedule in ("direct", "static_strided"), "bad scheduler")
    workers = q.get("workers")
    if workers is not None:
        require(schedule == "static_strided" and integer(workers) <= sm, "bad worker count")
    valid = sum(e["rows"] for e in exps)
    require(integer(q.get("local_assignments", valid), 0) == valid, "assignment mismatch")
    allocated = sum(e["capacity"] for e in exps)
    mt = sum(divup(e["rows"], 128) for e in exps)
    weights = len({e["weight"] for e in exps})
    active = len({e["weight"] for e in exps if e["rows"]})
    stages = {}
    tensors = []
    dims = {"w13": (2 * i, h), "w2": (h, i)}
    for stage in dims if boundary == LOCAL else [boundary[9:]]:
        n, k = map(integer, q.get("stage_shapes", {}).get(stage, dims[stage]))
        if n % 8 or k % 8 or boundary == LOCAL and (n, k) != dims[stage]:
            raise Unsupported("invalid grouped dimensions")
        nt = divup(n, 64)
        count = mt * nt
        steps, issued, atoms = matmul(count, k)
        logical = 2 * valid * n * k
        stages[stage] = {
            "n": n,
            "k": k,
            "k_steps": steps,
            "tiles": count,
            "logical_flops": logical,
            "issued_flops": issued,
            "tensor_instructions": atoms,
            "smem_fill_bytes": count * steps * 192 * 64 * 2,
            "padded_rows": 128 * mt,
            "valid_geometry_ratio": logical / issued if issued else None,
            "storage_bytes": 2 * (allocated * k + weights * n * k + valid * n),
            "requested_bytes": 2 * k * (nt * valid + mt * n),
            "logical_weight_bytes": 2 * active * n * k,
            "output_bytes": 2 * valid * n,
        }
        tensors.extend(
            [
                tensor(stage + "_input", allocated, k),
                tensor(stage + "_weight", weights, n, k, layout="pointer_array"),
                tensor(stage + "_output", valid, n),
            ]
        )

    def total(key):
        return sum(x[key] for x in stages.values())

    work = amount(
        total("logical_flops"),
        total("issued_flops"),
        ctas=total("tiles"),
        assignments=valid,
        issued_mma=total("tensor_instructions"),
        requested_bytes=total("requested_bytes"),
        output_bytes=total("output_bytes"),
    )
    task_hash = digest([list(tiles(exps, x["n"], order)) for x in stages.values()])
    program = TaskProviderSpec(
        "moe.grouped",
        {
            "experts": exps,
            "stages": stages,
            "order": order,
            "mapping": mapping,
            "schedule": schedule,
            "workers": workers,
            "cache": q.get("cache", "hot"),
            "execution": execution(q),
            "task_hash": task_hash,
            "sm_count": sm,
            "resident_limit": 1,
            "tile": [128, 64, 64],
            "ring_stages": 2,
        },
    )
    return work, program, tuple(tensors), ComputePrecision(MMA_BF16)


REQUIRES = ("sm100.fixed", "tma", "tmem", "tcgen05")
