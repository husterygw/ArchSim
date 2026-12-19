"""SM100 TP1 multi-slot target verification for Kimi-K3 KDA and Qwen3.5 GDN."""

from math import ceil

from arch_sim.operators.attention.layouts import WEIGHTS
from arch_sim.operators.attention.selection import decision as selection
from arch_sim.operators.attention.speculative import decision

from ..delta import module as delta_module
from ..delta import recurrent
from ..delta.projection import hardware, projection
from ..services import integer, read_profile, stream_rate, target_specs

PROFILE = "speculative_resource.json"
KERNELS = {"kda": "fused_recurrent_kda_fwd_kernel", "gdn": "gdn_decode_post_conv_mtp_kernel"}


def footprint(family, wide):
    if family == "gdn":
        return 256, 71, 45120
    return (32, 133, 2232) if wide else (32, 83, 2216)


def padded(b, q):
    # vLLM V2 rounds each token capture size up to whole uniform requests.
    sizes = (1, 2, 4, *range(8, 256, 8), *range(256, 513, 16))
    return min(n for n in (*recurrent.GRAPH, *(ceil(m / q) for m in sizes)) if n >= b)


def parse(spec):
    fields = dict(spec)
    f = fields.pop("family")
    h = 96 if f == "kda" else 32
    q = 1 + integer(fields.pop("draft_tokens", None), "draft_tokens")
    target = fields.pop("target_spec", "b200")
    execution = fields.pop("execution", "prepared")
    boundary = fields.pop("boundary", "core")
    requests = fields.pop("requests", None)
    worker = execution == "vllm_worker"
    cache = fields.pop("cache", "worker" if worker else "hot")
    if f == "kda" and not worker and boundary == "core":
        h = integer(fields.get("heads", h), "heads")
        if h not in recurrent.RECIPES[f].heads:
            raise ValueError("unsupported KDA head count")
    for k, v in {
        "phase": "speculative",
        "dtype": "bf16",
        "state_dtype": "fp32",
        "heads": h,
        "head_dim": 128,
        "tp": 1,
    }.items():
        if fields.pop(k, v) != v:
            raise ValueError(f"expected {k}={v}")
    if fields or target not in target_specs() or execution not in ("vllm_worker", "prepared") or q > 8:
        raise ValueError("requires SM100 multi-slot verification with 1..7 drafts")
    if boundary not in ("core", "module") or (boundary == "module" and not worker):
        raise ValueError("module requires vllm_worker")
    if cache not in (("worker",) if worker else ("hot", "cold", "rotating")):
        raise ValueError("cache mode incompatible with execution")
    if not isinstance(requests, (list, tuple)) or not 1 <= len(requests) <= (64 if worker else 1024):
        raise ValueError("batch exceeds checkpoint envelope")
    rows = {}
    for req in requests:
        if not isinstance(req, dict) or set(req) - {
            "id",
            "past_tokens",
            "query_tokens",
            "previous_accepted_tokens",
            "accepted_tokens",
        }:
            raise ValueError("invalid request")
        name = req.get("id")
        if not isinstance(name, str) or not name or name in rows:
            raise ValueError("distinct request ids required")
        past = integer(req.get("past_tokens"), "past_tokens")
        previous = integer(req.get("previous_accepted_tokens", 1), "previous_accepted_tokens")
        if (
            previous > q
            or previous > past
            or past + q > 8192
            or integer(req.get("query_tokens", q), "query_tokens") != q
        ):
            raise ValueError("invalid prior prefix or verification length")
        take = integer(req["accepted_tokens"], "accepted_tokens") if "accepted_tokens" in req else None
        if take is not None and take > q:
            raise ValueError("accepted_tokens includes current position and must be <= query length")
        rows[name] = (past, previous, take)
    return f, h, q, target, worker, boundary, cache, rows


def output_gate(m, h, shared, hbm, memory):
    shared.add("gdn.pointwise")
    return read_profile("delta_module_resource.json")["gdn"]["pointwise"] + m * h * 128 * 6 / hbm


def predict(spec, hw, *, trace=False):
    try:
        f, h, q, target, worker, boundary, cache, rows = parse(spec)
    except (ValueError, TypeError) as exc:
        return {"status": "unsupported", "reason": str(exc)}
    profile = read_profile(PROFILE)
    if profile["hardware"] != hw["id"] or any(
        read_profile(name + ".json")["id"] != key for name, key in profile["shared"].items()
    ):
        raise ValueError("incompatible speculative calibration")
    b = len(rows)
    gb = padded(b, q) if worker else b
    m = gb * q
    kda = f == "kda"
    wide = kda and gb == 2
    src, dst = target_specs()["b200"], target_specs()[target]
    sm = dst["sm"]
    scalar = src["scalar_flops_s"] / dst["scalar_flops_s"] * sm / src["sm"]
    memory = src["dram_bytes_s"] / dst["dram_bytes_s"]
    used = set()
    shared = {"launch_us", f"hbm.16384.{src['sm']}", f"l2.16384.{src['sm']}"}
    cells = set()

    def service(key):
        used.update(f + "." + key + "." + suffix for suffix in ("first", "increment"))
        first, step = profile[f][key]
        return first + (q - 1) * step

    hbm = stream_rate(hw, "hbm", 16384, src["sm"]) / memory
    l2 = stream_rate(hw, "l2", 16384, src["sm"]) * dst["l2_ratio"]
    streams = b * h
    state = streams * recurrent.STATE
    capacity = state * q
    channels = 36864 if kda else 8192
    conv_bytes = (3 + q + 2) * channels * b * 2
    policy = read_profile("recurrent_cache.json")
    if cache == "hot":
        shared.add("hot_fraction")
    resident = cache == "hot" and capacity <= dst["l2_bytes"] * policy["hot_fraction"]
    deferred = 0
    if cache == "cold":
        deferred = int(dst["l2_bytes"] * policy["deferred_fraction"])
        shared.add("deferred_fraction")
    dram = 0 if resident else state + max(0, capacity - deferred)
    launch = hw["launch_us"]
    miss = read_profile("recurrent_resource.json")["miss_us"]
    shared.add("miss_us")
    first = service("first")
    # Isolated first wave measured with a cold table. Convolution primes the
    # indices on the Worker. The indirect state itself is still streamed.
    setup = launch + (0 if resident else miss / 2 if worker or cache == "rotating" else miss)
    first_work = (first - launch - miss) * scalar
    tile = service("sm") * scalar
    admission = recurrent.admit(dst, KERNELS[f], footprint(f, wide))
    resident_ctas = admission["resident_ctas_per_sm"]
    if kda:
        # Both warp variants process 128 V rows per head. Amortize the
        # minimum launch across the SM count and charge extra head streams.
        issue = first_work + max(0, streams - 96 * sm / src["sm"]) * tile / sm
        grid = [gb * h * (8 if wide else 16), 1, 1]
    else:
        # 256 threads, 71 registers/thread rounded to 72, 45120 B shared.
        full, tail = divmod(ceil(streams / sm), resident_ctas)
        issue = full * resident_ctas * tile + (max(first_work, tail * tile) if tail else 0)
        grid = [gb, h, 1]
    demands = {"fill": setup, "sm": issue, "l2": (state + capacity) / l2, "hbm": dram / hbm}
    core, inner = recurrent.pipeline(demands, trace)
    components = {}
    projections = {}
    if boundary == "module":
        gemm = hardware(target)
        for name, (n, k) in WEIGHTS[f].items():
            info, names = projection(target, m, n, k, hbm)
            cells.update(names)
            size = 2 * n * k
            us = max(info["us"], size / hbm if size > dst["l2_bytes"] else 0)
            projections[name] = {
                "m": m,
                "n": n,
                "k": k,
                "weight_bytes": size,
                "us": us,
                "schedule": info["schedule"],
            }
            if name != "output":
                components[name] = us
        if not kda:
            shared.add("gdn.pointwise")
            components["clear"] = (
                read_profile("delta_module_resource.json")["gdn"]["pointwise"] + 8192 * m / hbm
            )
        conv_setup = service("conv_fill") if kda else launch
        components["conv"] = conv_setup + max(conv_bytes / hbm, streams * service("conv") * memory)
    components["core"] = core
    if boundary == "module":
        if kda:
            components["output_gate"] = output_gate(m, h, shared, hbm, memory)
        components["output"] = projections["output"]["us"]
    total, timeline = delta_module.schedule([{"service_us": components}], trace)
    committed = {k: decision(p, q, a) for k, (p, prev, a) in rows.items() if a is not None}
    result = {
        "status": "estimated" if target == "b200" else "scenario",
        "family": f,
        "phase": "speculative",
        "target_spec": target,
        "execution": "vllm_worker" if worker else "prepared",
        "boundary": boundary,
        "route": KERNELS[f],
        "recipe_selection": selection(
            KERNELS[f],
            KERNELS[f],
            reason="target occupancy, fixed checkpoint layout",
            checks="compiled CTA",
            grid=grid,
            waves=ceil(grid[0] * grid[1] / admission["cta_slots"]),
            **admission,
        ),
        "query_tokens": q,
        "geometry": {
            "grid": grid,
            "graph_batch": gb,
            "projection_rows": m,
            "active_heads": streams,
            "launched_heads": gb * h,
            "resident_ctas_per_sm": resident_ctas,
            "waves": ceil(grid[0] * grid[1] / admission["cta_slots"]),
            "sm": sm,
        },
        "latency_us": total,
        "core_us": core,
        "service_us": components,
        "core_services": demands,
        "core_covers": ["gate_decay", "recurrence", "checkpoint"] + ([] if kda else ["output_norm_gate"]),
        "limiting_service": max(("sm", "hbm", "l2"), key=demands.get),
        "traffic": {
            "state_read_bytes": state,
            "state_write_bytes": capacity,
            "estimated_state_hbm_bytes": dram,
            "conv_history_bytes": conv_bytes if boundary == "module" else 0,
            "cache": cache,
            "resident": resident,
        },
        "checkpoint_capacity_bytes": capacity,
        "profile_id": profile["id"],
        "parameters": {"module": sorted(used), "shared": sorted(shared), "gemm_selected": sorted(cells)},
        "calibrated_parameters": len(used) + len(shared) + len(cells),
        "new_calibrated_parameters": len(used),
        "committed": committed,
        "pending": [k for k in rows if k not in committed],
        "state_versions": {
            k: committed[k]["version"] if k in committed else p for k, (p, prev, a) in rows.items()
        },
    }
    if projections:
        result.update(projections=projections, gemm_profile_id=gemm["id"])
    if target != "b200":
        result.update(
            measured_target=False,
            assumptions=[
                "same SM100 kernels and FULL graph policy",
                "inherited launch and indirect latency",
                "per-SM scalar throughput and DRAM scaling, independent L2 supply",
            ],
        )
    if trace:
        result.update(
            trace=timeline,
            core_trace=inner,
            state_events=[
                {
                    "id": k,
                    "read_slot": prev - 1,
                    "conv_offset": prev - 1,
                    "read_version": p,
                    "writes": [{"slot": j, "version": p + j + 1} for j in range(q)],
                    "commit": committed.get(k),
                    "rollback_slots": committed[k]["discarded_slots"] if k in committed else [],
                }
                for k, (p, prev, a) in rows.items()
            ],
        )
    return result
