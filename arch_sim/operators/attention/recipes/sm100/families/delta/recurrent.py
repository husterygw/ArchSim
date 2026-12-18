"""RM19 single-token decode. Service overlap is between independent CTAs."""

from dataclasses import dataclass
from math import ceil

from arch_sim.core.scaling import equivalent_load
from arch_sim.operators.attention.selection import decision, placement

from ..services import (
    PhysicalOp,
    ResourceDemand,
    emit,
    environment,
    integer,
    read_profile,
    stream_rate,
    target_specs,
)


@dataclass(frozen=True)
class Recipe:
    route: str
    kernel: str
    heads: tuple
    rows: int
    threads: int
    registers: int
    shared: int


RECIPES = {
    "kda": Recipe(
        "native_fused", "kda_decode_fusion_many_heads_kernel", (12, 24, 48, 96), 128, 256, 63, 36356
    ),
    "gdn": Recipe(
        "packed_decode",
        "fused_recurrent_gated_delta_rule_packed_decode_kernel",
        (16, 32, 48, 64),
        32,
        32,
        211,
        64,
    ),
}
GRAPH = (1, 2, 4, *range(8, 65, 8))
D = 128
STATE = D * D * 4


def parse(spec, recipe):
    fields = dict(spec)
    family = fields.pop("family")
    for key, value in {
        "phase": "decode",
        "boundary": "core",
        "dtype": "bf16",
        "state_dtype": "fp32",
        "head_dim": D,
        "route": recipe.route,
    }.items():
        if fields.pop(key, value) != value:
            raise ValueError(f"expected {key}={value}")
    execution = fields.pop("execution", "prepared")
    worker = execution == "vllm_worker"
    heads = integer(fields.pop("heads", recipe.heads[-1] if family == "kda" else 32), "heads")
    cache = fields.pop("cache", "worker" if worker else "hot")
    target = fields.pop("target_spec", "b200")
    requests = fields.pop("requests", None)
    if fields or execution not in ("prepared", "vllm_worker") or target not in target_specs():
        raise ValueError("unknown RM19 option, execution or target")
    if not isinstance(requests, (list, tuple)) or not 1 <= len(requests) <= (64 if worker else 1024):
        raise ValueError("expected 1..64 worker or 1..1024 prepared requests")
    if heads not in recipe.heads or (worker and heads != (96 if family == "kda" else 32)):
        raise ValueError("unsupported local value heads")
    if cache not in (("worker",) if worker else ("hot", "rotating", "cold")):
        raise ValueError("cache controls are for prepared graphs only")
    versions = {}
    for r in requests:
        if (
            not isinstance(r, dict)
            or set(r) - {"id", "query_tokens", "past_tokens"}
            or not isinstance(r.get("id"), str)
            or not r["id"]
            or r["id"] in versions
            or integer(r.get("query_tokens", 1), "query_tokens") != 1
        ):
            raise ValueError("one non-speculative query per distinct request required")
        past = integer(r.get("past_tokens", 0), "past_tokens", 0)
        if worker and not 1 <= past <= 8190:
            raise ValueError("worker requires 1..8190 past tokens")
        versions[r["id"]] = past
    return heads, cache, target, versions


def admit(target, kernel, footprint):
    cached = target.get("placements", {}).get((kernel, footprint))
    return cached or placement(target["device"], kernel, *footprint, tmem=0)


def geometry(family, b, heads, cache, target):
    r = RECIPES[family]
    kda = family == "kda"
    m = next(size for size in GRAPH if size >= b) if cache == "worker" else b
    # Native KDA executes the null row. GDN returns before the state load.
    tiles = D // r.rows
    streams = b * heads
    issued = (m if kda else b) * heads
    unique = streams + (heads if kda and m > b else 0)
    grid = [m, heads, 1] if kda else ([tiles, m * heads, 1] if m * heads <= 65535 else [tiles, heads, m])
    admission = admit(target, r.kernel, (r.threads, r.registers, r.shared))
    capacity = admission["resident_ctas_per_sm"]
    ctas = issued * tiles
    sm = target["sm"]
    return {
        "registers_per_cta": admission["registers_per_cta"],
        "batch": b,
        "graph_batch": m,
        "heads": heads,
        "streams": streams,
        "issued_heads": issued,
        "unique_heads": unique,
        "grid": grid,
        "block": [r.threads, 1, 1],
        "registers": r.registers,
        "shared_bytes": r.shared,
        "state_tile_rows": r.rows,
        "active_ctas": ctas,
        "launched_ctas": m * heads * tiles,
        "resident_ctas_per_sm": capacity,
        "waves": ceil(ctas / (capacity * sm)),
        "tail_ctas": (ctas - 1) % (capacity * sm) + 1,
    }


def demand(family, g, cache, target, policy):
    kda = family == "kda"
    n, tiles = g["issued_heads"], g["active_ctas"]
    state = g["streams"] * STATE
    conv = 3 * 3 * D * 2 if kda else 0
    # Q and K are fetched by each GDN value tile. V and output are partitioned.
    vector_io = 2 * D * (2 * tiles + 2 * n)
    if kda:
        vector_io += n * (2 * D * 2 + 2)  # raw gate, output gate, beta
    else:
        vector_io += tiles * 4  # a, b
    state_io = 2 * n * (STATE + conv)
    footprint = g["unique_heads"] * (STATE + conv)
    # Independently observed read-miss transition for repeated FP32 sweeps.
    # Worker weights and rotating pools displace the previous step's state.
    limit = target["l2_bytes"] * policy["hot_fraction"]
    read, write = footprint, footprint
    # Reused query/key and gate vectors occupy capacity just once.
    reuse = footprint + vector_io - (tiles - n) * (4 * D + 4)
    window = target["l2_bytes"] * policy["deferred_fraction"]
    if cache == "hot":
        # Smooth the transition between the independent dirty eviction
        # and read-miss scales. Bound the interval by physical capacity.
        cap = target["l2_bytes"]
        width = min(limit - window, cap - limit, window)

        def transition(mid):
            if width <= 0:
                return int(reuse >= mid)
            x = min(1.0, max(0.0, (reuse - mid + width) / (2 * width)))
            return x * x * (3 - 2 * x)

        read = round(footprint * transition(limit))
        write = round(footprint * transition(window))
    elif cache == "cold":
        write = max(0, read - int(window))
    output = n * D * 2
    resident = read == 0
    # The stream-rate probe reports transfer payload, not L2 lookup sectors.
    # A 32B write sector may also require ownership and refill lookups.
    traffic = {
        "logical_read_bytes": state,
        "logical_write_bytes": state,
        "conv_read_write_bytes": 2 * g["streams"] * conv,
        "vector_bytes": vector_io,
        "state_footprint_bytes": footprint,
        "working_set_bytes": reuse,
        "estimated_l2_read_bytes": state_io // 2 + vector_io - output,
        "estimated_l2_write_bytes": state_io // 2 + output,
        "estimated_l2_bytes": state_io + vector_io,
        "estimated_hbm_bytes": read + write,
        "estimated_hbm_read_bytes": read,
        "estimated_hbm_write_bytes": write,
        "deferred_write_bytes": max(0, read - write),
        "dirty_eviction_bytes": max(0, write - read),
        "state_read_miss_fraction": read / footprint,
        "residency": "resident" if resident else "streaming",
    }
    # Algorithmic FLOPs. Separate SFU counts are not FP32 FMA equivalents.
    work = {
        "decay": n * D**2,
        "matvec": n * D * (2 * D - 1),
        "residual": 2 * n * D,
        "rank_one": 2 * n * D**2,
        "readout": n * D * (2 * D - 1),
        "qk_norm": tiles * (6 * D + 2),
        "conv": 3 * n * D * 8 if kda else 0,
        "output_norm_gate": n * (4 * D + 2) if kda else 0,
    }
    return traffic, work


def pipeline(services, trace):
    # A tile's dependencies are inside fill. The steady-state demands run
    # concurrently across independent tiles and join before publication.
    ops = []
    for name, us in services.items():
        deps = () if name == "fill" else ("fill",)
        ops.append(PhysicalOp(name, name, "grid", ResourceDemand(name, us, "us"), deps))
    ops.append(
        PhysicalOp(
            "publish",
            "publish",
            "grid",
            ResourceDemand("fill", 0.0, "us"),
            tuple(k for k in services if k != "fill"),
        )
    )
    return execute(ops, trace)


def execute(ops, trace):
    plan = tuple(ops)
    result = emit(plan)
    if trace:
        return result.makespan_us, [
            {
                "stage": op.id,
                "deps": tuple(ops[j].id for j in result.nodes[i][2]),
                "start_us": result.intervals[op.id].start_us,
                "end_us": result.intervals[op.id].end_us,
            }
            for i, op in enumerate(ops)
        ]
    return result.makespan_us, None


def state_pipeline(g, traffic, arithmetic, services, tile_time, sms, trace):
    """Model one leading CTA per active SM and the remaining traffic in each residency wave.

    Each leading CTA spans one or four 32-row packets. Other CTAs can stream while
    its register dependencies resolve. A single queue per tier arbitrates
    loads and stores, including the aggregate traffic of the other CTAs.
    """
    ops = []

    def add(key, resource, us, *parents):
        ops.append(PhysicalOp(key, key, "grid", ResourceDemand(resource, us, "us"), parents))
        return key

    total = g["active_ctas"]
    capacity = sms * g["resident_ctas_per_sm"]
    packets = g["state_tile_rows"] // 32
    depth = min(2, packets)
    # A sparse fill probe already contains one arithmetic iteration.
    credit = min(services["fill"], tile_time)
    previous = add("fill", "fill", services["fill"] - credit)
    shares = {}
    for level in ("hbm", "l2"):
        size = traffic[f"estimated_{level}_bytes"]
        for direction in ("read", "write"):
            amount = traffic[f"estimated_{level}_{direction}_bytes"]
            shares[level, direction] = services[level] * amount / size / total if size else 0.0
    compute = 0.0
    for i in range(g["waves"]):
        n = min(capacity, total - i * capacity)
        stripe = min(n, sms)
        prefix = f"wave{i}."
        tails = []
        if "warp_issue" in services:
            issue = services["warp_issue"] * ceil(n / sms) / ceil(total / sms)
            tails.append(add(prefix + "warp_issue", "warp_issue", issue, previous))
        # The SM throughput constraint includes a final, partially filled wave.
        mix = sum(arithmetic.values())
        work = max(tile_time, mix * n / total)
        compute += work

        def load(j, dependency, prefix=prefix, stripe=stripe):
            key = prefix + f"packet{j}."
            h = add(key + "hbm_read", "hbm", shares["hbm", "read"] * stripe / packets, dependency)
            tier = add(key + "l2_read", "l2", shares["l2", "read"] * stripe / packets, h)
            if packets > 1:
                tier = add(key + "smem_ready", f"buffer{j % depth}", 0.0, tier)
            return tier

        ready = [load(j, previous) for j in range(depth)]
        for j in range(packets):
            key = prefix + f"packet{j}."
            reg = add(key + "registers", "compute", 0.0, ready[j])
            if j + depth < packets:
                # Reuse the SMEM slot as soon as its fragment is in registers.
                ready.append(load(j + depth, reg))
            # Interleave the other CTA streams at the packet granularity.
            # Both traffic directions occupy the same physical tier.
            if n > stripe:
                for level in ("l2", "hbm"):
                    for direction in ("read", "write"):
                        bulk = shares[level, direction] * (n - stripe) / packets
                        add(key + "stream_" + level + "_" + direction, level, bulk, previous)
            if not j:
                if packets > 1:
                    reg = add(prefix + "conv", "compute", work * arithmetic["conv"] / mix, reg)
                reg = add(prefix + "qk_norm", "compute", work * arithmetic["qk_norm"] / mix, reg)
            for stage in ("decay", "matvec", "residual", "rank_one"):
                reg = add(key + stage, "compute", work * arithmetic[stage] / mix / packets, reg)
            out = add(key + "readout", "compute", work * arithmetic["readout"] / mix / packets, reg)
            store = add(key + "l2_write", "l2", shares["l2", "write"] * stripe / packets, reg)
            tails.append(add(key + "hbm_write", "hbm", shares["hbm", "write"] * stripe / packets, store))
        if packets > 1:
            out = add(
                prefix + "output_norm_gate", "compute", work * arithmetic["output_norm_gate"] / mix, out
            )
        tails.append(out)
        previous = add(prefix + "done", "join", 0.0, *tails)
    add("publish", "join", 0.0, previous)
    services["compute"] = compute
    services["fill"] -= credit
    environment.get().pipelines["recurrent"] = {
        "count": g["waves"],
        "packets_per_cta": packets,
        "buffer_depth": depth,
        "first_tile_credit_us": credit,
        "lanes_us": dict(services),
        "limiting": max(services, key=services.get),
    }
    return execute(ops, trace)


def estimate(family, heads, cache, size, hw, profile, policy, target, trace):
    src, dst = target_specs()["b200"], target_specs()[target]
    g = geometry(family, size, heads, cache, dst)
    traffic, work = demand(family, g, cache, dst, policy)
    rows = g["state_tile_rows"]
    tile = profile["tiles"][str(rows)]
    # KDA double-buffers 32 V rows per cp.async stage. Packed GDN
    # assigns exactly the same 32 rows to a single warp CTA.
    packet = 32 * D * 4
    busy = min(dst["sm"], g["active_ctas"])
    active = min(src["sm"], ceil(busy * src["sm"] / dst["sm"]))
    l2 = stream_rate(hw, "l2", packet, active) * dst["l2_ratio"]
    hbm_ratio = dst["dram_bytes_s"] / src["dram_bytes_s"]
    clock = dst["scalar_flops_s"] * src["sm"] / (src["scalar_flops_s"] * dst["sm"])
    hbm = stream_rate(hw, "hbm", packet, equivalent_load(busy, clock, hbm_ratio)) * hbm_ratio
    miss = traffic["residency"] == "streaming"
    # Cold indirect state requires both index and matrix loads. A rotating
    # pool (or post-convolution GDN) has just populated the slot indices.
    warm_ids = cache == "rotating" or (cache == "worker" and family == "gdn")
    setup = tile["fill_us"] / clock + profile["miss_us"] * traffic["state_read_miss_fraction"] / (
        2 if warm_ids else 1
    )
    per_sm_ratio = (src["scalar_flops_s"] / src["sm"]) / (dst["scalar_flops_s"] / dst["sm"])
    tile_time = tile["sm_tile_us"] * per_sm_ratio
    # Nominal arithmetic share of a mixed FP32 tile is 7 FLOPs/element.
    # Do not add separate kernel launch costs for the fused vector work.
    arithmetic = {key: amount * tile_time / (7 * rows * D * dst["sm"]) for key, amount in work.items()}
    services = {
        "fill": setup,
        "l2": traffic["estimated_l2_bytes"] / l2,
        "hbm": traffic["estimated_hbm_bytes"] / hbm,
    }
    if family == "gdn":
        warp = read_profile("recurrent_warp.json")
        if warp["tile_id"] != profile["id"]:
            raise ValueError("incompatible warp probe")
        # Sustained dependent load/reduce/store throughput per SM. This
        # floor overlaps arithmetic and memory; it is not a fourth launch.
        services["warp_issue"] = warp["sm_issue_us"] * ceil(g["active_ctas"] / dst["sm"]) / clock
    duration, timeline = state_pipeline(g, traffic, arithmetic, services, tile_time, dst["sm"], trace)
    result = {
        "latency_us": duration,
        "service_us": services,
        "arithmetic_us": arithmetic,
        "geometry": g,
        "traffic": traffic,
        "flops": work,
        "limiting_service": max(services, key=services.get),
    }
    if trace:
        result["trace"] = timeline
    # Count distinct nonzero coefficients, including both endpoints of an
    # interpolated shared bandwidth rate, never unused hardware table cells.
    params = [f"tiles.{rows}.fill_us", f"tiles.{rows}.sm_tile_us"]
    if family == "gdn":
        params.append("sm_issue_us")
        result["warp_profile_id"] = warp["id"]
    if cache == "hot":
        params.append("hot_fraction")
    if cache in ("cold", "hot"):
        params.append("deferred_fraction")
    if miss:
        params.append("miss_us")
    for level in ("l2", "hbm") if traffic["estimated_hbm_bytes"] else ("l2",):
        counts = sorted(map(int, hw["memory"][level][str(packet)]))
        lo = max(x for x in counts if x <= active)
        hi = min(x for x in counts if x >= active)
        params.extend(f"{level}.{packet}.{x}" for x in sorted({lo, hi}))
    result["active_parameters"] = params
    result["calibrated_parameters"] = len(params)
    return result


def predict(spec, hw, *, trace=False):
    family = spec["family"]
    recipe = RECIPES[family]
    try:
        heads, cache, target, versions = parse(spec, recipe)
    except (TypeError, ValueError) as error:
        return {"status": "unsupported", "reason": str(error)}
    profile = read_profile("recurrent_resource.json")
    policy = read_profile("recurrent_cache.json")
    if policy["tile_id"] != profile["id"]:
        raise ValueError("incompatible RM19 cache calibration")
    if profile["kind"] != "rm19_tile" or hw["id"] != profile["resource_id"]:
        raise ValueError("mismatched RM19 calibration")
    answer = estimate(family, heads, cache, len(versions), hw, profile, policy, target, trace)
    answer.update(
        family=family,
        route=recipe.route,
        backend=recipe.kernel,
        boundary="core",
        phase="decode",
        execution=spec.get("execution", "prepared"),
        cache=cache,
        target_spec=target,
        cache_profile_id=policy["id"],
        profile_id=profile["id"],
        hardware_profile_id=hw["id"],
        status="estimated",
        state_versions={k: v + 1 for k, v in versions.items()},
    )
    g = answer["geometry"]
    answer["recipe_selection"] = decision(
        recipe.route,
        recipe.route,
        reason="fixed state tile, target occupancy",
        checks="compiled CTA",
        cluster_size=1,
        **{
            k: g[k]
            for k in ("grid", "block", "waves", "resident_ctas_per_sm", "registers_per_cta", "shared_bytes")
        },
    )
    n = g["issued_heads"]
    # Mathematical nonlinear operations only. Compiler lowering and SFU
    # overlap have not been separately identified on either native route.
    answer["nonlinear_ops"] = (
        {"silu": 3 * D * n, "sigmoid": (2 * D + 1) * n, "decay_exp": D * n, "normalizations": 3 * n}
        if family == "kda"
        else {"softplus": 4 * n, "sigmoid": 4 * n, "decay_exp": 4 * n, "normalizations": 8 * n}
    )
    answer["validation_scope"] = (
        "worker_core"
        if cache == "worker"
        else "prepared_core"
        if len(versions) <= 64 or cache == "hot"
        else "unverified_large_cache_control"
    )
    if trace:
        answer["state_transitions"] = [
            {
                "request_id": k,
                "heads": heads,
                "from_version": v,
                "to_version": v + 1,
                "layout": "value_key",
                "read_bytes": heads * STATE,
                "write_bytes": heads * STATE,
            }
            for k, v in versions.items()
        ]
        answer["fused_order"] = (
            (["conv_silu"] if family == "kda" else [])
            + ["qk_normalize", "decay", "matvec", "residual", "rank_one", "readout"]
            + (["norm_gate"] if family == "kda" else [])
        )
    if target != "b200":
        answer.update(
            status="scenario",
            validation_scope="unverified_target",
            assumptions=[
                "same SM100 kernel and occupancy limits",
                "fixed warp issue per SM",
                "L2 throughput scales with SM count",
                "per-SM scaled fill and fixed B200 indirect latency",
                "same L2 capacity fractions",
                "same fraction of peak memory bandwidth",
                "tile issue scales with per-SM scalar throughput",
            ],
            measured_target=False,
        )
    return answer
