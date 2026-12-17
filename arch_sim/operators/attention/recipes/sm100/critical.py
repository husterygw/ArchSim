"""Issue worker services on the critical path without changing cache publication order."""

from math import ceil, log2

from arch_sim.core.scaling import DeviceScaling

from .batch import apply_batch
from .families.compile import components
from .families.v4.compressor import ROUTES, geometry, traffic
from .families.v41.resources import bw


def publication(w, r, env, clock, params):
    past = [x["past_tokens"] for x in w["requests"]]
    m = r["graph_batch"]
    proj = env.profiles["projection"]
    sm = proj["sm"]
    rates = proj["parameters"]
    info = r["batch_resources"]["projection"]
    # Persistent FP8 kernels occupy at most one work-bearing CTA per tile.
    contenders = sum(min(sm, info[k]["tiles"]) for k in ("query_projection", "index_query"))
    pressure = min(1, contenders / sm)
    lanes = {}
    times = {}
    for branch in ("main", "index"):
        route = "csa_" + branch
        g = geometry(route, past)
        work = traffic(route, g)
        valid = g["committed"]
        rows = max(g["state_read_rows"])
        reads = work["state_read_bytes"] + work["committed_payload_bytes"]
        writes = sum(
            work[t] for t in ("projection_read_bytes", "position_bias_read_bytes", "state_write_bytes")
        )
        state = rates["launch"] + max(rates["vector"], writes / bw(rates, "l2", min(sm, m)))
        guard = rates["launch"] + rates["vector"]
        transfer = 0.0
        if valid:
            transfer = reads / bw(rates, "l2", min(sm, valid))
            # Parallel tap includes the guard and measured interference at full
            # SM pressure. The first reduction has one fewer binary-tree level.
            busy = params[branch + "_busy_us"] / clock
            depth = (1 + log2(rows)) / (1 + log2(2 * ROUTES[route].ratio))
            busy = guard + max(0, busy - guard) * depth
            if pressure < 1:
                commit = env.profiles["v4_compressor_resource"]["routes"][route]["commit"]
                hot = guard + commit["first_window_us" if rows == 4 else "overlapping_window_us"] / clock
                busy = hot + (busy - hot) * pressure
            guard = max(guard + transfer, busy)
        times[branch + "_compressor"] = state + guard * ceil(m / sm)
        lanes[branch] = {
            "active": valid,
            "read_rows": sum(g["state_read_rows"]),
            "state_bytes": writes,
            "commit_bytes": reads,
            "transfer_us": transfer,
            "state_us": state,
            "commit_us": guard,
        }
    times["prepare_resource_wait"] = rates["join"] * 3 * pressure
    return times, {"compression": lanes, "competing_ctas": contenders, "pressure": pressure}


def compile_work(w, b, p, source, d, *, prepared=None):
    r, raw = apply_batch(w, b, p, source, d, prepared=prepared)
    if b != "module" or w["family"] != "deepseek_v4" or "v4" not in p.get("critical", {}):
        return r, raw
    if w["variant"] == "swa":
        r["critical_resources"] = {}
        return r, raw
    _, env = prepared or components(p, w["family"], source, d)
    clock = DeviceScaling.between(d, source).clock
    changes, audit = publication(w, r, env, clock, p["critical"]["v4"])
    r["critical_resources"] = audit
    nodes = []
    end = []
    spans = {}
    for name, ns, parents in raw:
        start = max((end[i] for i in parents), default=0.0)
        if name in changes:
            ns = changes.pop(name) * 1000
        nodes.append((name, ns, parents))
        end.append(start + ns)
        spans[name] = (start / 1000, end[-1] / 1000)
        if name in r["stages_us"]:
            r["stages_us"][name] = ns / 1000
    if changes:
        raise ValueError("unbound critical services")
    r["latency_us"] = max(end) / 1000
    r["service_us"]["prepare"] = spans["indexer"][1] - spans["rmsnorm"][1]
    audit["last_branch"] = max(
        ("main_compressor", "index_compressor", "window_update", "index_rope"),
        key=lambda k: spans[k][1],
    )
    return r, nodes
