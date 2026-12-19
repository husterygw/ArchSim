"""Routing workspace coverage, solver consistency and independent B200 gates."""

from random import Random

import pytest

from arch_sim import ArchSim, predict
from arch_sim.operators.moe.recipes.sm100 import panels, precision, waves
from arch_sim.registry import problem
from harness.validate.accuracy import inputs, read, stats
from harness.validate.moe_imbalance import distribution
from harness.validate.routes import path
from microbench.recipes.moe.imbalance import holdout
from microbench.recipes.moe.imbalance_archive import DEST, PAIRS


def test_slot_coverage_matches_exhaustive_map():
    rng = Random(35255)
    for height in (8, 64, 192):
        for _ in range(30):
            hist = [[rng.randrange(0, 4 * height) for _ in range(7)] + [0] for _ in range(5)]
            used = set()
            gaps = []
            for route in hist:
                offset = 0
                row = []
                for n in route:
                    used.update(range(offset, offset + n))
                    offset += n
                    row.append(set(range(offset, offset + (-n) % height)))
                    offset += (-n) % height
                gaps.append(row)
            expected = [[len(s - used) for s in row] for row in gaps]
            assert list(panels.persistent_slots(hist, height)) == expected
            assert list(panels.persistent_slots(hist[::-1], height)) == expected[::-1]


def test_repeated_graph_is_scoped_to_one_request():
    _, profile, q, *_ = read(PAIRS)[4141]
    w = q["workload"]
    p, r = inputs(profile)

    def solve(**changes):
        spec = dict(q, workload=w | changes)
        case = precision.normalize(problem(spec), p)
        model = waves.schedule(case, p, r[0])
        stages = [next(s for s in route["stages"] if s["stage"] == "w13") for route in model["routes"]]
        return spec, model["us"], stages

    spec, us, stages = solve()
    _, cold, separate = solve(route_replay="independent")
    assert us < cold
    for a, b in zip(stages, separate, strict=True):
        assert a["gather_slots"] < b["gather_slots"] == a["padding"]
        for key in ("cluster_count", "issued_flops", "sector_read", "scale_bytes"):
            assert a[key] == b[key]
    repeated = {"histograms": [w["histograms"][0]] * 5, "kernel_names": [w["kernel_names"][0]] * 5}
    assert solve(**repeated)[1] == pytest.approx(solve(**repeated, route_replay="independent")[1])
    sim = ArchSim(cache_size=0)
    assert sim.latency(spec) * 1e6 == pytest.approx(us)
    assert sim.latency(dict(q, workload=w | {"route_replay": "independent"})) * 1e6 == pytest.approx(cold)
    assert sim.latency(spec) * 1e6 == pytest.approx(us)
    assert predict(spec, profile=path(profile), solver="exact_fast")["latency_us"] == pytest.approx(us)
    with pytest.raises(ValueError):
        solve(route_replay="unknown")


def test_confirmation_and_directions():
    data = read(DEST)
    first = {r["case"]["id"] for r in data["holdout"]}
    registered = {c["id"] for dt in precision.DTYPES for c in holdout(dt, "confirm")}
    rows = data["confirm"]
    assert len(registered) == len(rows) == 600
    assert not first & registered
    assert {r["case"]["id"] for r in rows} == registered
    groups, counts = distribution(rows, [])
    for dt in precision.DTYPES:
        full = []
        for mode in ("均衡", "偏斜"):
            g = groups[dt, mode]
            assert len(g) >= 60 and max(row[-1] for row in g) <= 20
            full.extend(g)
            p50, p90 = stats([(x, y) for x, _, _, y, *_ in g])
            assert p50 < 15 and p90 < 30, (dt, mode, p50, p90)
        assert stats([(x, y) for _, x, y, *_ in full])[1] <= 5, dt
        assert counts[dt]["total"] > 0 and counts[dt]["hits"] >= 0.85 * counts[dt]["total"], dt


def test_expert_overlap_is_bounded_by_residency():
    work = {"blocks": [1, 1, 1, 9], "nt": 16}
    # Each expert has the same first-touch share. Only the long expert
    # has service in excess of that share. More slots can hide more of it.
    services = [panels.shared_time(work, 12, 12, slots) for slots in (8, 64, 144)]
    assert 12 < services[1] < services[0] < 18
    assert services[-1] == 12
    assert panels.shared_time(dict(work, blocks=[3] * 4), 12, 12, 8) == 12
    assert panels.shared_time(work, 12, 0, 8) == 12


def test_replay_requires_a_common_monolithic_nvfp4_template():
    from dataclasses import replace

    _, profile, q, *_ = read(PAIRS)[4141]
    p, _ = inputs(profile)
    c, hists, stages, *_ = precision.normalize(problem(q), p)
    assert c["route_replay"] == "shared_graph"
    unchanged = [None] * len(hists)
    for dt in ("fp8", "fp8_block", "mxfp4_mxfp8"):
        assert panels.masks(dict(c, precision=dt), hists, stages) == unchanged
    assert panels.masks(dict(c, implementation="modular"), hists, stages) == unchanged
    stages[-1] = [replace(s, symbol=s.symbol + "_other") if s.kind == "w13" else s for s in stages[-1]]
    assert panels.masks(c, hists, stages) == unchanged
