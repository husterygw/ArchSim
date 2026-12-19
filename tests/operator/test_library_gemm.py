"""Selection evidence, resource accounting and transfer through both public APIs."""

import pytest

from arch_sim import ArchSim, MissingEvidence, Unsupported, predict, predict_target
from arch_sim.core.scaling import DeviceScaling
from arch_sim.hardware.registry import source_spec
from arch_sim.operators.gemm.recipes.sm100 import low
from harness.validate.accuracy import inputs
from harness.validate.routes import path
from microbench.recipes.gemm.inventory import FRESH, HOLDOUT, LOCAL, SHAPES, TYPES, read, sha
from microbench.recipes.gemm.linear_archive import KERNELS

PROFILE = path("common/production")


def request(shape, **opts):
    return {"kind": "gemm", "boundary": "library", "workload": dict(zip("mnk", shape), **opts)}


@pytest.mark.parametrize(
    ("shape", "selection"),
    [((2, 32, 1536), "recorded"), ((1, 4096, 4096), "recorded"), ((11, 1280, 4096), "inferred")],
)
def test_dispatch_replay(shape, selection):
    q = request(shape)
    a = predict(q, profile=PROFILE, solver="reference", sensitivity=True)
    b = predict(q, profile=PROFILE, solver="exact_fast")
    assert a["selection"] == b["selection"] == selection
    assert a["latency_us"] == pytest.approx(b["latency_us"])
    assert a["latency_us"] == pytest.approx(sum(a["service_us"].values()))
    assert a["work"]["issued_flops"] >= a["work"]["logical_flops"]
    assert a["parameter_count"] == len(set(a["parameters"])) <= 14
    assert a["bottleneck"] in a["lanes_us"]["mainloop"]
    g = a["geometry"]
    if selection == "recorded":
        explicit = predict(request(shape, leaf=g["leaf"], split_k=g["split_k"]), profile=PROFILE)
        assert explicit["selection"] == "observed"
        assert explicit["latency_us"] == pytest.approx(a["latency_us"])
    if shape == (2, 32, 1536):
        assert g["split_k"] > 1 and a["service_us"]["split_reduce"] > 0 and g["scratch_bytes"] > 0
    assert all(r["speedup"] >= 1 - 1e-8 for r in a["counterfactuals"].values())


def test_missing_is_distinct_from_inferred():
    s = ArchSim()
    unseen = (11, 1280, 4096)
    with pytest.raises(MissingEvidence):
        s.gemm(*unseen, strategy="strict")
    assert s.gemm(*unseen) > 0
    with pytest.raises(Unsupported):
        s.gemm(*unseen, leaf="no-such-kernel")
    with pytest.raises(Unsupported):
        s.gemm(11, 1281, 4096)
    with pytest.raises(ValueError):
        s.gemm(*unseen, strategy="bogus")


@pytest.mark.parametrize("target", ["b300_148", "b300_160", "dv100p", "dv105"])
@pytest.mark.parametrize("strategy", ["search", "source_fixed"])
def test_reselection(target, strategy):
    s = ArchSim(target, scenario=True)
    shape = (11, 1280, 4096)
    r = predict_target(
        request(shape, strategy=strategy), source_profile=PROFILE, target=target, scenario=True
    )
    assert r["transfer_kind"] == "scenario_only"
    assert r["latency_us"] == pytest.approx(1e6 * s.gemm(*shape, strategy=strategy))
    assert r["source_us"] == pytest.approx(1e6 * ArchSim().gemm(*shape, strategy=strategy))
    assert r["scenario_us"]["low"] >= r["latency_us"] >= r["scenario_us"]["high"]


@pytest.mark.parametrize("dt", low.KINDS)
def test_copy_and_l2_supplies(dt):
    src = source_spec()
    target = dict(src, service_ratios={"copy": 1.5, "l2": 0.75})
    scale = DeviceScaling.between(target, src)
    assert scale.gemm_factor(target, "l2_bytes_ns") == 0.75
    assert scale.gemm_factor(target, "ready_ns") == 1.5
    p, _ = inputs("gemm/" + dt)
    a, b = [low.schedule(p, (64, 4096, 4096), low.supply(p, d)) for d in (src, target)]
    assert a[0]["blocks"] == b[0]["blocks"]
    assert b[0]["scale_delivery_bytes"] > 0
    for lane, factor in (("tensor", 1), ("copy", 1.5), ("l2", 0.75)):
        assert a[1]["scaled_gemm"][lane] == pytest.approx(b[1]["scaled_gemm"][lane] * factor)


def test_separate_dispatch_and_timing():
    local = read(LOCAL)
    assert local["shapes"] == sha(SHAPES)
    raw = read(KERNELS)
    assert set(raw) == {"rows", "templates"}
    assert len(raw["templates"]) == 888
    index = {tuple(r[:3]) for r in raw["rows"]}
    assert set(map(tuple, read(SHAPES))) <= index
    for panel in (FRESH, HOLDOUT):
        rows = read(panel)
        for dt in TYPES:
            assert len(local["us"][dt]) == 35742
            assert len(rows[dt]) == 256 and all(set(r["clocks"]) == {"1965"} for r in rows[dt])
        assert sum(tuple(r["shape"]) not in index for r in rows["bf16"]) == (221 if panel == HOLDOUT else 0)


def test_split_scratch_and_fixed_legality():
    from arch_sim.operators.gemm.recipes.sm100.search import choose

    ctx = ArchSim()._runtime.bf16
    shape = (2, 32, 1536)
    i, split, _ = ctx.bank.records[shape]
    assert split > 1 and choose(shape, ctx.bank, ctx.rates, ctx.legal, 0)[1] == 1
    ctx.legal[i] = False
    with pytest.raises(Unsupported, match="infeasible"):
        ctx.resolve(dict(zip("mnk", shape), strategy="source_fixed"))


def test_first_miss_is_outside_mainloop():
    p, s = inputs("gemm/nvfp4")
    shape = (64, 4096, 7168)
    hot, one = low.schedule(p, shape, s[0], weights=1)
    cold, six = low.schedule(p, shape, s[0], weights=6)
    assert hot["miss_fraction"] == 0 < cold["miss_fraction"]
    assert max(one["scaled_gemm"].values()) == max(six["scaled_gemm"].values())
    assert low.elapsed(six) - low.elapsed(one) == pytest.approx(cold["first_miss_us"])
