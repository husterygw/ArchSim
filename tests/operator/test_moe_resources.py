"""Resource scope, transfer, and the distinction between tactics and timing."""

from collections import defaultdict
from math import isclose
from statistics import median

import pytest

from arch_sim.core.errors import MissingEvidence
from arch_sim.hardware.registry import source_spec
from arch_sim.operators.moe.recipes.sm100 import precision, waves
from arch_sim.transfer.mapping import map_profile, resolve, source_profile
from harness.validate.accuracy import inputs, read, stats
from harness.validate.expert_waves import clusters, duration
from harness.validate.moe_resources import ROOT, direction, sample
from harness.validate.routes import path
from microbench.recipes.moe.collect import cases, confirmation, final_cases, large_nvfp4


def test_token_tile():
    for dt in precision.DTYPES:
        four = dt in ("nvfp4", precision.MXFP4)
        for t, expected in (
            (1, 8),
            (16, 8),
            (17, 16),
            (32, 16),
            (33, 32),
            (65, 64),
            (129, 192 if four else 64),
        ):
            assert precision.token_tile(t, 6, 6, dt) == expected
    assert precision.token_tile(633, 6, 32, precision.MXFP4) == 64


@pytest.mark.parametrize("profile", ["common/fixed", "common/production"])
def test_bf16_device_scope(profile):
    p = source_profile(path(profile))
    spec = dict(source_spec(), service_ratios={"copy": 0.5, "l2": 0.75, "sfu": 0.25})
    _, doc, _ = map_profile(p, spec, moe=True)
    assert doc["params"]["l2_bytes_ns"] == p["params"]["l2_bytes_ns"] * 0.75
    delay = "grouped_issue" if profile.endswith("fixed") else "ready_ns"
    assert doc["params"][delay] == 2 * p["params"][delay]
    assert map_profile(p, spec)[1]["params"] == p["params"]


def test_expert_resources_do_not_double_scale():
    p, _ = inputs("moe/fp8_block")
    d = resolve("dv105", True)[0]
    rates = waves.supply(p, d)
    assert rates["l2"] == pytest.approx(0.44)
    assert rates["copy"] == pytest.approx(0.44 * 148 / 80)
    for key in ("copy", "sfu", "l2"):
        other = waves.supply(p, dict(d, service_ratios={key: 0.88}))
        assert other[key] == pytest.approx(2 * rates[key])
        for item in {"copy", "sfu", "l2", "hbm", "scalar", "tensor"} - {key}:
            assert other[item] == rates[item]
    with pytest.raises(MissingEvidence):
        waves.supply(p, dict(d, service_ratios={"l2": 0}))


def test_issue_floor_and_scale_delivery():
    p, r = inputs("moe/nvfp4")
    work = {"tile": (16, 128, 512), "instruction": (128, 16, 64)}
    value, scale, issue = waves.tensor_step(work, "nvfp4", p, r[0], set())
    assert issue == 8 * p["mma_ns"]["narrow"] / 1000
    assert value >= issue > 0 and scale > 0
    faster = waves.tensor_step(work, "nvfp4", p, dict(r[0], copy=2.0), set())
    assert faster[0] == value and faster[1] == scale / 2
    assert waves.tensor_step(dict(work, instruction=(256, 16, 64)), "nvfp4", p, r[0], set())[2] == 0


def test_holdout_and_interventions():
    registered = {c["id"] for c in (*cases(), *confirmation(), *final_cases(), *large_nvfp4())}
    assert len(registered) == 884
    groups = defaultdict(list)
    for row in read(ROOT / "validation.json.gz") + read(ROOT / "large.json.gz"):
        registered.remove(row["case"]["id"])
        assert set(row["clocks"]) == {"1965"}
        for mode, q in enumerate(sample(row)):
            p, r = inputs("moe/" + q.precision)
            a = precision.normalize(q, p)
            out = waves.schedule(a, p, r[0])
            assert 0 < out["us"] and len(out["parameters"]) <= 20
            groups[row["case"]["split"], q.precision, mode].append((out["us"], median(row["samples_us"])))
    assert not registered
    for key, results in groups.items():
        p50, p90 = stats(results)
        assert p50 < 15 and p90 < 30, (key, p50, p90)
    assert direction([10, 10, 10], [10.1, 10.1, 10.1]) == 0
    assert direction([10, 10, 10], [8, 8, 8]) == -1


def test_expert_work_conservation():
    row = next(
        x
        for x in read(ROOT / "validation.json.gz")
        if x["case"]["num_tokens"] == 1024 and x["case"]["distribution"] == "skewed"
    )
    _, q = sample(row)
    p, r = inputs("moe/" + q.precision)
    out = waves.schedule(precision.normalize(q, p), p, r[0])
    w = next(x for x in out["routes"][0]["stages"] if x["stage"] == "w13")
    hist = row["histogram"]
    tasks = list(clusters(hist, w))
    assert sorted(tasks) == sorted(clusters(hist, w, True))
    assert len(tasks) == w["cluster_count"]
    assert sum(t[3] for t in tasks) == sum(hist) * w["nt"]
    assert sum(t[4] for t in tasks) == w["padding"] * w["nt"]
    s = dict(r[0], capacity=2**40)
    hot = duration(hist, w, p, s, 0.0)
    cold = duration(hist, w, p, s, 1.0)
    assert hot[1] == 0 and cold[0] >= hot[0] - 1e-10
    assert isclose(cold[1], w["weight"] * sum(x > 0 for x in hist))
