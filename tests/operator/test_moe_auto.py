"""The public MoE entry must not depend on trace fields or measured latency."""

from collections import Counter
from pathlib import Path

import pytest

from arch_sim import ArchSim, predict_target
from arch_sim.core.codec import digest, load
from arch_sim.core.errors import MissingEvidence, Unsupported
from arch_sim.operators.moe.recipes.sm100.bf16 import select
from harness.validate.accuracy import read
from harness.validate.moe_auto import confirmed, problem_spec, request
from harness.validate.routes import path
from microbench.recipes.moe.automatic_archive import BANK, DEST, TYPES, catalogue, development


@pytest.fixture(scope="module")
def data():
    return read(DEST)


def test_dispatch_uses_disjoint_development_symbols(data):
    def key(r):
        return tuple(
            r["case"][k]
            for k in ("precision", "num_tokens", "hidden_size", "inter_size", "num_experts", "topk", "ep")
        )

    dev = development(data)
    rows = confirmed(data)
    assert catalogue(dev) == load(BANK)
    assert not set(map(key, dev)).intersection(map(key, rows))
    assert set(Counter(map(key, rows)).values()) == {2}
    assert all(set(r["clocks"]) == {"1965"} for r in rows)
    for r in rows:
        c = r["case"]
        if c["precision"] == "bf16":
            assert select(
                c["hidden_size"],
                c["inter_size"],
                c["num_experts"],
                c["num_tokens"],
                c["global_num_experts"],
            )[0] == digest([n["name"] for n in r["trace"]])


def test_bf16_original_signatures_are_optional():
    sim = ArchSim()
    count = 0
    for name, _, spec, _ in read(Path("data/raw/b200/validation/bf16.json.gz")):
        if name == "production.moe":
            explicit = sim.latency(spec)
            del spec["workload"]["signature"]
            assert sim.latency(spec) == pytest.approx(explicit)
            count += 1
    assert count == 48


@pytest.mark.parametrize("split,t", [("small", 1), ("check", 319), ("cluster", 1152)])
def test_bf16_automatic_templates(monkeypatch, data, split, t):
    r = next(r for r in data[split] if r["case"]["precision"] == "bf16" and r["case"]["num_tokens"] == t)
    kwargs = request(r)
    sim = ArchSim(cache_size=0)
    expected = sim.moe(**kwargs)
    monkeypatch.setenv("ARCHSIM_DISABLE_NATIVE", "1")
    assert sim.moe(**kwargs) == pytest.approx(expected, rel=1e-10)
    spec = problem_spec(r)
    spec["workload"]["signature"] = digest([n["name"] for n in r["trace"]])
    assert sim.latency(spec) == pytest.approx(expected, rel=1e-10)
    spec["workload"]["signature"] = "unknown"
    with pytest.raises(Unsupported):
        sim.latency(spec)


@pytest.mark.parametrize("device", ["b300_148", "b300_160", "dv100p", "dv105"])
def test_automatic_scenario_agrees_with_detail(data, device):
    sim = ArchSim(device, scenario=True)
    for dt in TYPES:
        r = next(r for r in confirmed(data) if r["case"]["precision"] == dt)
        spec = problem_spec(r)
        profile = path("common/production" if dt == "bf16" else "moe/" + dt)
        detail = predict_target(
            spec, source_profile=profile, target=device, scenario=True, solver="exact_fast"
        )
        if dt == "mxfp4_mxfp8" and device.startswith("dv"):
            assert detail["status"] != "estimated"
            with pytest.raises(Unsupported):
                sim.moe(**request(r))
        else:
            assert sim.moe(**request(r)) * 1e6 == pytest.approx(detail["latency_us"])


def test_bf16_rank_and_explicit_distribution():
    sim = ArchSim()
    kwargs = {
        "num_tokens": 41,
        "hidden_size": 3584,
        "intermediate_size": 1792,
        "global_num_experts": 256,
        "topk": 8,
        "dtype": "bf16",
        "ep": 16,
    }
    with pytest.raises(MissingEvidence):
        sim.moe(**kwargs)
    kwargs["distribution"] = "balanced"
    explicit = dict(kwargs)
    del explicit["distribution"]
    assert sim.moe(**kwargs, rank=4) == sim.moe(**explicit, rank=4, histogram=[2] * 8 + [1] * 8)
    with pytest.raises(ValueError):
        sim.moe(**kwargs, histogram=[2] * 16)
    with pytest.raises(ValueError):
        sim.moe(**kwargs, rank=16)
    with pytest.raises(Unsupported):
        sim.moe(**kwargs, tp=2)
    for field in ("signature", "kernel_names"):
        with pytest.raises(ValueError, match="explicit MoE"):
            sim.moe(**kwargs, **{field: "unknown"})
    kwargs.pop("ep")
    assert sim.moe(**kwargs, ep=64) == sim.moe_local(**kwargs, local_num_experts=4)
