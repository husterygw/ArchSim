"""Model dimensions, expert ownership, software policies and graph accounting."""

from copy import deepcopy

import pytest

from arch_sim import ArchSim, MissingEvidence, Unsupported, predict, predict_target
from harness.validate.accuracy import read
from harness.validate.moe_general import TYPES, software
from harness.validate.routes import path
from microbench.recipes.moe.general_archive import DEST

BASE = {
    "num_tokens": 13,
    "hidden_size": 3072,
    "intermediate_size": 3072,
    "global_num_experts": 64,
    "topk": 8,
    "distribution": "balanced",
}


@pytest.fixture(scope="module")
def simulator():
    return ArchSim()


@pytest.mark.parametrize("dt", TYPES)
def test_tp_and_uneven_ep(simulator, dt):
    assert simulator.moe(**BASE, dtype=dt, tp=2) == simulator.moe_local(
        **(BASE | {"intermediate_size": 1536}), local_num_experts=64, dtype=dt
    )
    shape = BASE | {"dtype": dt, "global_num_experts": 64}
    assert simulator.moe(**shape, ep=3, rank=2) == simulator.moe_local(
        **shape, local_num_experts=21, expert_ids=list(range(43, 64))
    )


@pytest.mark.parametrize("dt", TYPES)
def test_empty_rank_no_projection_work(simulator, dt):
    kw = BASE | {"dtype": dt, "num_tokens": 1, "global_num_experts": 256}
    auto = simulator.moe(**kw, ep=64, rank=63)
    boundary = {
        "nvfp4": "prepared_routing_to_combined_tokens",
        "mxfp4_mxfp8": "prepared_mxfp8_to_local_combined_tokens",
    }.get(dt, "prepared_router_logits_to_combined_tokens")
    spec = {
        "kind": "moe",
        "precision": dt,
        "boundary": boundary,
        "workload": {
            "num_tokens": 1,
            "hidden_size": 3072,
            "inter_size": 3072,
            "global_num_experts": 256,
            "num_experts": 4,
            "topk": 8,
            "expert_offset": 252,
            "histogram": [0] * 4,
        },
    }
    result = predict(
        spec, profile=path("common/production" if dt == "bf16" else "moe/" + dt), solver="exact_fast"
    )
    assert 0 < auto and result["latency_us"] == pytest.approx(auto * 1e6)
    assert result["work"]["issued_flops"] == 0


def test_partition_guards_and_cache(simulator):
    kw = BASE | {"dtype": "fp8"}
    assert simulator.moe(**kw) == simulator.moe(**kw)
    with pytest.raises(ValueError, match="unknown MoE selection strategy"):
        simulator.moe(**kw, strategy="unknown")
    with pytest.raises(ValueError):
        simulator.moe(**kw, tp=True)
    with pytest.raises(ValueError):
        simulator.moe(**kw, tp=7)
    with pytest.raises(Unsupported):
        simulator.moe(**(kw | {"intermediate_size": 1536}), tp=16)
    with pytest.raises(Unsupported):
        simulator.moe_local(**kw, local_num_experts=2, expert_ids=[1, 3])
    with pytest.raises(ValueError):
        simulator.moe_local(**kw, local_num_experts=4, tp=2)
    with pytest.raises(MissingEvidence):
        simulator.moe(**kw, strategy="replay")
    with pytest.raises(ValueError):
        simulator.moe(**kw, strategy="heuristic", autotune=True)


def test_exported_software_evidence():
    data = read(DEST)
    software(data)
    assert set(data) == {"software", "shapes", "valid", "oracle", "general", "fresh", "top2"}
    assert (len(data["general"]), len(data["fresh"]), len(data["top2"])) == (360, 240, 20)
    assert all(set(r["clocks"]) == {"1965"} for k in ("general", "fresh", "top2") for r in data[k])
    assert len(data["oracle"]) == 718
    assert len(data["valid"]) == 19386


@pytest.mark.parametrize("dt", TYPES)
@pytest.mark.parametrize("strategy", ["source_fixed", "heuristic", "auto"])
def test_target_policy_matches_public_rank_call(dt, strategy):
    sim = ArchSim("b300_160", scenario=True, cache_size=0)
    kw = BASE | {"dtype": dt, "strategy": strategy, "tp": 2}
    expected = sim.moe(**kw)
    spec = {
        "kind": "moe",
        "precision": dt,
        "boundary": "prepared_mxfp8_to_local_combined_tokens"
        if dt == "mxfp4_mxfp8"
        else "prepared_router_logits_to_combined_tokens",
        "workload": {
            "num_tokens": 13,
            "hidden_size": 3072,
            "inter_size": 3072,
            "num_experts": 64,
            "topk": 8,
            "distribution": "balanced",
            "strategy": strategy,
            "tp": 2,
        },
    }
    before = deepcopy(spec)
    profile = path("common/production" if dt == "bf16" else "moe/" + dt)
    result = predict_target(
        spec, source_profile=profile, scenario=True, target="b300_160", solver="exact_fast"
    )
    assert spec == before
    assert result["latency_us"] == pytest.approx(expected * 1e6)
    if strategy == "source_fixed":
        assert result["target_route"] != "reselected"
