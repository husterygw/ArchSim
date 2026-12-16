from copy import deepcopy
from pathlib import Path

import pytest

from arch_sim import commit_speculative, execute, lower, predict, predict_target
from arch_sim.core.codec import load

PROFILE = Path("profiles/sm100/b200/attention/layer.json")


def problem(family, boundary, past, phase="decode", q=1, **kwargs):
    worker = boundary in ("module", "swa_replay") or family in ("kda", "gdn")
    w = dict(
        family=family,
        execution="vllm_worker" if worker else "prepared",
        phase=phase,
        requests=[{"id": str(i), "past_tokens": n, "query_tokens": q} for i, n in enumerate(past)],
        **kwargs,
    )
    if phase == "speculative":
        w["draft_tokens"] = q - 1
    return {"kind": "attention", "boundary": boundary, "precision": "bf16", "workload": w}


def layer(role, past):
    ratio = 0 if role == "swa" else int(role[1])
    return problem("deepseek_v41", "module", past, compress_ratio=ratio, mode=role.split("_")[-1])


def sample(name):
    return load(f"configs/workloads/family_{name}.json")


@pytest.mark.parametrize(
    "file", sorted(Path("configs/workloads").glob("family_*.json")), ids=lambda p: p.stem
)
def test_family(file, monkeypatch):
    q = load(file)
    previous = deepcopy(q)
    plan = lower(q, profile=PROFILE)
    full = execute(plan, profile=PROFILE, trace="full")
    assert full["status"] == "estimated", full
    assert full["event_count"] == len(full["timeline"])
    assert full["parameter_count"] == len(set(full["parameters"])) > 0
    monkeypatch.setenv("ARCHSIM_DISABLE_NATIVE", "1")
    fast = predict(q, profile=PROFILE, solver="exact_fast", sensitivity=True)
    assert fast["solver_info"]["backend"] == "python"
    assert fast["state_delta"] == full["state_delta"]
    assert fast["latency_us"] == pytest.approx(full["latency_us"])
    assert set(fast["counterfactuals"]) == {"tensor", "hbm", "scalar_l2"}
    for target in ("dv105", "b300_148"):
        result = predict_target(
            q, target=target, scenario=True, source_profile=PROFILE, solver="exact_fast"
        )
        if target == "dv105" and q["workload"]["family"] == "deepseek_v41":
            assert result["status"] == "unsupported"
        else:
            assert result["source_us"] == pytest.approx(full["latency_us"])
            assert result["transfer_kind"] == "scenario_only"
    assert q == previous


def test_c1_publication():
    full = predict(layer("c1_full", [384]), profile=PROFILE)
    current = full["versions"]["0"]
    assert {current[k] for k in ("index", "main", "candidates", "topk")} == {385}
    for role in ["c1_reindex", "c1_reuse"]:
        q = layer(role, [384])
        q["workload"]["state_versions"] = {"0": dict(current, swa=384)}
        if role == "c1_reindex":
            q["workload"]["state_versions"]["0"]["topk"] = 384
        y = predict(q, profile=PROFILE)
        assert y["status"] == "estimated", y
        assert y["versions"]["0"]["main"] == 385
        writes = [a["ref"]["tensor_id"] for a in y["state_delta"]["decisions"]]
        assert "r0.main" not in writes and ("r0.topk" in writes) == (role == "c1_reindex")
        q["workload"]["state_versions"]["0"]["main"] -= 1
        assert predict(q, profile=PROFILE)["status"] == "invalid"


def test_c2():
    for p in (128, 129):
        r = predict(layer("c2_full", [p]), profile=PROFILE)
        assert r["versions"]["0"]["main"] == (p + 1) // 2
        writes = [a["ref"]["tensor_id"] for a in r["state_delta"]["decisions"]]
        assert ("r0.main" in writes) == bool(p % 2)
        assert "r0.ring" in writes


@pytest.mark.parametrize("family", ["gdn", "kda"])
@pytest.mark.parametrize("width", [2, 3, 4, 5, 8])
def test_verify(family, width):
    q = problem(family, "module", [111, 112], "speculative", width)
    q["workload"]["requests"][0]["accepted_tokens"] = 1
    r = predict(q, profile=PROFILE)
    assert r["pending"] == ["1"] and r["versions"]["1"]["recurrent"] == 112
    assert r["versions"]["0"]["conv"] == 112
    assert len(r["committed"]["0"]["discarded_slots"]) == width - 1
    assert len(r["state_delta"]["visible"]) == 4
    for bad in ({}, {"1": 0}, {"1": width + 1}, {"1": True}):
        with pytest.raises(ValueError):
            commit_speculative(r, bad)
    new = commit_speculative(r, {"1": width})
    assert new[1]["past_tokens"] == 112 + width and r["pending"] == ["1"]
    q["workload"]["requests"] = new
    assert predict(q, profile=PROFILE)["state_versions"]["1"] == 112 + width


@pytest.mark.parametrize("b", ["core", "module"])
def test_intermediate_state(b):
    q = sample("gdn_chunk") | {"boundary": b}
    r = predict(q, profile=PROFILE)
    assert len(r["steps"]) == 2
    assert len([d for d in r["state_delta"]["decisions"] if d["ref"]["tensor_id"] == "r0.recurrent"]) == 2


def test_reject():
    q = sample("v4")
    q["workload"]["variant"] = "hca"
    assert predict(q, profile=PROFILE)["status"] == "unsupported"
    q = sample("v41")
    q["workload"]["tp"] = 2
    assert predict(q, profile=PROFILE)["status"] == "unsupported"


def test_v4_ring_and_csa_publication():
    r = predict(problem("deepseek_v4", "module", [126, 127], variant="csa"), profile=PROFILE)
    assert [r["versions"][k]["main"] for k in ("0", "1")] == [31, 32]
    for k in ("index_ring", "main_ring"):
        assert r["versions"]["0"][k] == 127 and r["versions"]["1"][k] == 128
    assert r["new_compressed_records"] == 1
