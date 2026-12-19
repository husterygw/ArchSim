from dataclasses import replace
from pathlib import Path

import pytest

from arch_sim import Session, execute, lower, predict, predict_target
from arch_sim.core.codec import load, save
from harness.validate.routes import TARGETS

LIVE = Path("profiles/sm100/b200/attention/production.json")


def sample(name):
    return load(f"configs/workloads/attention_{name}.json")


@pytest.mark.parametrize(
    "file", sorted(Path("configs/workloads").glob("attention_*.json")), ids=lambda p: p.stem
)
def test_worker_io(file, monkeypatch):
    q = load(file)
    plan = lower(q, profile=LIVE)
    full = execute(plan, profile=LIVE, trace="full")
    assert full["status"] == "estimated"
    assert full["event_count"] == len(full["timeline"])
    assert full["latency_us"] == pytest.approx(sum(full["service_us"].values()))
    assert full["parameter_count"] == len(set(full["parameters"])) > 0
    actions = [e["event_id"].split("/")[-1] for e in full["timeline"] if "/kv." in e["event_id"]]
    writing = q["boundary"] in ("module", "kv_update")
    expected = ["kv.publish", "kv.commit"] if writing else ["kv.read"]
    if q["boundary"] == "module" and q["workload"]["phase"] == "decode":
        expected.append("kv.read")
    assert actions == expected
    assert full["state_delta"]["visible"][0]["version"] == 1
    monkeypatch.setenv("ARCHSIM_DISABLE_NATIVE", "1")
    fast = predict(q, profile=LIVE, solver="exact_fast")
    assert fast["solver_info"]["backend"] == "python"
    assert fast["latency_us"] == pytest.approx(full["latency_us"])
    assert fast["state_delta"] == full["state_delta"]


@pytest.mark.parametrize("projection", ["bf16", "fp8_block", "nvfp4"])
@pytest.mark.parametrize(
    "phase,cache,compute,backend",
    [
        ("decode", "bf16", "bf16", "FLASHINFER_MLA"),
        ("decode", "fp8", "bf16", "FLASHINFER_MLA"),
        ("prefill", "bf16", "bf16", "FLASH_ATTN"),
        ("prefill", "fp8", "bf16", "FLASH_ATTN"),
        ("prefill", "fp8", "fp8", "TRTLLM_RAGGED"),
    ],
)
def test_module(phase, cache, compute, backend, projection):
    q = sample("mla_module_" + phase)
    q["workload"].update(kv_dtype=cache, prefill_compute_dtype=compute, projection_dtype=projection)
    r = predict(q, profile=LIVE, sensitivity=True)
    assert r["geometry"]["backend"] == backend
    stages = r["service_us"]
    assert {"input_proj", "dual_norm", "rope", "kv_update", "core", "output_proj"} <= stages.keys()
    assert ("qkv_convert" in stages) == (compute == "fp8")
    assert ("output_proj_quant" in stages) == (projection != "bf16")
    assert "input_proj_quant" not in stages
    assert ("current_kv_proj" in stages) == (phase == "prefill")
    assert ("q_absorb" in stages) == (phase == "decode")
    assert all(v["speedup"] >= 1 - 1e-10 for v in r["counterfactuals"].values())


@pytest.mark.parametrize("target", TARGETS)
def test_transfer(target):
    q = sample("mla_module_decode")
    ref = predict(q, profile=LIVE)
    r = predict_target(q, source_profile=LIVE, target=target, scenario=True, solver="exact_fast")
    assert r["source_us"] == pytest.approx(ref["latency_us"])
    assert r["transfer_kind"] == ("source_replay" if target == "b200" else "scenario_only")
    assert r["scenario_us"]["center"] == r["latency_us"]


def test_shared_pages_and_chunks():
    q = sample("dense_bf16_core")
    w = q["workload"]
    w["requests"] = [
        {"id": str(i), "past_tokens": 32, "query_tokens": 1, "pages": [1, 2, i + 3]} for i in range(4)
    ]
    assert predict(q, profile=LIVE)["geometry"]["unique_pages"] == 6
    w["requests"][2]["pages"][-1] = 3
    assert predict(q, profile=LIVE)["status"] == "invalid"
    w["cache"] = "cold"
    assert predict(q, profile=LIVE)["geometry"]["unique_pages"] == 5
    q = sample("chunk_fp8_forward_mha")
    q["workload"]["workspace_tokens"] = 64
    result = predict(q, profile=LIVE)
    assert len(result["geometry"]["chunks"]) > 1 and "gather" in result["service_us"]
    assert "kv_update" not in result["service_us"]
    q["workload"]["workspace_tokens"] = 65
    assert predict(q, profile=LIVE)["status"] == "invalid"


def test_worker_guards(tmp_path):
    q = sample("mla_module_decode")
    plan = lower(q, profile=LIVE)
    assert execute(replace(plan, tensors=plan.tensors[:-1]), profile=LIVE)["status"] == "invalid"
    assert Session(profile=LIVE).run([{"id": k, "plan": plan} for k in "ab"])["status"] == "unsupported"
    assert predict(q)["status"] == "missing_evidence"
    bad = tmp_path / "profile.json"
    save(bad, load(LIVE) | {"module": {}})
    assert predict(q, profile=bad)["status"] == "invalid"
    for field, val in [
        ("tp", 129),
        ("phase", "prefill"),
        ("q_heads", 512),
        ("prefill_compute_dtype", "fp8"),
        ("projection_dtype", "fp8"),
        ("page_size", 64),
    ]:
        other = q | {"workload": q["workload"] | {field: val}}
        assert predict(other, profile=LIVE)["status"] == "unsupported"
    q["workload"].update(tp=4, q_heads=32)
    q["workload"]["requests"][0]["past_tokens"] -= 1
    assert predict(q, profile=LIVE)["status"] == "estimated"
    assert (
        predict(sample("chunk_fp8_core") | {"boundary": "kv_update"}, profile=LIVE)["status"] == "estimated"
    )
