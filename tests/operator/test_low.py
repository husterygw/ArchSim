from dataclasses import replace
from pathlib import Path

import pytest
from conftest import compare

from arch_sim import ExecutionPlan, Session, execute, lower, predict, predict_target
from arch_sim.cli import main
from arch_sim.core.codec import load, save
from arch_sim.operators.gemm.recipes.sm100.low import KINDS

ROOT = Path(__file__).resolve().parents[2]
PROFILES = ROOT / "profiles/sm100/b200/gemm"


def spec(dt, shape=(128, 4096, 7168)):
    return {"kind": "gemm", "precision": dt, "boundary": "library", "workload": dict(zip("mnk", shape))}


def path(dt):
    return PROFILES / (dt + ".json")


@pytest.mark.parametrize(
    ("dt", "shape", "route"),
    [
        ("fp8", (1, 1025, 1041), "swap32"),
        ("fp8", (17, 128, 2048), "swap64"),
        ("fp8", (64, 256, 2048), "direct64"),
        ("fp8", (64, 256, 4095), "swap64"),
        ("fp8", (256, 2048, 128), "direct128"),
        ("fp8", (257, 256, 4096), "direct256"),
        ("fp8_block", (17, 4096, 4096), "deep"),
        ("fp8_block", (1, 2080, 4096), "cutlass"),
        ("fp8_block", (32, 96, 96), "cutlass_scalar"),
        ("fp8_block", (32, 65, 96), "triton"),
        ("nvfp4", (32, 65, 144), "cute"),
    ],
)
def test_dispatch(dt, shape, route, monkeypatch):
    profile = path(dt)
    plan = lower(spec(dt, shape), profile=profile)
    assert ExecutionPlan.parse(plan.export()) == plan
    result = execute(plan, profile=profile, sensitivity=True)
    assert result["status"] == "estimated" and result["selection"] == route
    assert result["latency_us"] == pytest.approx(sum(result["service_us"].values()))
    assert result["parameter_count"] == len(set(result["parameters"]))
    assert result["geometry"]["activation_scale"] == sum(
        t.storage_bytes
        for t in plan.tensors
        if t.ref.tensor_id in ("sa", "sa_fp32") and (route != "deep" or t.encoding == "ue8m0")
    )
    assert set(result["counterfactuals"]) == {"tensor", "hbm", "copy", "l2", "l2_capacity", "scalar", "sm"}
    result.pop("run_hash")
    result.pop("solver_info")
    for flag in ["1", "0"]:
        monkeypatch.setenv("ARCHSIM_DISABLE_NATIVE", flag)
        fast = predict(spec(dt, shape), profile=profile, solver="exact_fast", sensitivity=True)
        fast.pop("run_hash")
        fast.pop("solver_info")
        compare(result, fast)
    trace = execute(plan, profile=profile, trace="full", solver="exact_fast")
    assert trace["timeline"] and trace["solver_info"]["backend"] == "reference"


def test_physical_scales():
    p = lower(spec("nvfp4", (32, 65, 144)), profile=path("nvfp4"))
    t = {t.ref.tensor_id: t for t in p.tensors}
    assert t["w"].storage_shape == (6, 96, 80)
    assert t["sw"].storage_shape == (6, 128, 12)
    assert t["a"].storage_bytes == 32 * 80 and len(t["a"].scale_refs) == 2
    assert p.accounting.logical_flops == 2 * 32 * 65 * 144
    assert p.accounting.counts["padded_flops"] == 2 * 32 * 96 * 160
    q = lower(spec("fp8_block", (17, 4096, 4096)), profile=path("fp8_block"))
    st = {t.ref.tensor_id: t for t in q.tensors}
    assert st["sw"].storage_bytes == 6 * 4096 * 8 * 4
    assert st["sa"].storage_shape == (20, 32)
    assert st["w"].scale_refs == (st["sw"].ref,)


@pytest.mark.parametrize("dt", KINDS)
def test_public_guards(dt, tmp_path):
    p = path(dt)
    q = spec(dt)
    assert predict(q)["status"] == "missing_evidence"
    assert predict(q, profile=path("fp8" if dt != "fp8" else "nvfp4"))["status"] == "missing_evidence"
    assert predict(q, mode="compat")["status"] == "unsupported"
    assert (
        predict(q | {"workload": q["workload"] | {"cache": "eager"}}, profile=p)["status"] == "unsupported"
    )
    assert predict(spec(dt, (True, 128, 128)), profile=p)["status"] == "invalid"
    plan = lower(q, profile=p)
    bad = replace(plan, tensors=plan.tensors[:-1])
    assert execute(bad, profile=p)["status"] == "invalid"
    inv = [{"id": name, "plan": plan} for name in ("x", "y")]
    assert Session(profile=p).run(inv)["status"] == "unsupported"
    altered = tmp_path / "bad.json"
    save(altered, load(p) | {"hbm": 1})
    assert predict(q, profile=altered)["status"] == "invalid"
    assert predict_target(q, target="dv105", source_profile=p)["status"] == "missing_evidence"
    for target in ["b300_148", "b300_160", "dv100p", "dv105"]:
        r = predict_target(q, target=target, scenario=True, source_profile=p)
        assert r["transfer_kind"] == "scenario_only"
        assert r["source_us"] == predict(q, profile=p)["latency_us"]
        assert r["scenario_us"]["low"] >= r["latency_us"] >= r["scenario_us"]["high"]
        if target.startswith("b300"):
            assert r["tensor_flops_s"] == (1.4e16 if dt == "nvfp4" else 4.5e15)
    out = tmp_path / "measurement.json"
    assert (
        main(
            [
                "predict",
                "--problem",
                str(ROOT / f"configs/workloads/{dt}.json"),
                "--profile",
                str(p),
                "--out",
                str(out),
            ]
        )
        == 0
    )
    assert load(out)["plan_hash"] == lower(load(ROOT / f"configs/workloads/{dt}.json"), profile=p).plan_hash


def test_rejections():
    for dt, shape in [("fp8_block", (1, 81, 256)), ("nvfp4", (2, 128, 17))]:
        assert predict(spec(dt, shape), profile=path(dt))["status"] == "unsupported"
