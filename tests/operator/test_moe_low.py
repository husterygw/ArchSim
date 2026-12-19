from dataclasses import replace
from pathlib import Path

import pytest
from conftest import compare

from arch_sim import Session, execute, lower, predict, predict_target
from arch_sim.cli import main
from arch_sim.core.codec import load
from arch_sim.operators.moe.recipes.sm100.precision import DTYPES
from arch_sim.operators.moe.recipes.sm100.precision import MXFP4 as MX
from harness.validate.routes import TARGETS

DEST = Path("profiles/sm100/b200/moe")


def sample(dt):
    return load(f"configs/workloads/moe_{dt}.json"), DEST / (dt + ".json")


@pytest.mark.parametrize("dt", DTYPES)
def test_moe_plan_and_execution(dt, tmp_path, monkeypatch):
    q, path = sample(dt)
    w = q["workload"]
    plan = lower(q, profile=path)
    assert plan.accounting.logical_flops == 6 * sum(w["histogram"]) * w["hidden_size"] * w["inter_size"]
    assert plan.accounting.issued_flops >= plan.accounting.logical_flops
    r = predict(q, profile=path, sensitivity=True)
    assert r["status"] == "estimated" and r["selection"] == "inferred"
    assert r["parameter_count"] == len(set(r["parameters"])) <= 20
    assert r["traffic"]["scales"] > 0
    assert all(cf["speedup"] >= 1 - 1e-10 for cf in r["counterfactuals"].values())
    for flag in ("0", "1"):
        monkeypatch.setenv("ARCHSIM_DISABLE_NATIVE", flag)
        fast = execute(plan, profile=path, solver="exact_fast", sensitivity=True)
        if flag == "1":
            assert fast["solver_info"]["backend"] == "python"

        def strip(v):
            return {k: x for k, x in v.items() if k not in ("run_hash", "solver_info")}

        compare(strip(fast), strip(r))
    full = execute(plan, profile=path, trace="full", solver="exact_fast")
    assert len(full["timeline"][0]["events"]) == r["event_count"]
    assert full["latency_us"] == r["latency_us"]
    assert execute(replace(plan, tensors=plan.tensors[:-1]), profile=path)["status"] == "invalid"
    calls = [{"id": k, "plan": plan} for k in ("a", "b")]
    assert Session(profile=path).run(calls)["status"] == "unsupported"
    out = tmp_path / "estimate.json"
    assert (
        main(
            [
                "predict",
                "--problem",
                f"configs/workloads/moe_{dt}.json",
                "--profile",
                str(path),
                "--out",
                str(out),
            ]
        )
        == 0
    )
    assert load(out)["latency_us"] == r["latency_us"]


@pytest.mark.parametrize("dt", DTYPES)
def test_moe_capture(dt, tmp_path):
    from arch_sim.registry import problem
    from harness.validate.accuracy import read

    q = next(
        problem(s)
        for k, _, s, _ in read("data/raw/b200/validation/workers.json.gz")
        if k == "moe." + dt + ".observed"
    )
    path = tmp_path / "profile.json"
    path.write_bytes((DEST / (dt + ".json")).read_bytes())
    auto = replace(q, workload={k: v for k, v in q.workload.items() if k != "kernel_names"})
    assert predict(q, profile=path)["selection"] == "observed"
    # The hardware profile is self-contained. Automatic dispatch uses the
    # bundled SM100 software inventory, even for an external profile.
    assert predict(auto, profile=path)["selection"] == "inferred"
    q.workload["kernel_names"][0].pop()
    assert predict(q, profile=path)["status"] == "unsupported"


@pytest.mark.parametrize("dt", DTYPES)
def test_moe_transfer(dt):
    q, path = sample(dt)
    base = predict(q, profile=path)
    assert predict_target(q, target="b300_148", source_profile=path)["status"] == "missing_evidence"
    for target in TARGETS:
        r = predict_target(q, target=target, scenario=True, source_profile=path, solver="exact_fast")
        if dt == MX and target.startswith("dv"):
            assert r["status"] == "unsupported"
            continue
        assert r["source_us"] == pytest.approx(base["latency_us"])
        assert r["latency_us"] > 0 and r["plan_hash"] == base["plan_hash"]
        if target != "b200":
            assert r["transfer_kind"] == "scenario_only"
            assert r["scenario_us"]["low"] >= r["latency_us"] >= r["scenario_us"]["high"]
