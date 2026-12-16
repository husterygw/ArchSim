"""Exact acceleration must preserve reference semantics beyond latency."""

import os
from dataclasses import replace
from importlib.util import find_spec

import pytest
from conftest import ROOT, compare

from arch_sim import Session, execute, lower, predict
from arch_sim.core.codec import load
from arch_sim.operators.common.recipes.sm100.matmul import packet_steps, stream_ns

FIXED = ROOT / "profiles/sm100/b200/common/fixed.json"
PROD = ROOT / "profiles/sm100/b200/common/production.json"

FAST = "exact_fast"
CPP = find_spec("arch_sim.fast._native") is not None and os.getenv("ARCHSIM_DISABLE_NATIVE") != "1"


def sample(name):
    return load(ROOT / f"configs/workloads/{name}.json")


def same(ref, r):
    assert ref["status"] == r["status"] == "estimated", r.get("reason")
    info = r.pop("solver_info")
    compare(ref, r)
    return info


@pytest.mark.parametrize(
    "name", ["gemm", "attention", "moe", "production_gemm", "production_dsa", "production_moe"]
)
@pytest.mark.parametrize("python_only", [True, False])
def test_paths(name, python_only, monkeypatch):
    profile = PROD if name.startswith("production") else FIXED
    if python_only:
        monkeypatch.setenv("ARCHSIM_DISABLE_NATIVE", "1")
    p = sample(name)
    ref = predict(p, profile=profile)
    info = same(ref, predict(p, profile=profile, solver=FAST))
    assert info["backend"] == ("cpp" if CPP and not python_only else "python")
    assert info["used"] == FAST
    if info["backend"] == "cpp":
        assert info["compiler"] and info["abi"] and 0 < info["native_events"] <= info["events"]
    if python_only and name == "production_gemm":
        assert info["stream_reuses"] > 0


def test_session_plan_rebinding_and_trace():
    p = sample("attention")
    plan = lower(p, profile=FIXED)
    s = Session(profile=FIXED)
    same(s.run([{"id": "test", "plan": plan}]), s.run([{"id": "test", "plan": plan}], solver=FAST))
    assert execute(replace(plan, recipe_id="bad"), profile=FIXED, solver=FAST)["status"] == "invalid"
    ref = execute(plan, profile=FIXED, trace="full")
    info = same(ref, execute(plan, profile=FIXED, trace="full", solver=FAST))
    assert info["used"] == "reference" and "trace" in info["fallback"]
    assert predict(p, profile=FIXED, solver="approx_fast")["status"] == "unsupported"


def test_credit_recurrence():
    for steps in (1, 5, 6, 7, 16, 17, 150, 513):
        for latency in (0, 5, 5.1, 10, 30):
            for interval in (0.5, 1.0, 4.0):
                for burst, mma in ((1.0, 2.0), (2.0, 1.0)):
                    args = steps, latency, interval, burst, mma
                    assert stream_ns(*args) == pytest.approx(list(packet_steps(*args))[-1][1])
