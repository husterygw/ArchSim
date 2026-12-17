from copy import deepcopy
from pathlib import Path

import pytest

from arch_sim import Invocation, Session, lower, predict, predict_target
from arch_sim.cli import parse
from arch_sim.core.codec import load, save
from arch_sim.hardware.calibration import expand
from arch_sim.hardware.profile import inspect
from harness.calibrate.__main__ import verify
from harness.validate.__main__ import SUITE, check
from harness.validate.accuracy import read
from harness.validate.report import pdl
from harness.validate.routes import TARGETS, path


def test_offline_rebuild():
    assert verify() == 31


def test_one_invocation_only():
    q = load("configs/workloads/gemm.json")
    profile = path("common/fixed")
    p = lower(q, profile=profile)
    session = Session(profile=profile)
    for bundle in ([], [Invocation("a", p), Invocation("b", p)]):
        assert session.run(bundle)["status"] == "unsupported"
    assert predict_target([q, q], source_profile=profile, target="b200")["status"] == "unsupported"
    with pytest.raises(SystemExit):
        parse(["run-many"])
    assert predict(q, profile=profile, mode="compat")["status"] == "unsupported"


def test_bound_profile_integrity(tmp_path):
    d = load(path("attention/layer"))
    d["critical"]["v4"]["index_busy_us"] += 1
    save(tmp_path / "layer.json", d)
    with pytest.raises(ValueError, match="hash"):
        inspect(tmp_path / "layer.json")
    doc = load(path("gemm/fp8"))
    assert "hbm" in expand(deepcopy(doc))
    doc["hbm"] = 1
    with pytest.raises(ValueError, match="duplicate"):
        expand(doc)


def test_suite_contract():
    suite = load(SUITE)
    assert len(suite) == 346 and len({r["recipe"] for r in suite.values()}) == 50
    for row in suite.values():
        assert set(row["targets"]) == set(TARGETS)
        assert path(row["profile"]).is_file()
        for value in row["targets"].values():
            if value["status"] == "estimated":
                assert value["latency_us"] > 0
            else:
                assert value["status"] in ("unsupported", "missing_evidence")
                assert value["latency_us"] is None
    with pytest.raises(ValueError, match="input"):
        check({}, suite)


def test_overlap_and_activation_inputs():
    assert "nvfp4" in pdl()
    rows = read(Path("data/raw/b200/validation/activation.json.gz"))
    assert len(rows) == 628
    assert len({(dt, tuple(shape)) for dt, _, shape, _, _ in rows}) == len(rows)


def test_calibration_uses_only_measurement_inputs(tmp_path, monkeypatch):
    from arch_sim.hardware import calibration
    from harness.calibrate import __main__ as builder

    # No implicit fallback to an installed bank, even after a cached prediction.
    def blocked():
        pytest.fail("calibration opened the packaged service bank")

    monkeypatch.setattr(calibration, "_registry", blocked)
    monkeypatch.setattr(builder, "PUBLISHED", tmp_path / "no-release")
    candidate = tmp_path / "candidate"
    hashes = builder.rebuild(candidate)
    assert len(hashes) == 32
    assert inspect(candidate / "attention/layer.json")["schema"] == "b200.attention.families.1"
    with pytest.raises(ValueError, match="empty output"):
        builder.rebuild(candidate)
    bank = load(candidate / "services.json")
    bank["services"]["linear"]["values"]["hbm"] *= 2
    save(candidate / "services.json", bank)
    with pytest.raises(ValueError, match="service digest"):
        inspect(candidate / "gemm/fp8.json")


def test_measurement_panels_require_no_cuda():
    from microbench.recipes.attention.panel import COHORTS, panel
    from microbench.recipes.gemm.probe import grid
    from microbench.recipes.moe.collect import cases

    assert len({case["id"] for case in cases()}) == 384
    assert len(COHORTS) == 9
    assert all(panel(dtype, *modes) for dtype, modes in COHORTS)
    assert all(isinstance(shape, tuple) and min(shape) > 0 for shape in grid("token"))
