"""Offline checks for measurement lineage and frequency selection."""

import os
import sys
from types import SimpleNamespace

import pytest

from arch_sim.core.codec import save
from microbench.common import clocks
from microbench.recipes.attention import archive


def test_nvml_monitor_scopes_child_and_reports_failure(monkeypatch):
    stopped = []
    fake = SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlShutdown=lambda: stopped.append(True),
        nvmlDeviceGetHandleByIndex=lambda i: i,
        nvmlDeviceGetUUID=lambda i: f"GPU-{i}",
        nvmlDeviceGetUtilizationRates=lambda h: SimpleNamespace(gpu=0),
        nvmlDeviceGetClockInfo=lambda h, kind: 1965 if kind == 1 else 3996,
        nvmlDeviceGetCurrentClocksThrottleReasons=lambda h: 0,
        NVML_CLOCK_SM=1,
        NVML_CLOCK_MEM=2,
    )
    monkeypatch.setitem(sys.modules, "pynvml", fake)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "other")
    child = "import os,time; time.sleep(.04); raise SystemExit(3 if os.environ['CUDA_VISIBLE_DEVICES']=='GPU-4' else 4)"
    record = clocks.monitor(4, [sys.executable, "-c", child])
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "other"
    assert record["returncode"] == 3 and record["samples"][0][1:] == [1965, 0, 3996, 0]
    assert stopped == [True]


def test_trace_windows_and_device(tmp_path):
    record = {"uuid": "GPU-x", "samples": [[1, 1500, 0], [2, 1965, 98], [3, 1500, 0]]}
    clocks.check_device(record, {"uuid": "x"})
    assert archive.stable(record) == archive.stable(record, start=1, end=2) == {"1965": 1}
    with pytest.raises(ValueError, match="devices"):
        clocks.check_device(record, {"uuid": "y"})
    for start, end in [(1, 3), (5, 6)]:
        with pytest.raises(ValueError, match="1965"):
            archive.stable(record, start=start, end=end)
    save(tmp_path / "bad.clocks", dict(record, returncode=1))
    with pytest.raises(ValueError, match="failed"):
        clocks.trace(tmp_path / "bad.clocks")


def test_first_qualified_worker_wins(tmp_path):
    runs = []
    for tag, mhz, us in [("initial", 1500, 1), ("again", 1965, 7), ("last", 1965, 3)]:
        folder = tmp_path / tag
        path = folder / "1-256.json"
        clock = folder.with_suffix(".clocks")
        save(path, {"uuid": "x", "vllm": "0.32.0", "b": 1, "length": 256, "samples": [{"us": us}] * 3})
        save(clock, {"uuid": "GPU-x", "samples": [[path.stat().st_mtime, mhz, 100]]})
        runs.append(("fp8", tag, folder, clock))
    groups, excluded = archive.workers(runs)
    (row,) = groups["fp8"]
    assert row["repeat"] and row["samples"][0]["us"] == 7
    assert excluded == [
        {"kind": "fp8", "file": "1-256.json", "run": "initial", "sm_mhz_counts": {"1500": 1}}
    ]


def test_archive_refuses_missing_or_mismatched_projection(tmp_path):
    save(tmp_path / "fp8_block.clocks", {"uuid": "GPU-x", "samples": [[1, 1965, 90]]})
    probe = tmp_path / "fp8_block.jsonl"
    probe.write_text("")
    with pytest.raises(ValueError, match="incomplete"):
        archive.projection(tmp_path)
    probe.write_text('{"uuid":"y"}\n')
    with pytest.raises(ValueError, match="devices"):
        archive.projection(tmp_path)
