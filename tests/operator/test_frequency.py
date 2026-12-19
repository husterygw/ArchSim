import json
from collections import Counter
from statistics import median

import pytest

from harness.validate.frequency import audit, branches, evidence, paired, scan, speed_ratio
from harness.validate.frequency_sources import NORMAL, SUSPECT, UNKNOWN, clocks


@pytest.mark.parametrize(
    ("sample", "expected"),
    [
        ({"start": {"clocks.sm": "120"}, "end": {"clocks.sm": "1965"}}, UNKNOWN),
        ({"rows": [{"clock": {"sm_mhz": 1965}}, {}]}, UNKNOWN),
        ({"rows": [{"clock": {"sm_mhz": 1965}}]}, NORMAL),
        ({"rows": [{"clock": {"sm_mhz": 1965}}, {"clock": {"sm_mhz": 1500}}]}, SUSPECT),
        ({"duration_us": 1500, "uuid": "GPU-123"}, UNKNOWN),
    ],
)
def test_clock_scope(tmp_path, sample, expected):
    path = tmp_path / "raw.json"
    path.write_text(json.dumps(sample))
    assert clocks(path)[0] == expected


def test_frequency_inventory():
    data = evidence()
    rows = list(audit(data))
    assert len(scan()) >= len({f for r in rows for f in r["inputs"].split(" | ")})
    assert Counter(r["historical"] for r in rows) == {NORMAL: 12, UNKNOWN: 580}
    tiles = [r for r in rows if "first_tile.json.gz" in r["inputs"]]
    assert len(tiles) == 8
    assert all("tile_setup" in r["slot"] and r["historical"] == NORMAL for r in tiles)
    assert all("validation/" not in r["inputs"] for r in rows)
    assert sum(bool(r["probe"]) for r in rows) == 46
    assert sum(bool(r["review"]) for r in rows) == 5
    assert speed_ratio(131, 100, "ns") == speed_ratio(100, 131, "op/us/SM") == 1.31
    assert [r["slot"] for r in rows if r["near_1500"]] == []
    before, *after = data["s3_periods_ns"]
    slot = next(r for r in rows if r["slot"].endswith(".s3_refill"))
    assert 3 * before[1] - before[0] == pytest.approx(slot["reference"])
    assert median(3 * cold - hot for hot, cold in after) == pytest.approx(slot["recheck"])
    assert len(data["nv"]["ratios"]["core_hot"]) + len(data["nv"]["excluded"]) == 331


def test_frequency_replay():
    data = evidence()
    for groups, counts in [(paired(data), [12] * 4 + [11] + [12] * 3), (branches(data), [48, 48, 66, 66])]:
        for (_, old, new), count in zip(groups, counts, strict=True):
            assert len(old) == len(new) == count
            assert sorted(v for v, _ in old) == sorted(v for v, _ in new)
