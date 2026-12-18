from collections import Counter

import pytest

from harness.validate.paired_sources import CURRENT, OLD
from harness.validate.protocols import metrics, replay


def test_archived_mla_uses_the_same_target_and_predictions():
    groups, controls = replay()
    assert len(groups["decode"]) == 378
    assert len(groups["prefill"]) == 459
    assert Counter({k: len(v) for k, v in groups.items() if "." in k}) == Counter(
        {
            phase + "." + dt: n
            for phase, n in (("decode", 126), ("prefill", 153))
            for dt in ("bf16", "fp8_block", "nvfp4")
        }
    )
    for sm in (148, 160):
        current = metrics(groups["all"], sm, False)
        historic = metrics(groups["all"], sm, True)
        assert current[1] == pytest.approx(historic[1])
        assert current[2][0] > 30
        assert historic[2][0] < 5 and historic[2][1] < 11
        assert historic[1][0] > 30
    assert all(c[OLD] == c["pairs"] for c in controls.values())
    assert [k for k, c in controls.items() if c[CURRENT] != c["pairs"]] == ["gdn"]


def test_ratio_is_pairwise_and_has_the_correct_direction():
    rows = [(2, 4, 10, 1, 3, 4), (20, 40, 100, 1, 3, 4)]
    assert metrics(rows, 148, True)[2] == pytest.approx([20, 20])
    assert metrics(rows, 160, False)[2] == pytest.approx([20, 20])
