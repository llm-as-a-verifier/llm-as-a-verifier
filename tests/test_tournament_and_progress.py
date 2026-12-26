import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llm_verifier.pivot_tournament import bradley_terry, select_pivots
from llm_verifier.progress import (
    LETTER_TO_VALUE,
    _expected_value_from_alts,
    extract_progress_scores,
)


def test_select_pivots_non_positive_k_returns_empty():
    assert select_pivots([1.0, 2.0, 3.0], [1, 1, 1], 0) == []
    assert select_pivots([1.0, 2.0, 3.0], [1, 1, 1], -1) == []
    assert select_pivots([1.0, 2.0, 3.0], [1, 1, 1], 2) == [2, 1]


def test_bradley_terry_handles_extreme_differences_and_rejects_non_finite():
    assert bradley_terry(-1000.0, 0.0) == 0.0
    assert bradley_terry(1000.0, 0.0) == 1.0
    assert bradley_terry(0.5, 0.5) == pytest.approx(0.5)
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="finite"):
            bradley_terry(bad, 0.0)


def test_expected_value_from_alts_ignores_non_finite_logprobs():
    assert _expected_value_from_alts([("A", float("-inf"))]) is None
    assert _expected_value_from_alts([("A", float("nan")), ("T", float("inf"))]) is None

    val = _expected_value_from_alts([("A", float("-inf")), ("T", 0.0)])
    assert val == pytest.approx(LETTER_TO_VALUE["T"])
    assert math.isfinite(val)

    scores = extract_progress_scores(
        "<c1>T</c1>",
        ["<c1>", "T", "</c1>"],
        [[("<c1>", 0.0)], [("T", float("-inf"))], [("</c1>", 0.0)]],
        1,
    )
    assert scores == [pytest.approx(LETTER_TO_VALUE["T"])]
