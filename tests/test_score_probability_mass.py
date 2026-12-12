import pytest

from llm_verifier.fine_grained_reward import extract_score


@pytest.mark.parametrize(
    ("literal", "alternatives", "expected"),
    [
        ("A", [("A", -9999.0), ("T", -9999.0)], 1.0),
        ("?", [("T", -9999.0)], 0.5),
        ("A", [("A", -9999.0), ("T", 0.0)], 0.0),
    ],
)
def test_score_distribution_requires_positive_mass(literal, alternatives, expected):
    tokens = ["<score_A>", literal, "</score_A>"]
    assert (
        extract_score("".join(tokens), tokens, [[], alternatives, []], "<score_A>")
        == expected
    )
