import pytest

from llm_verifier.fine_grained_reward import extract_score


@pytest.mark.parametrize(
    "first_fused,last_fused",
    [(False, True), (True, False), (True, True), (False, False)],
)
def test_final_tag_wins_regardless_of_token_boundary(first_fused, last_fused):
    first_prefix, first_score = (
        ("<score_A", ">A") if first_fused else ("<score_A>", "A")
    )
    last_prefix, last_score = ("<score_A", ">T") if last_fused else ("<score_A>", "T")
    tokens = [
        first_prefix,
        first_score,
        "</score_A>",
        last_prefix,
        last_score,
        "</score_A>",
    ]
    alternatives = [[], [(first_score, 0.0)], [], [], [(last_score, 0.0)], []]
    assert extract_score("".join(tokens), tokens, alternatives, "<score_A>") == 0.0


def test_whitespace_sample_does_not_advance_score_distribution():
    tokens = ["<score_A>", " ", "</score_A>"]
    assert (
        extract_score("".join(tokens), tokens, [[], [("A", 0.0)], []], "<score_A>")
        == 1.0
    )


def test_prefix_without_closing_angle_bracket_is_not_a_tag():
    tokens = ["<score_A>", "A", "</score_A>", "<score_A", "T"]
    assert (
        extract_score(
            "".join(tokens),
            tokens,
            [[], [("A", 0.0)], [], [], [("T", 0.0)]],
            "<score_A>",
        )
        == 1.0
    )
