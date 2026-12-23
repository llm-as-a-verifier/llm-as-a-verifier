from collections import UserDict
from types import MappingProxyType

import pytest

from llm_verifier import compare


@pytest.mark.parametrize(
    "criteria",
    [
        {"Accuracy": "Does it match the required output?"},
        UserDict(Accuracy="Does it match the required output?"),
        [
            MappingProxyType(
                {
                    "name": "Accuracy",
                    "description": "Does it match the required output?",
                }
            )
        ],
    ],
)
def test_compare_keeps_criterion_description(criteria, monkeypatch):
    def verify(client, prompt, model, *, images):
        assert "Does it match the required output?" in prompt
        return "<score_A>A</score_A><score_B>T</score_B>", None, None

    monkeypatch.setattr("llm_verifier.fine_grained_reward.call_verifier", verify)
    assert compare(
        "Choose the right output.", "yes", "no", criteria=criteria, client=object()
    ) == (1.0, 0.0)
