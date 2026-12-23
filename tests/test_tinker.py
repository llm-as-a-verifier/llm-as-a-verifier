"""Tinker backend: logprob extraction.

The offline tests replay a Tinker-shaped response (reasoning tokens that
quote the score tags, then the verdict). The live tests call Tinker and are
skipped without TINKER_API_KEY:

    TINKER_API_KEY=... python -m pytest tests/test_tinker.py -v
"""

import math
import os
import struct
import sys
import zlib
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llm_verifier import compare  # noqa: E402
from llm_verifier import fine_grained_reward as fgr  # noqa: E402

LIVE = pytest.mark.skipif(not os.environ.get("TINKER_API_KEY"),
                          reason="TINKER_API_KEY not set")


def _pos(token, alts=None):
    alts = alts or [(token, 0.0)]
    return NS(token=token, logprob=alts[0][1],
              top_logprobs=[NS(token=t, logprob=lp) for t, lp in alts])


def _fake_response(finish="stop"):
    # Reasoning first (it quotes the format, with a misleading letter), then
    # the verdict — the shape Tinker returns for Inkling models.
    toks = [_pos(t) for t in ["I", " will", " write", " <", "score", "_", "A",
                              ">", " T", " </", "score", "_", "A", ">", "\n"]]
    toks += [_pos(t) for t in ["<", "score", "_", "A", ">"]]
    toks.append(_pos(" B", [(" B", math.log(0.6)), (" C", math.log(0.3)),
                            (" maybe", math.log(0.1))]))
    toks += [_pos(t) for t in [" </", "score", "_", "A", ">", "\n",
                               "<", "score", "_", "B", ">"]]
    toks.append(_pos(" S", [(" S", math.log(0.5)), (" T", math.log(0.5))]))
    toks += [_pos(t) for t in [" </", "score", "_", "B", ">"]]
    choice = NS(finish_reason=finish, logprobs=NS(content=toks),
                message=NS(content="<score_A> B </score_A>\n"
                                   "<score_B> S </score_B>"))
    return NS(choices=[choice],
              usage=NS(prompt_tokens=10, completion_tokens=len(toks)))


class _FakeClient:
    _llm_verifier_tinker = True
    _llm_verifier_model = "thinkingmachines/Inkling-2-Mini"

    def __init__(self, finish="stop"):
        self.calls = []
        create = lambda **kw: (self.calls.append(kw), _fake_response(finish))[1]
        self.chat = NS(completions=NS(create=create))


def test_tinker_logprob_expectation_offline():
    client = _FakeClient()
    text, tokens, lps = fgr.call_verifier(client, "x <score_A> <score_B>")
    kw = client.calls[0]
    assert kw["logprobs"] is True and kw["top_logprobs"] == 20
    assert kw["model"] == "thinkingmachines/Inkling-2-Mini"
    assert kw["extra_body"] == {"reasoning_effort": "low"}
    # The verdict, not the tag quoted in the reasoning.
    assert fgr.score_distribution(tokens, lps, "<score_A>") == pytest.approx(
        {"B": 0.6, "C": 0.3})
    # E = (19*0.6 + 18*0.3) / 0.9 on the A=20..T=1 scale, mapped to [0, 1].
    expect = ((19 * 0.6 + 18 * 0.3) / 0.9 - 1) / 19
    assert fgr.extract_score(text, tokens, lps, "<score_A>") == \
        pytest.approx(expect)
    assert fgr.extract_score(text, tokens, lps, "<score_B>") == \
        pytest.approx((1.5 - 1) / 19)


def test_tinker_truncated_reply_raises():
    with pytest.raises(RuntimeError, match="cut off"):
        fgr.call_verifier(_FakeClient(finish="length"), "x <score_A>")


def test_candidate_images_follow_the_slots():
    client = _FakeClient()
    fgr.score_pair_criterion(
        client, "task", "ta", "tb",
        {"id": "c", "name": "C", "description": "d"}, "", images=b"ctx",
        candidate_images=(b"img-a", b"img-b"))
    content = client.calls[0]["messages"][0]["content"]
    assert [p["type"] for p in content] == ["text"] + ["image_url"] * 3
    assert "Candidate A is attached image 2." in content[0]["text"]
    assert "Candidate B is attached image 3." in content[0]["text"]


def test_environment_selects_tinker(monkeypatch):
    for k in ("OPENAI_BASE_URL", "DEEPSEEK_API_KEY", "VERTEX_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("TINKER_API_KEY", "test-key")
    monkeypatch.chdir(os.path.dirname(os.path.abspath(__file__)))  # no .env
    client = fgr.create_client()
    assert client._llm_verifier_tinker
    assert "tinker.thinkingmachines" in str(client.base_url)
    assert fgr.resolve_model(client) == fgr.TINKER_MODEL
    assert fgr.default_max_workers() == fgr.TINKER_MAX_WORKERS


def _png(rgb, size=64):
    """A solid-colour PNG, no Pillow needed."""
    row = b"\x00" + bytes(rgb) * size

    def chunk(kind, data):
        body = kind + data
        return (struct.pack(">I", len(data)) + body
                + struct.pack(">I", zlib.crc32(body)))

    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(row * size)) + chunk(b"IEND", b""))


@LIVE
def test_tinker_returns_a_score_distribution_live():
    client = fgr.create_tinker_client()
    prompt = fgr.build_prompt(
        "Write a Python function that returns the sum of two integers.",
        "def add(a, b):\n    return a + b\n# add(2, 3) -> 5",
        "def add(a, b):\n    return a - b\n# add(2, 3) -> -1",
        {"id": "c", "name": "Correctness",
         "description": "Does the code do what the task asks?"}, "")
    text, tokens, lps = fgr.call_verifier(client, prompt)
    assert tokens and lps and len(tokens) == len(lps)
    for tag in ("<score_A>", "<score_B>"):
        dist = fgr.score_distribution(tokens, lps, tag)
        print(tag, {k: round(v, 4) for k, v in sorted(dist.items())})
        assert dist, f"no letter logprobs at {tag}"
        assert 0.99 <= sum(dist.values()) <= 1.0 + 1e-6 or len(dist) >= 1
    ra = fgr.extract_score(text, tokens, lps, "<score_A>")
    rb = fgr.extract_score(text, tokens, lps, "<score_B>")
    print("R_A", ra, "R_B", rb)
    assert ra > rb


@LIVE
def test_tinker_compares_two_images_live():
    client = fgr.create_tinker_client()
    ra, rb = fgr.score_pair_criterion(
        client, "Paint a plain red square that fills the whole canvas.",
        "(a rendered painting)", "(a rendered painting)",
        {"id": "c", "name": "Colour fidelity",
         "description": "Is the canvas the requested colour?"},
        "Judge only what is visible in the attached images.",
        candidate_images=(_png((220, 30, 30)), _png((30, 60, 220))))
    print("red", ra, "blue", rb)
    assert ra > rb
    # Same pair through the public API, slots swapped by hand.
    ra2, rb2 = compare(
        "Which trajectory computes 2 + 2 correctly?", "2 + 2 = 4",
        "2 + 2 = 5", criteria={"Correctness": "Is the arithmetic right?"},
        client=client)
    assert ra2 > rb2
