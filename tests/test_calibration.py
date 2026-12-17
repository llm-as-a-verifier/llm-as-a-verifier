"""Unit tests for calibration, uncertainty scoring, and abstain behavior."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

import llm_verifier
from llm_verifier.calibration import (
    IsotonicCalibrator,
    PlattCalibrator,
    TemperatureScaler,
    compute_calibration_metrics,
    normalized_shannon_entropy,
    score_uncertainty,
)


# ---------------------------------------------------------------------------
# Mock OpenAI-compatible client helpers
# ---------------------------------------------------------------------------

def _make_openai_response(text: str, token_logprobs: list[tuple[str, list[tuple[str, float]]]]):
    """Build a minimal OpenAI chat.completions response with logprobs."""
    content_lps = []
    for tok, alts in token_logprobs:
        top_alts = [SimpleNamespace(token=t, logprob=float(lp)) for t, lp in alts]
        content_lps.append(
            SimpleNamespace(
                token=tok,
                logprob=float(alts[0][1]) if alts else 0.0,
                top_logprobs=top_alts,
            )
        )
    choice = SimpleNamespace(
        message=SimpleNamespace(content=text),
        logprobs=SimpleNamespace(content=content_lps),
    )
    return SimpleNamespace(choices=[choice], usage=None)


class MockPairwiseClient:
    """Mock OpenAI-compatible client returning deterministic token logprobs
    for `<score_A>` / `<score_B>` prefill or full text."""

    def __init__(self, handler):
        self._handler = handler
        self._llm_verifier_model = "mock-verifier"
        self._llm_verifier_deepseek = True  # skip prefill round-trip
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create)
        )

    def _create(self, **kwargs):
        prompt = kwargs["messages"][0]["content"]
        return self._handler(prompt)


# ---------------------------------------------------------------------------
# TemperatureScaler tests
# ---------------------------------------------------------------------------

def test_temperature_scaler_2d_logits_cools_overconfident_nll_and_brier():
    rng = np.random.default_rng(42)
    n = 500
    phi = np.linspace(1.0, 0.0, 20)
    # Latent true probability, whereas raw verifier logits are overconfident
    # (peaked toward 0/1 extremes via amplified logit scale 3.0 * latent).
    latent = rng.normal(0.0, 1.2, size=n)
    true_p = 1.0 / (1.0 + np.exp(-latent))
    overconf_p = 1.0 / (1.0 + np.exp(-3.0 * latent))
    y = rng.binomial(1, true_p).astype(float)

    logits = -18.0 * (phi[None, :] - overconf_p[:, None]) ** 2

    raw_probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    raw_probs /= raw_probs.sum(axis=1, keepdims=True)
    raw_scores = raw_probs @ phi

    for loss in ("nll", "brier"):
        scaler = TemperatureScaler(loss=loss).fit(logits, y)
        assert scaler.is_fitted_
        assert scaler.temperature > 1.0
        cal_scores = scaler.calibrate(logits)
        assert cal_scores.shape == (n,)
        assert np.all((cal_scores >= 0.0) & (cal_scores <= 1.0))

        raw_m = compute_calibration_metrics(raw_scores, y)
        cal_m = compute_calibration_metrics(cal_scores, y)
        assert cal_m[loss] < raw_m[loss]
        assert cal_m["ece"] < raw_m["ece"]


def test_temperature_scaler_1d_and_fit_probs_and_cv():
    rng = np.random.default_rng(7)
    n = 1000
    z = rng.normal(0.0, 2.0, size=n)
    p_true = 1.0 / (1.0 + np.exp(-0.4 * z))
    y = rng.binomial(1, p_true).astype(float)

    # Raw probs from overconfident 1.0 * z
    raw_probs = 1.0 / (1.0 + np.exp(-z))
    scaler = TemperatureScaler(loss="nll").fit_probs(raw_probs, y)
    assert scaler.temperature == pytest.approx(2.5, rel=0.35)

    # Scalar & array calibrate
    s_val = scaler.calibrate(0.9)
    assert isinstance(s_val, float)
    assert 0.5 < s_val < 0.9

    arr_val = scaler.calibrate([0.1, 0.5, 0.9])
    assert isinstance(arr_val, np.ndarray)
    assert arr_val[1] == pytest.approx(0.5, abs=1e-6)

    # 5-fold CV
    cv_scaler = TemperatureScaler(loss="nll").fit_cv(raw_probs, y, n_folds=5, seed=0, is_probs=True)
    assert cv_scaler.oof_scores_ is not None
    assert cv_scaler.oof_scores_.shape == (n,)
    assert len(cv_scaler.fold_temperatures_) == 5
    assert cv_scaler.temperature > 1.0


def test_temperature_scaler_multiclass_and_errors():
    logits = np.array([[4.0, 1.0, 0.0], [0.0, 4.0, 1.0], [1.0, 0.0, 4.0]] * 20)
    y = np.array([0, 1, 2] * 20)
    scaler = TemperatureScaler(loss="nll").fit(logits, y, multiclass=True)
    assert scaler.temperature > 0.0

    with pytest.raises(ValueError):
        TemperatureScaler(loss="invalid")
    with pytest.raises(ValueError):
        TemperatureScaler(temperature=-1.0)
    with pytest.raises(ValueError):
        TemperatureScaler().fit([], [])


# ---------------------------------------------------------------------------
# PlattCalibrator & IsotonicCalibrator (pure NumPy PAVA) tests
# ---------------------------------------------------------------------------

def test_platt_calibrator_standard_logit_and_cv():
    rng = np.random.default_rng(11)
    n = 300
    s = rng.uniform(0.0, 1.0, size=n)
    # Mis-centered & compressed true relationship
    true_p = 1.0 / (1.0 + np.exp(-(5.0 * (s - 0.65))))
    y = rng.binomial(1, true_p).astype(float)

    for use_logit in (False, True):
        platt = PlattCalibrator(use_logit=use_logit).fit(s, y)
        cal = platt.calibrate(s)
        assert compute_calibration_metrics(cal, y)["ece"] < compute_calibration_metrics(s, y)["ece"]
        assert isinstance(platt.calibrate(0.7), float)

    platt_cv = PlattCalibrator().fit_cv(s, y, n_folds=5, seed=3)
    assert platt_cv.oof_scores_.shape == (n,)
    assert len(platt_cv.fold_calibrators_) == 5
    assert compute_calibration_metrics(platt_cv.oof_scores_, y)["brier"] < compute_calibration_metrics(s, y)["brier"]


def test_isotonic_calibrator_pava_monotonicity_ties_and_cv():
    # Explicit PAVA check with violations & ties
    x = np.array([0.1, 0.2, 0.2, 0.4, 0.5, 0.8])
    y = np.array([0.8, 0.2, 0.4, 0.1, 0.9, 0.7])
    iso = IsotonicCalibrator().fit(x, y)
    preds = iso.calibrate(x)
    # Must be non-decreasing
    assert np.all(np.diff(preds) >= -1e-12)
    # Ties at x=0.2 must get identical value
    assert preds[1] == pytest.approx(preds[2])
    # Out-of-range clamping
    assert iso.calibrate(-5.0) == pytest.approx(preds[0])
    assert iso.calibrate(5.0) == pytest.approx(preds[-1])

    # Decreasing mode
    iso_dec = IsotonicCalibrator(increasing=False).fit(x, y)
    preds_dec = iso_dec.calibrate(x)
    assert np.all(np.diff(preds_dec) <= 1e-12)

    # 5-fold CV on synthetic non-linear miscalibration
    rng = np.random.default_rng(19)
    n = 300
    scores = rng.uniform(0.0, 1.0, size=n)
    true_p = np.clip(scores ** 2, 0.05, 0.95)
    labels = rng.binomial(1, true_p).astype(float)

    iso_cv = IsotonicCalibrator().fit_cv(scores, labels, n_folds=5, seed=1)
    assert iso_cv.oof_scores_.shape == (n,)
    assert np.all((iso_cv.oof_scores_ >= 0.0) & (iso_cv.oof_scores_ <= 1.0))
    raw_m = compute_calibration_metrics(scores, labels)
    cal_m = compute_calibration_metrics(iso_cv.oof_scores_, labels)
    assert cal_m["brier"] < raw_m["brier"]
    assert cal_m["ece"] < raw_m["ece"]

    # Constant x edge case
    iso_const = IsotonicCalibrator().fit([0.5, 0.5, 0.5], [0.0, 1.0, 1.0])
    assert iso_const.calibrate(0.5) == pytest.approx(2.0 / 3.0)


# ---------------------------------------------------------------------------
# compute_calibration_metrics tests
# ---------------------------------------------------------------------------

def test_compute_calibration_metrics_exact_and_edge_cases():
    # Exact match in each bin -> ECE=0, MCE=0
    probs = np.array([0.05, 0.05, 0.95, 0.95])
    labels = np.array([0.05, 0.05, 0.95, 0.95])
    m = compute_calibration_metrics(probs, labels, n_bins=10)
    assert m["ece_uniform"] == pytest.approx(0.0, abs=1e-12)
    assert m["ece_adaptive"] == pytest.approx(0.0, abs=1e-12)
    assert m["mce"] == pytest.approx(0.0, abs=1e-12)
    assert m["brier"] == pytest.approx(0.0, abs=1e-12)

    # Skewed distribution where uniform vs adaptive differ
    p_skew = np.array([0.92, 0.94, 0.96, 0.98, 0.15])
    y_skew = np.array([0.0, 1.0, 1.0, 1.0, 0.0])
    m2 = compute_calibration_metrics(p_skew, y_skew, n_bins=5)
    assert m2["ece"] == pytest.approx(m2["ece_uniform"])
    assert 0.0 <= m2["ece_uniform"] <= m2["mce"] <= 1.0
    assert m2["ece_adaptive"] >= 0.0
    assert m2["nll"] > 0.0
    assert m2["n_samples"] == 5

    with pytest.raises(ValueError):
        compute_calibration_metrics([], [])
    with pytest.raises(ValueError):
        compute_calibration_metrics([0.5], [0.0, 1.0])


# ---------------------------------------------------------------------------
# score_uncertainty & entropy edge cases
# ---------------------------------------------------------------------------

def test_score_uncertainty_entropy_edge_cases():
    # Degenerate single token -> entropy 0.0 (no NaN)
    assert normalized_shannon_entropy([("A", 0.0)], granularity=20) == pytest.approx(0.0)
    # Zero probabilities in array -> 0.0
    p_deg = [1.0] + [0.0] * 19
    assert normalized_shannon_entropy(p_deg, granularity=20) == pytest.approx(0.0)

    # Uniform over 20 letters -> entropy 1.0
    uniform_alts = [(chr(65 + i), -math.log(20)) for i in range(20)]
    assert normalized_shannon_entropy(uniform_alts, granularity=20) == pytest.approx(1.0)

    # Fused '>' tokens and extreme negative logprobs (must not underflow to NaN)
    fused_alts = [(">A", -1000.0), (">B", -1000.0)]
    ent_fused = normalized_shannon_entropy(fused_alts, granularity=20)
    assert ent_fused == pytest.approx(math.log(2) / math.log(20))

    # Empty / non-grade tokens -> None
    assert normalized_shannon_entropy([], granularity=20) is None
    assert normalized_shannon_entropy([("<eos>", -0.1)], granularity=20) is None
    assert normalized_shannon_entropy(None, granularity=20) is None


def test_score_uncertainty_repeat_std_and_margin():
    u = score_uncertainty(
        token_logprobs=[(chr(65 + i), -math.log(20)) for i in range(20)],
        per_rep_scores=[0.0, 1.0, None],
        scores=[0.8, 0.6, 0.2],
    )
    assert u["entropy"] == pytest.approx(1.0)
    assert u["repeat_std"] == pytest.approx(0.5)
    assert u["margin"] == pytest.approx(0.2)
    assert u["uncertainty"] == pytest.approx(1.0)

    u_mid = score_uncertainty(
        token_logprobs=[(chr(65 + i), -math.log(5) if i < 5 else -50.0) for i in range(20)],
        per_rep_scores=[0.4, 0.6],
        scores=[0.8, 0.5],
    )
    expected_ent = math.log(5) / math.log(20)
    expected_rep = 2.0 * 0.1  # 2 * std([0.4, 0.6])
    expected_mar = 1.0 - 0.3
    expected_unc = 1.0 - (1.0 - expected_ent) * (1.0 - expected_rep) * (1.0 - expected_mar)
    assert u_mid["uncertainty"] == pytest.approx(expected_unc)

    # 2D ProgressResult.per_rep_scores (last step column = [0.2, 0.8])
    u2d = score_uncertainty(per_rep_scores=[[0.1, 0.2], [0.1, 0.8]])
    assert u2d["repeat_std"] == pytest.approx(0.3)
    assert u2d["margin"] is None

    # All-None repeats and single candidate
    u_empty = score_uncertainty(per_rep_scores=[None, None], scores=[0.9])
    assert u_empty["repeat_std"] is None
    assert u_empty["margin"] is None
    assert u_empty["uncertainty"] == 0.0


# ---------------------------------------------------------------------------
# Mocked select() & ProgressTracker / track() integration tests
# ---------------------------------------------------------------------------

def test_select_backward_compatible_and_calibrator_and_abstain():
    def clear_winner_handler(prompt: str):
        # Candidate 0 mentions "s[::-1]", others don't
        a_start = prompt.index("**Trajectory A:**")
        b_start = prompt.index("**Trajectory B:**")
        seg_a = prompt[a_start:b_start]
        seg_b = prompt[b_start:]
        a_good = "s[::-1]" in seg_a
        b_good = "s[::-1]" in seg_b
        tok_a = "A" if a_good else "T"
        tok_b = "A" if b_good else "T"
        text = f"Analysis.\n<score_A> {tok_a} </score_A>\n<score_B> {tok_b} </score_B>"
        tokens = [
            "Analysis.\n", "<score_A>", " ", tok_a, " </score_A>\n",
            "<score_B>", " ", tok_b, " </score_B>",
        ]
        lps = [
            [("Analysis.\n", 0.0)],
            [("<score_A>", 0.0)],
            [(" ", 0.0)],
            [(tok_a, 0.0)],
            [(" </score_A>\n", 0.0)],
            [("<score_B>", 0.0)],
            [(" ", 0.0)],
            [(tok_b, 0.0)],
            [(" </score_B>", 0.0)],
        ]
        return _make_openai_response(text, list(zip(tokens, [x for x in lps])))

    client = MockPairwiseClient(clear_winner_handler)
    candidates = ["return s[::-1]", "return s", "return ''"]
    crit = {"Correctness": "Reverses string?"}

    # 1. Exact upstream behavior when calibrator & abstain_threshold are unset
    res_raw = llm_verifier.select(
        "Reverse a string", candidates, criteria=crit,
        n_evaluations=2, pivots=2, client=client, progress=False,
    )
    assert res_raw.index == 0
    assert res_raw.abstain is False
    assert res_raw.abstain_reason is None
    assert res_raw.uncertainty["margin"] > 0.1

    # 2. With calibrator (cooling extreme probabilities toward 0.5)
    scaler = TemperatureScaler(temperature=3.0)
    res_cal = llm_verifier.select(
        "Reverse a string", candidates, criteria=crit,
        n_evaluations=2, pivots=2, client=client, progress=False,
        calibrator=scaler, abstain_threshold=0.95,
    )
    assert res_cal.index == 0
    assert res_cal.abstain is False
    # Cooled rewards narrow the tournament margin compared to raw sharp rewards
    assert res_cal.uncertainty["margin"] < res_raw.uncertainty["margin"]

    # 3. Mocked tie + high-entropy distribution triggers abstain
    def ambiguous_handler(prompt: str):
        uniform_20 = [(" " + chr(65 + i), -math.log(20)) for i in range(20)]
        text = "Unsure.\n<score_A> J </score_A>\n<score_B> J </score_B>"
        lps = [
            ("Unsure.\n", [("Unsure.\n", 0.0)]),
            ("<score_A>", [("<score_A>", 0.0)]),
            (" J", uniform_20),
            (" </score_A>\n", [(" </score_A>\n", 0.0)]),
            ("<score_B>", [("<score_B>", 0.0)]),
            (" J", uniform_20),
            (" </score_B>", [(" </score_B>", 0.0)]),
        ]
        return _make_openai_response(text, lps)

    ambig_client = MockPairwiseClient(ambiguous_handler)
    res_abstain = llm_verifier.select(
        "Reverse a string", candidates, criteria=crit,
        n_evaluations=2, pivots=2, client=ambig_client, progress=False,
        abstain_threshold=0.6,
    )
    assert res_abstain.abstain is True
    assert res_abstain.abstain_reason is not None
    assert "abstain_threshold" in res_abstain.abstain_reason
    assert res_abstain.uncertainty["entropy"] == pytest.approx(1.0)
    assert res_abstain.uncertainty["margin"] == pytest.approx(0.0)


def test_progress_tracker_and_track_calibration_and_abstain():
    call_idx = {"n": 0}

    def noisy_progress_handler(prompt: str):
        # Alternate between sharp A (0.0) and sharp T (1.0) across repeats -> repeat_std = 0.5
        call_idx["n"] += 1
        letter = "A" if call_idx["n"] % 2 == 1 else "T"
        if "Checkpoint 2" in prompt:
            text = f"<c1>{letter}</c1>\n<c2>{letter}</c2>"
            lps = [
                ("<c1>", [("<c1>", 0.0)]),
                (letter, [(letter, 0.0)]),
                ("</c1>\n", [("</c1>\n", 0.0)]),
                ("<c2>", [("<c2>", 0.0)]),
                (letter, [(letter, 0.0)]),
                ("</c2>", [("</c2>", 0.0)]),
            ]
        else:
            text = f"<c1>{letter}</c1>"
            lps = [
                ("<c1>", [("<c1>", 0.0)]),
                (letter, [(letter, 0.0)]),
                ("</c1>", [("</c1>", 0.0)]),
            ]
        return _make_openai_response(text, lps)

    client = MockPairwiseClient(noisy_progress_handler)

    # Default ProgressTracker: no abstain when threshold is None
    tracker_default = llm_verifier.ProgressTracker("Solve task", n_evaluations=2, client=client)
    s = tracker_default.update("step 1")
    assert isinstance(s, float)
    assert tracker_default.abstain is False
    assert tracker_default.abstain_reason is None

    # With abstain_threshold=0.5 and calibrator
    platt = PlattCalibrator()
    platt.coef_ = 2.0
    platt.intercept_ = -1.0
    platt.is_fitted_ = True

    tracker = llm_verifier.ProgressTracker(
        "Solve task", n_evaluations=2, client=client,
        calibrator=platt, abstain_threshold=0.5,
    )
    score = tracker.update("step 1")
    assert score == pytest.approx(0.5, abs=1e-6)  # sigmoid(2*0.5 - 1) = 0.5
    assert tracker.abstain is True
    assert tracker.abstain_reason is not None
    res = tracker.result()
    assert res.abstain is True
    assert res.uncertainty["entropy"] == pytest.approx(0.0)
    assert res.uncertainty["repeat_std"] == pytest.approx(0.5)

    # Offline track() also supports calibrator & abstain_threshold
    res_track = llm_verifier.track(
        "Solve task", ["step 1", "step 2"],
        checkpoint_steps=[1, 2], n_evaluations=2, client=client,
        calibrator=platt, abstain_threshold=0.5,
    )
    assert res_track.abstain is True
    assert res_track.abstain_reason is not None
    assert len(res_track.scores) == 2
