# Pull Request: Calibration, Uncertainty Quantification, and Abstention Support

## Summary
Adds lightweight, dependency-minimal (NumPy/SciPy only) post-hoc probability calibration, calibration diagnostics, and uncertainty-aware abstention to `llm_verifier` with **100% backward compatibility** when optional parameters are unset.

Also includes a reproducible 4-part pitfall & stress-test suite (`experiments/stress_test/`) covering slot-order bias, verbosity inflation, offline hindsight leakage vs. online drift, and calibration + Risk-Coverage evaluation.

---

## Changes

### 1. Core Calibration & Uncertainty Module (`llm_verifier/calibration.py`)
- **`TemperatureScaler`**: Optimizes scalar $T > 0$ via bounded Brent search in log-space on 2D score-token logits `(N, G)` or 1D logits/probabilities using `"nll"` or `"brier"` loss, with 5-fold stratified CV (`fit_cv`).
- **`PlattCalibrator`**: Logistic Platt scaling (`nll` / `brier`, optional logit-space transform) with 5-fold CV (`fit_cv`).
- **`IsotonicCalibrator`**: Pure-NumPy Pool Adjacent Violators Algorithm (PAVA) with tie pooling, monotonic clamping, and 5-fold CV (`fit_cv`).
- **`compute_calibration_metrics`**: Computes uniform ECE, adaptive (equal-mass) ECE, MCE, Brier score, NLL, and per-bin reliability statistics.
- **`score_uncertainty`**: Computes normalized Shannon entropy over the 20-token score distribution, repeat standard deviation across `per_rep_scores`, and top-1 vs. top-2 pairwise margin (combined via noisy-OR into `uncertainty` $\in [0, 1]$).

### 2. Backward-Compatible Integration (`__init__.py`, `progress.py`, `fine_grained_reward.py`)
- **`VerifierResult` & `ProgressResult`**: Added optional fields `uncertainty: Optional[dict] = None`, `abstain: bool = False`, and `abstain_reason: Optional[str] = None`.
- **`select()`**, **`track()`**, and **`ProgressTracker`**: Added optional `calibrator=None` and `abstain_threshold=None` keyword arguments.
  - When `calibrator is None` and `abstain_threshold is None`, upstream scoring, cache format, and return values are preserved identically.
  - When `calibrator` is set, per-comparison / per-step rewards are calibrated before tournament / progress aggregation.
  - When `abstain_threshold` is exceeded by `uncertainty["uncertainty"]`, `abstain` is set to `True` with an explanatory `abstain_reason`.
- **`score_directed_pairs()`**: Added optional `metadata=None` parameter (default `None`, zero change to disk cache schema or existing callers) so `select()` can collect token-distribution entropies during uncached calls.

### 3. Tests & Stress-Test Study
- **`tests/test_calibration.py`**: 10 unit & mocked-client integration tests covering all calibrators, 5-fold CV, calibration metrics, entropy edge cases (degenerate, uniform, fused `>A` tokens, extreme negative logprobs), and mocked abstain triggers in `select()`, `track()`, and `ProgressTracker`.
- **`experiments/stress_test/`**: 4 self-contained scripts (`exp1_position_bias.py` – `exp4_calibration_abstain.py`) supporting both live API calls (via `.env` + SHA-256 disk cache) and `--synthetic` mode, plus `REPORT.md` and 4 white-background matplotlib figures in `experiments/stress_test/figures/`.

---

## Usage Example

```python
import llm_verifier
from llm_verifier.calibration import TemperatureScaler

scaler = TemperatureScaler(loss="nll").fit(val_logits, val_labels)

result = llm_verifier.select(
    problem=problem,
    candidates=candidates,
    criteria={"Correctness": "Does the solution pass all tests?"},
    calibrator=scaler,
    abstain_threshold=0.75,
)
if result.abstain:
    print("Abstained:", result.abstain_reason)
```

---

## Verification
- Ran `pytest -v` (`tests/test_calibration.py`): **10/10 passed** (covering `TemperatureScaler`, `PlattCalibrator`, pure-NumPy PAVA `IsotonicCalibrator`, 5-fold CV, calibration metrics, entropy edge cases, and mocked `select()` / `track()` / `ProgressTracker` abstain triggers).
- Ran all 4 stress-test scripts (`exp1`–`exp4`) in **`--synthetic` validation mode** (no live LLM API calls were executed; live execution via `DEEPSEEK_API_KEY`, `VERTEX_API_KEY`, or `OPENAI_BASE_URL` with SHA-256 disk caching is wired up and ready). Generated diagnostic figures are in `experiments/stress_test/figures/`.
