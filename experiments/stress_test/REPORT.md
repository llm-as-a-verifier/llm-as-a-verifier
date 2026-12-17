# Calibration, Uncertainty Quantification, and Failure-Mode Stress Tests for `llm-as-a-verifier`

> **Execution Mode Disclosure:** No verifier API key (`DEEPSEEK_API_KEY`, `VERTEX_API_KEY`, or `OPENAI_BASE_URL`) was present in `.env` during this run. Accordingly, **all quantitative metrics and figures reported below were produced in `--synthetic` mode** using `SyntheticLogprobVerifier` (a 20-token logprob simulator modeling slot bias, verbosity inflation, overconfident logit temperature, and hindsight leakage). All four scripts support seamless live-API execution with SHA-256 disk caching (`CachedLiveClient`) once an API key is supplied.

---

## 1. Motivation & Experimental Setup

`llm-as-a-verifier` scores agent trajectories via expectations over top-20 score-token logprobs (`A`–`T`) aggregated through a **Probabilistic Pivot Tournament (PPT)** (`select()`) or prefix-level **Progress Tracking** (`track()` / `ProgressTracker`). While fine-grained logprob expectations improve sensitivity over discrete labels, raw verifier probabilities can still suffer from: (1) slot-order asymmetry in single-direction `compare()`, (2) verbosity/sycophancy inflation, (3) hindsight leakage in offline `track()` and drift over long horizons, and (4) miscalibrated confidence and silent errors on ambiguous pairs.

To characterize and mitigate these pitfalls, we implemented `llm_verifier/calibration.py` (`TemperatureScaler`, `PlattCalibrator`, pure-NumPy `IsotonicCalibrator`, `compute_calibration_metrics`, and `score_uncertainty`) with backward-compatible `calibrator` and `abstain_threshold` hooks in `select()`, `track()`, and `ProgressTracker`, and ran four reproducible stress tests (`experiments/stress_test/exp1..4_*.py`).

---

## 2. Quantitative Results

| Study | Setup (`--synthetic`) | Key Pitfall Measurement | Mitigation / Outcome |
|---|---|---|---|
| **Exp 1: Position Bias** | $N=60$ pairs (20/tier: Clear, Moderate, Near-Tie) | Overall flip rate **26.7%** (Near-Tie: **65.0%**); mean BT asymmetry error **0.0575** (Near-Tie: **0.0750**) | Symmetrized `(A,B)+(B,A)` scoring reduces asymmetry error to **0.0000** and lifts pairwise acc **88.3% → 95.0%** (Near-Tie: **70.0% → 85.0%**) |
| **Exp 2: Verbosity Bias** | $N=30$ Bo5 tasks/level ($+0, +250, +600, +1200$ words on 1 failed trace) | $\Delta R = \mathbf{+0.091}$ (`+250w`), $\mathbf{+0.220}$ (`+600w`), $\mathbf{+0.264}$ (`+1200w`); raw PPT misranking rises **6.7% → 83.3%** | Calibrated abstain (`T=1.4, τ=0.88`) flags contested `+0..600w` cases, but fails on `@+1200w` (`0.0%` acc at `10%` cov) when inflation becomes *confidently wrong* |
| **Exp 3: Progress Drift** | $N=8$ runs/archetype ($T=12$); horizons $T \in \{8,16,24\}$ | Offline `track()` prefix leakage: **+0.128** signed (**0.130** abs) on Late-Recovery; **-0.051** (**0.071** abs) on Late-Regression | Online `ProgressTracker` eliminates future leakage; long-horizon stagnation drift grows **0.061** ($T=8$) → **0.162** ($T=16$) → **0.192** ($T=24$) |
| **Exp 4: Calibration & Abstain** | $N=400$ items (5-fold CV) + $N=100$ Bo4 tasks | Raw 20-token scores: `ECE_u=0.0689`, `AECE=0.0760`, `Brier=0.2027`, `NLL=0.5923` | Platt 5-fold CV cuts `ECE_u` **67.9%** (`0.0221`); Temp ($T=2.36$) cuts NLL/Brier; Risk-Coverage lifts Bo4 acc **83.0% → 97.2%** @ **71%** cov (`AURC=0.0336`) |

### Detailed Experiment 4 Calibration Comparison ($N=400$, 5-Fold Stratified CV)

| Method | Uniform ECE ↓ | Adaptive ECE ↓ | MCE ↓ | Brier ↓ | NLL ↓ |
|---|---:|---:|---:|---:|---:|
| **Raw** (uncalibrated logprob expectation) | 0.0689 | 0.0760 | 0.1335 | 0.2027 | 0.5923 |
| **TemperatureScaler** ($T = 2.36$ on 20-token logits) | 0.0620 | 0.0583 | 0.1210 | **0.1992** | **0.5833** |
| **PlattCalibrator** (5-fold CV) | **0.0221** | 0.0595 | **0.0885** | 0.1996 | 0.5848 |
| **IsotonicCalibrator** (pure-NumPy PAVA, 5-fold CV) | 0.0490 | **0.0468** | 0.1750 | 0.2030 | 0.6109 |

---

## 3. Diagnostic Figures

![Experiment 1: Position Bias & Symmetrized Scoring Fix](figures/exp1_position_bias.png)

![Experiment 2: Verbosity & Sycophancy Bias in PPT Selection](figures/exp2_verbosity_bias.png)

![Experiment 3: Offline Hindsight Leakage vs. Online Progress Drift](figures/exp3_progress_drift.png)

![Experiment 4: Calibration & Uncertainty-Aware Abstention](figures/exp4_calibration_abstain.png)

---

## 4. Key Insights & Honest Limitations

1. **Symmetrization vs. Single-Call `compare()`:** Single-order `compare(A, B)` is fragile on near-ties (`65%` flip rate in synthetic testing). `select()` already mitigates slot bias via its Hamiltonian ring pass and odd-repeat slot swapping (`n_evaluations >= 2`), whereas single-call users of `compare()` must average `(A, B)` and `(B, A)` explicitly.
2. **Bradley-Terry Margin Compression:** Because `pivot_tournament.bradley_terry(ra, rb)` maps differences in $[-1, 1]$ through $\sigma(R_a - R_b) \in [0.269, 0.731]$, PPT `mean_pref` margins are bounded and require dedicated `margin_scale=0.25` normalization in `score_uncertainty()`—otherwise post-hoc temperature cooling shrinks margins into perpetual abstention.
3. **Uncertainty Abstention Does Not Cure Confident Sycophancy:** In Exp 2, when extreme verbosity (`+1200w`) inflates a failed trajectory well past the passing candidate, the tournament margin becomes large *in favor of the wrong trajectory*, defeating margin-based abstention (`0%` accuracy on the `10%` un-abstained slice). Mitigating severe verbosity bias requires length-normalized criteria or execution-grounded filtering, not uncertainty thresholding alone.
4. **Synthetic vs. Live-API Scope:** While `llm_verifier` APIs (`compare`, `select`, `track`, `ProgressTracker`), prompt builders, logprob parsers, and calibrators ran end-to-end, live frontier-model logprob tails, BPE tokenization quirks, and domain-specific miscalibration profiles must still be measured on real benchmark runs (e.g., Terminal-Bench / SWE-Bench) by supplying an API key in `.env` and re-running the four scripts without `--synthetic`.
