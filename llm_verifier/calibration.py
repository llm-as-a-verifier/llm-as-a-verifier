"""
Calibration and uncertainty quantification for LLM-as-a-Verifier.

Provides lightweight (NumPy/SciPy-only) post-hoc probability calibrators,
calibration diagnostics, and verifier uncertainty scoring:

- `TemperatureScaler`: optimizes T > 0 on score-token logits (or scalar logits)
  via NLL or Brier loss.
- `PlattCalibrator`: logistic Platt scaling with optional 5-fold CV.
- `IsotonicCalibrator`: pure-NumPy Pool Adjacent Violators Algorithm (PAVA)
  with optional 5-fold CV.
- `compute_calibration_metrics`: uniform ECE, adaptive (equal-mass) ECE, MCE,
  Brier score, and NLL.
- `score_uncertainty`: normalized Shannon entropy over the score-token
  distribution, repeat standard deviation across `per_rep_scores`, and
  top-1 vs. top-2 pairwise margin.
"""

from __future__ import annotations

import math
import string
from typing import Any, Callable, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import optimize

DEFAULT_GRANULARITY = 20


# ---------------------------------------------------------------------------
# Numerical helpers
# ---------------------------------------------------------------------------

def _softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)


def _sigmoid(x: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    arr = np.asarray(x, dtype=float)
    out = np.empty_like(arr, dtype=float)
    pos = arr >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-arr[pos]))
    exp_x = np.exp(arr[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    if np.ndim(x) == 0:
        return float(out)
    return out


def _logit(p: Union[float, np.ndarray], eps: float = 1e-7) -> Union[float, np.ndarray]:
    arr = np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)
    out = np.log(arr / (1.0 - arr))
    if np.ndim(p) == 0:
        return float(out)
    return out


def _binary_nll(probs: np.ndarray, y: np.ndarray,
                weights: Optional[np.ndarray] = None,
                eps: float = 1e-12) -> float:
    p = np.clip(probs, eps, 1.0 - eps)
    losses = -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
    if weights is not None:
        return float(np.average(losses, weights=weights))
    return float(np.mean(losses))


def _brier(probs: np.ndarray, y: np.ndarray,
           weights: Optional[np.ndarray] = None) -> float:
    sq = (probs - y) ** 2
    if weights is not None:
        return float(np.average(sq, weights=weights))
    return float(np.mean(sq))


def _stratified_kfold_indices(
    y: np.ndarray,
    n_folds: int = 5,
    seed: int = 0,
) -> list[Tuple[np.ndarray, np.ndarray]]:
    """Pure-NumPy stratified K-fold split (falls back to shuffled K-fold for
    continuous or rare-class targets)."""
    n = len(y)
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")
    if n < n_folds:
        raise ValueError(f"need at least {n_folds} samples for {n_folds}-fold CV, got {n}")

    rng = np.random.default_rng(seed)
    unique_vals, counts = np.unique(y, return_counts=True)
    is_discrete = len(unique_vals) <= max(10, n // 5) and np.all(counts >= n_folds)

    fold_bins: list[list[int]] = [[] for _ in range(n_folds)]
    if is_discrete:
        for val in unique_vals:
            idx = np.flatnonzero(y == val).copy()
            rng.shuffle(idx)
            for pos, item in enumerate(idx):
                fold_bins[pos % n_folds].append(int(item))
    else:
        idx = np.arange(n)
        rng.shuffle(idx)
        for pos, item in enumerate(idx):
            fold_bins[pos % n_folds].append(int(item))

    all_idx = np.arange(n)
    splits: list[Tuple[np.ndarray, np.ndarray]] = []
    for k in range(n_folds):
        val_idx = np.array(sorted(fold_bins[k]), dtype=int)
        mask = np.ones(n, dtype=bool)
        mask[val_idx] = False
        train_idx = all_idx[mask]
        splits.append((train_idx, val_idx))
    return splits


def _format_output(arr: np.ndarray, was_scalar: bool) -> Union[float, np.ndarray]:
    if was_scalar:
        return float(np.asarray(arr).item())
    return arr


def apply_calibrator(calibrator: Any, score: float) -> float:
    """Apply either a `.calibrate(...)` object or a plain callable to a scalar."""
    if calibrator is None:
        return float(score)
    if hasattr(calibrator, "calibrate"):
        return float(calibrator.calibrate(float(score)))
    return float(calibrator(float(score)))


# ---------------------------------------------------------------------------
# Calibrators
# ---------------------------------------------------------------------------

class TemperatureScaler:
    """Single-parameter temperature scaling (T > 0) for score-token logits or
    scalar logits/probabilities.

    When fitted on 2D score-token logits `(N, G)`, scales the logits by `1 / T`
    before taking the softmax expectation against `token_values` (defaulting
    to the descending A..T linear scale `1.0 -> 0.0` of length G).
    When fitted on 1D logits `(N,)` (or probabilities via `fit_probs`), scales
    `sigmoid(logits / T)`.
    """

    def __init__(
        self,
        loss: str = "nll",
        token_values: Optional[Sequence[float]] = None,
        temperature: float = 1.0,
    ) -> None:
        if loss not in ("nll", "brier"):
            raise ValueError(f"loss must be 'nll' or 'brier', got {loss!r}")
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        self.loss = loss
        self.token_values = (
            np.asarray(token_values, dtype=float)
            if token_values is not None else None
        )
        self.temperature = float(temperature)
        self.is_fitted_: bool = False
        self._fit_ndim: int = 1
        self._fitted_token_values: Optional[np.ndarray] = self.token_values
        self.oof_scores_: Optional[np.ndarray] = None
        self.fold_temperatures_: Optional[list[float]] = None

    def _resolve_token_values(
        self, n_tokens: int, token_values: Optional[Sequence[float]] = None
    ) -> np.ndarray:
        if token_values is not None:
            vals = np.asarray(token_values, dtype=float)
        elif self._fitted_token_values is not None:
            vals = self._fitted_token_values
        elif self.token_values is not None:
            vals = self.token_values
        else:
            vals = np.linspace(1.0, 0.0, n_tokens, dtype=float)
        if vals.shape != (n_tokens,):
            raise ValueError(
                f"token_values shape {vals.shape} does not match {n_tokens} score tokens"
            )
        return vals

    def fit(
        self,
        logits: Sequence[Any] | np.ndarray,
        y: Sequence[Any] | np.ndarray,
        *,
        token_values: Optional[Sequence[float]] = None,
        sample_weight: Optional[Sequence[float]] = None,
        multiclass: bool = False,
    ) -> "TemperatureScaler":
        """Optimize T > 0 on score-token logits `(N, G)` or 1D logits `(N,)`."""
        x = np.asarray(logits, dtype=float)
        target = np.asarray(y, dtype=float)
        weights = (
            np.asarray(sample_weight, dtype=float)
            if sample_weight is not None else None
        )
        if x.ndim not in (1, 2):
            raise ValueError(f"logits must be 1D or 2D, got shape {x.shape}")
        if len(x) != len(target):
            raise ValueError("logits and y must have the same length")
        if len(x) == 0:
            raise ValueError("cannot fit on empty data")

        self._fit_ndim = x.ndim
        phi: Optional[np.ndarray] = None
        if x.ndim == 2 and not (multiclass or target.ndim == 2):
            phi = self._resolve_token_values(x.shape[1], token_values)
            self._fitted_token_values = phi
        elif x.ndim == 2 and token_values is not None:
            self._fitted_token_values = self._resolve_token_values(x.shape[1], token_values)

        def objective(log_t: float) -> float:
            t = math.exp(log_t)
            if x.ndim == 1:
                probs = _sigmoid(x / t)
                return (
                    _binary_nll(probs, target, weights)
                    if self.loss == "nll"
                    else _brier(probs, target, weights)
                )
            probs_dist = _softmax(x / t, axis=-1)
            if target.ndim == 2:
                if self.loss == "nll":
                    lp = np.log(np.clip(probs_dist, 1e-12, 1.0))
                    losses = -np.sum(target * lp, axis=-1)
                else:
                    losses = np.sum((probs_dist - target) ** 2, axis=-1)
                return float(
                    np.average(losses, weights=weights)
                    if weights is not None else np.mean(losses)
                )
            if multiclass:
                idx = target.astype(int)
                row_idx = np.arange(len(x))
                if self.loss == "nll":
                    p_true = np.clip(probs_dist[row_idx, idx], 1e-12, 1.0)
                    losses = -np.log(p_true)
                else:
                    one_hot = np.zeros_like(probs_dist)
                    one_hot[row_idx, idx] = 1.0
                    losses = np.sum((probs_dist - one_hot) ** 2, axis=-1)
                return float(
                    np.average(losses, weights=weights)
                    if weights is not None else np.mean(losses)
                )
            expected = probs_dist @ phi
            return (
                _binary_nll(expected, target, weights)
                if self.loss == "nll"
                else _brier(expected, target, weights)
            )

        res = optimize.minimize_scalar(
            objective,
            bounds=(math.log(0.05), math.log(20.0)),
            method="bounded",
        )
        self.temperature = float(math.exp(res.x))
        self.is_fitted_ = True
        return self

    def fit_probs(
        self,
        probs: Sequence[float] | np.ndarray,
        y: Sequence[float] | np.ndarray,
        *,
        sample_weight: Optional[Sequence[float]] = None,
    ) -> "TemperatureScaler":
        """Fit T > 0 directly from scalar probabilities in [0, 1]."""
        logits = _logit(np.asarray(probs, dtype=float))
        return self.fit(logits, y, sample_weight=sample_weight)

    def fit_cv(
        self,
        logits_or_probs: Sequence[Any] | np.ndarray,
        y: Sequence[float] | np.ndarray,
        *,
        n_folds: int = 5,
        seed: int = 0,
        token_values: Optional[Sequence[float]] = None,
        is_probs: bool = False,
    ) -> "TemperatureScaler":
        """Run stratified K-fold CV to produce out-of-fold predictions and a
        final fitted temperature (mean over folds in log-space)."""
        arr = np.asarray(logits_or_probs, dtype=float)
        target = np.asarray(y, dtype=float)
        if is_probs:
            arr = _logit(arr)
        splits = _stratified_kfold_indices(target, n_folds=n_folds, seed=seed)
        oof = np.empty(len(target), dtype=float)
        temps: list[float] = []
        for train_idx, val_idx in splits:
            fold = TemperatureScaler(
                loss=self.loss,
                token_values=token_values if token_values is not None else self.token_values,
            )
            fold.fit(arr[train_idx], target[train_idx], token_values=token_values)
            temps.append(fold.temperature)
            oof[val_idx] = fold.calibrate_logits(arr[val_idx], token_values=token_values)

        self.oof_scores_ = oof
        self.fold_temperatures_ = temps
        self._fit_ndim = arr.ndim
        if arr.ndim == 2:
            self._fitted_token_values = self._resolve_token_values(arr.shape[1], token_values)
        self.temperature = float(math.exp(float(np.mean(np.log(temps)))))
        self.is_fitted_ = True
        return self

    def calibrate_logits(
        self,
        logits: Sequence[Any] | np.ndarray,
        *,
        token_values: Optional[Sequence[float]] = None,
    ) -> Union[float, np.ndarray]:
        """Convert logits (2D `(N, G)`, 1D `(G,)` token vector, or 1D `(N,)`
        scalar logits) into calibrated probabilities in [0, 1]."""
        arr = np.asarray(logits, dtype=float)
        if arr.ndim == 2:
            phi = self._resolve_token_values(arr.shape[1], token_values)
            probs_dist = _softmax(arr / self.temperature, axis=-1)
            return np.clip(probs_dist @ phi, 0.0, 1.0)
        if arr.ndim == 1 and (
            token_values is not None
            or (
                self._fit_ndim == 2
                and self._fitted_token_values is not None
                and len(arr) == len(self._fitted_token_values)
            )
        ):
            phi = self._resolve_token_values(len(arr), token_values)
            probs_dist = _softmax(arr / self.temperature, axis=-1)
            return float(np.clip(np.dot(probs_dist, phi), 0.0, 1.0))
        return np.clip(_sigmoid(arr / self.temperature), 0.0, 1.0)

    def calibrate(
        self, scores_or_logits: Union[float, Sequence[Any], np.ndarray]
    ) -> Union[float, np.ndarray]:
        """Calibrate scalar/1D probabilities in [0, 1] or 2D score-token logits."""
        was_scalar = np.ndim(scores_or_logits) == 0
        arr = np.asarray(scores_or_logits, dtype=float)
        if arr.ndim == 2:
            return self.calibrate_logits(arr)
        logits = _logit(arr)
        calibrated = np.clip(_sigmoid(logits / self.temperature), 0.0, 1.0)
        return _format_output(calibrated, was_scalar)

    def __call__(
        self, scores_or_logits: Union[float, Sequence[Any], np.ndarray]
    ) -> Union[float, np.ndarray]:
        return self.calibrate(scores_or_logits)


class PlattCalibrator:
    """Logistic Platt scaling: ``P(y=1 | s) = sigmoid(a * z(s) + b)`` with
    optional 5-fold CV support."""

    def __init__(
        self,
        loss: str = "nll",
        use_logit: bool = False,
        l2: float = 1e-4,
    ) -> None:
        if loss not in ("nll", "brier"):
            raise ValueError(f"loss must be 'nll' or 'brier', got {loss!r}")
        self.loss = loss
        self.use_logit = use_logit
        self.l2 = float(l2)
        self.coef_: float = 1.0
        self.intercept_: float = 0.0
        self.is_fitted_: bool = False
        self.oof_scores_: Optional[np.ndarray] = None
        self.fold_calibrators_: Optional[list["PlattCalibrator"]] = None

    def _transform_input(self, scores: np.ndarray) -> np.ndarray:
        return _logit(scores) if self.use_logit else scores

    def fit(
        self,
        scores: Sequence[float] | np.ndarray,
        y: Sequence[float] | np.ndarray,
        *,
        sample_weight: Optional[Sequence[float]] = None,
    ) -> "PlattCalibrator":
        x = np.asarray(scores, dtype=float)
        target = np.asarray(y, dtype=float)
        weights = (
            np.asarray(sample_weight, dtype=float)
            if sample_weight is not None else None
        )
        if x.ndim != 1 or len(x) != len(target):
            raise ValueError("scores and y must be 1D arrays of equal length")
        if len(x) == 0:
            raise ValueError("cannot fit on empty data")

        z = self._transform_input(x)

        def objective(params: np.ndarray) -> float:
            a, b = float(params[0]), float(params[1])
            probs = _sigmoid(a * z + b)
            reg = 0.5 * self.l2 * (a * a)
            base = (
                _binary_nll(probs, target, weights)
                if self.loss == "nll"
                else _brier(probs, target, weights)
            )
            return base + reg

        res = optimize.minimize(objective, x0=np.array([1.0, 0.0]), method="L-BFGS-B")
        self.coef_ = float(res.x[0])
        self.intercept_ = float(res.x[1])
        self.fold_calibrators_ = None
        self.is_fitted_ = True
        return self

    def fit_cv(
        self,
        scores: Sequence[float] | np.ndarray,
        y: Sequence[float] | np.ndarray,
        *,
        n_folds: int = 5,
        seed: int = 0,
    ) -> "PlattCalibrator":
        """Fit a 5-fold CV ensemble and store unbiased `oof_scores_`."""
        x = np.asarray(scores, dtype=float)
        target = np.asarray(y, dtype=float)
        splits = _stratified_kfold_indices(target, n_folds=n_folds, seed=seed)
        oof = np.empty(len(target), dtype=float)
        folds: list[PlattCalibrator] = []
        for train_idx, val_idx in splits:
            fold = PlattCalibrator(loss=self.loss, use_logit=self.use_logit, l2=self.l2)
            fold.fit(x[train_idx], target[train_idx])
            oof[val_idx] = fold.calibrate(x[val_idx])
            folds.append(fold)

        self.oof_scores_ = oof
        self.fold_calibrators_ = folds
        self.coef_ = float(np.mean([f.coef_ for f in folds]))
        self.intercept_ = float(np.mean([f.intercept_ for f in folds]))
        self.is_fitted_ = True
        return self

    def calibrate(
        self, scores: Union[float, Sequence[float], np.ndarray]
    ) -> Union[float, np.ndarray]:
        was_scalar = np.ndim(scores) == 0
        arr = np.atleast_1d(np.asarray(scores, dtype=float))
        if self.fold_calibrators_:
            preds = np.mean(
                [np.atleast_1d(f.calibrate(arr)) for f in self.fold_calibrators_],
                axis=0,
            )
        else:
            z = self._transform_input(arr)
            preds = np.clip(_sigmoid(self.coef_ * z + self.intercept_), 0.0, 1.0)
        return _format_output(preds, was_scalar)

    def __call__(
        self, scores: Union[float, Sequence[float], np.ndarray]
    ) -> Union[float, np.ndarray]:
        return self.calibrate(scores)


def _pava(
    x: np.ndarray,
    y: np.ndarray,
    w: Optional[np.ndarray] = None,
    increasing: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy Pool Adjacent Violators Algorithm (PAVA) with tie pooling."""
    order = np.argsort(x, kind="mergesort")
    x_sorted = x[order]
    y_sorted = y[order]
    w_sorted = np.ones_like(y_sorted) if w is None else w[order]

    # Pool exact ties in x before PAVA so duplicate scores get a single knot.
    ux: list[float] = []
    blocks: list[list[float]] = []  # [weighted_sum_y, total_weight]
    for xi, yi, wi in zip(x_sorted, y_sorted, w_sorted):
        if wi <= 0:
            continue
        if ux and xi == ux[-1]:
            blocks[-1][0] += float(wi * yi)
            blocks[-1][1] += float(wi)
        else:
            ux.append(float(xi))
            blocks.append([float(wi * yi), float(wi)])

    if not blocks:
        raise ValueError("all sample weights are non-positive")

    # Maintain merged blocks: [weighted_sum_y, total_weight, x_min, x_max]
    merged: list[list[float]] = []
    for xi, (wy, wt) in zip(ux, blocks):
        merged.append([wy, wt, xi, xi])
        while len(merged) >= 2:
            prev_mean = merged[-2][0] / merged[-2][1]
            curr_mean = merged[-1][0] / merged[-1][1]
            violates = (prev_mean > curr_mean) if increasing else (prev_mean < curr_mean)
            if not violates:
                break
            last = merged.pop()
            merged[-1][0] += last[0]
            merged[-1][1] += last[1]
            merged[-1][3] = last[3]

    # Expand each block's endpoints (x_min, x_max) with the constant block mean
    # so piecewise-linear interpolation reproduces the step thresholds cleanly.
    xs: list[float] = []
    ys: list[float] = []
    for wy, wt, x_min, x_max in merged:
        val = wy / wt
        xs.append(x_min)
        ys.append(val)
        if x_max > x_min:
            xs.append(x_max)
            ys.append(val)

    return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)


class IsotonicCalibrator:
    """Non-parametric isotonic regression calibrator implemented via pure-NumPy
    Pool Adjacent Violators Algorithm (PAVA), with 5-fold CV support."""

    def __init__(
        self,
        increasing: bool = True,
        out_min: float = 0.0,
        out_max: float = 1.0,
    ) -> None:
        self.increasing = increasing
        self.out_min = float(out_min)
        self.out_max = float(out_max)
        self.x_thresholds_: Optional[np.ndarray] = None
        self.y_values_: Optional[np.ndarray] = None
        self.is_fitted_: bool = False
        self.oof_scores_: Optional[np.ndarray] = None
        self.fold_calibrators_: Optional[list["IsotonicCalibrator"]] = None

    def fit(
        self,
        scores: Sequence[float] | np.ndarray,
        y: Sequence[float] | np.ndarray,
        *,
        sample_weight: Optional[Sequence[float]] = None,
    ) -> "IsotonicCalibrator":
        x = np.asarray(scores, dtype=float)
        target = np.asarray(y, dtype=float)
        weights = (
            np.asarray(sample_weight, dtype=float)
            if sample_weight is not None else None
        )
        if x.ndim != 1 or len(x) != len(target):
            raise ValueError("scores and y must be 1D arrays of equal length")
        if len(x) == 0:
            raise ValueError("cannot fit on empty data")

        xs, ys = _pava(x, target, w=weights, increasing=self.increasing)
        self.x_thresholds_ = xs
        self.y_values_ = np.clip(ys, self.out_min, self.out_max)
        self.fold_calibrators_ = None
        self.is_fitted_ = True
        return self

    def fit_cv(
        self,
        scores: Sequence[float] | np.ndarray,
        y: Sequence[float] | np.ndarray,
        *,
        n_folds: int = 5,
        seed: int = 0,
    ) -> "IsotonicCalibrator":
        """Fit a 5-fold CV ensemble of PAVA calibrators and store unbiased
        `oof_scores_`."""
        x = np.asarray(scores, dtype=float)
        target = np.asarray(y, dtype=float)
        splits = _stratified_kfold_indices(target, n_folds=n_folds, seed=seed)
        oof = np.empty(len(target), dtype=float)
        folds: list[IsotonicCalibrator] = []
        for train_idx, val_idx in splits:
            fold = IsotonicCalibrator(
                increasing=self.increasing,
                out_min=self.out_min,
                out_max=self.out_max,
            )
            fold.fit(x[train_idx], target[train_idx])
            oof[val_idx] = fold.calibrate(x[val_idx])
            folds.append(fold)

        self.oof_scores_ = oof
        self.fold_calibrators_ = folds
        xs, ys = _pava(x, target, increasing=self.increasing)
        self.x_thresholds_ = xs
        self.y_values_ = np.clip(ys, self.out_min, self.out_max)
        self.is_fitted_ = True
        return self

    def calibrate(
        self, scores: Union[float, Sequence[float], np.ndarray]
    ) -> Union[float, np.ndarray]:
        if not self.is_fitted_:
            raise RuntimeError("IsotonicCalibrator must be fitted before calling calibrate()")
        was_scalar = np.ndim(scores) == 0
        arr = np.atleast_1d(np.asarray(scores, dtype=float))
        if self.fold_calibrators_:
            preds = np.mean(
                [np.atleast_1d(f.calibrate(arr)) for f in self.fold_calibrators_],
                axis=0,
            )
        else:
            preds = np.interp(arr, self.x_thresholds_, self.y_values_)
        preds = np.clip(preds, self.out_min, self.out_max)
        return _format_output(preds, was_scalar)

    def __call__(
        self, scores: Union[float, Sequence[float], np.ndarray]
    ) -> Union[float, np.ndarray]:
        return self.calibrate(scores)


# ---------------------------------------------------------------------------
# Calibration Metrics
# ---------------------------------------------------------------------------

def compute_calibration_metrics(
    probs: Sequence[float] | np.ndarray,
    labels: Sequence[float] | np.ndarray,
    *,
    n_bins: int = 10,
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Compute uniform ECE, adaptive (equal-mass) ECE, MCE, Brier, and NLL.

    Args:
        probs: predicted probabilities / verifier scores in [0, 1].
        labels: ground-truth binary outcomes in {0, 1} (or soft labels in [0, 1]).
        n_bins: number of bins for uniform and adaptive ECE/MCE.
        eps: clipping epsilon for NLL stability.

    Returns:
        Dict with keys ``ece``, ``ece_uniform``, ``ece_adaptive``, ``mce``,
        ``brier``, ``nll``, ``n_samples``, and ``bins``.
    """
    p = np.asarray(probs, dtype=float)
    y = np.asarray(labels, dtype=float)
    if p.ndim != 1 or y.ndim != 1 or len(p) != len(y):
        raise ValueError("probs and labels must be 1D arrays of equal length")
    if len(p) == 0:
        raise ValueError("cannot compute calibration metrics on empty arrays")
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")

    p = np.clip(p, 0.0, 1.0)
    n = len(p)

    # Uniform-width binning on [0, 1]
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece_uniform = 0.0
    mce = 0.0
    bins_info: list[dict[str, float | int]] = []
    for b in range(n_bins):
        lo, hi = float(edges[b]), float(edges[b + 1])
        if b == 0:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p > lo) & (p <= hi)
        count = int(np.sum(mask))
        if count > 0:
            conf = float(np.mean(p[mask]))
            acc = float(np.mean(y[mask]))
            gap = abs(acc - conf)
            ece_uniform += (count / n) * gap
            if gap > mce:
                mce = gap
        else:
            conf = 0.5 * (lo + hi)
            acc = float("nan")
            gap = 0.0
        bins_info.append({
            "bin_lower": lo,
            "bin_upper": hi,
            "count": count,
            "confidence": conf,
            "accuracy": acc,
            "gap": gap,
        })

    # Adaptive (equal-mass quantile) ECE
    order = np.argsort(p, kind="mergesort")
    k_bins = min(n_bins, n)
    ece_adaptive = 0.0
    for chunk in np.array_split(order, k_bins):
        if len(chunk) == 0:
            continue
        conf = float(np.mean(p[chunk]))
        acc = float(np.mean(y[chunk]))
        ece_adaptive += (len(chunk) / n) * abs(acc - conf)

    return {
        "ece": float(ece_uniform),
        "ece_uniform": float(ece_uniform),
        "ece_adaptive": float(ece_adaptive),
        "mce": float(mce),
        "brier": _brier(p, y),
        "nll": _binary_nll(p, y, eps=eps),
        "n_samples": n,
        "bins": bins_info,
    }


# ---------------------------------------------------------------------------
# Uncertainty Quantification & Token-Distribution Extraction
# ---------------------------------------------------------------------------

def _default_grade_letters(granularity: int = DEFAULT_GRANULARITY) -> set[str]:
    letters = list(string.ascii_uppercase[:granularity])
    return set(letters) | {c.lower() for c in letters}


def _extract_probs_from_token_logprobs(
    token_logprobs: Any,
    granularity: int = DEFAULT_GRANULARITY,
) -> Optional[np.ndarray]:
    """Normalize any supported `token_logprobs` form into a probability vector."""
    if token_logprobs is None:
        return None

    # Form 1: mapping {token: prob_or_logprob}
    if isinstance(token_logprobs, Mapping):
        if not token_logprobs:
            return None
        vals = np.asarray(list(token_logprobs.values()), dtype=float)
        if np.all(vals >= 0.0) and abs(float(np.sum(vals)) - 1.0) <= 1e-3:
            probs = vals
        else:
            probs = _softmax(vals)
        total = float(np.sum(probs))
        return probs / total if total > 0 else None

    seq = list(token_logprobs)
    if not seq:
        return None

    # Form 2: sequence of (tok_str, logprob) pairs from `call_verifier`
    first = seq[0]
    if isinstance(first, (tuple, list)) and len(first) >= 2 and isinstance(first[0], str):
        valid_letters = _default_grade_letters(granularity)
        grade_lps: dict[str, float] = {}
        for tok_str, lp in seq:
            t = (tok_str or "").lstrip().lstrip(">").lstrip()
            if not t:
                continue
            ch = t[0].upper()
            if ch in valid_letters:
                lp_f = float(lp)
                # Sum probabilities across surface variants (e.g. 'A' and ' A')
                # via log-sum-exp if the same grade appears multiple times.
                if ch in grade_lps:
                    m = max(grade_lps[ch], lp_f)
                    grade_lps[ch] = m + math.log(math.exp(grade_lps[ch] - m) + math.exp(lp_f - m))
                else:
                    grade_lps[ch] = lp_f
        if not grade_lps:
            return None
        lps = np.asarray(list(grade_lps.values()), dtype=float)
        return _softmax(lps)

    # Form 3: 1D numeric sequence (probabilities or logprobs/logits)
    arr = np.asarray(seq, dtype=float)
    if arr.ndim != 1 or len(arr) == 0:
        return None
    if np.all(arr >= 0.0) and np.sum(arr) > 0.0 and abs(float(np.sum(arr)) - 1.0) <= 1e-3:
        return arr / float(np.sum(arr))
    return _softmax(arr)


def normalized_shannon_entropy(
    token_logprobs: Any,
    granularity: int = DEFAULT_GRANULARITY,
) -> Optional[float]:
    """Normalized Shannon entropy H(p) / log(G) in [0, 1] over score tokens."""
    probs = _extract_probs_from_token_logprobs(token_logprobs, granularity=granularity)
    if probs is None or len(probs) == 0:
        return None
    denom_g = max(granularity, len(probs))
    if denom_g <= 1:
        return 0.0
    pos = probs > 0.0
    entropy = float(-np.sum(probs[pos] * np.log(probs[pos])))
    norm = entropy / math.log(denom_g)
    return float(min(1.0, max(0.0, norm)))


def _noisy_or(components: Sequence[float]) -> float:
    """Combine normalized uncertainty terms in [0, 1] via 1 - prod(1 - u_i)."""
    survival = 1.0
    for u in components:
        survival *= 1.0 - min(1.0, max(0.0, float(u)))
    return float(min(1.0, max(0.0, 1.0 - survival)))


def score_uncertainty(
    *,
    token_logprobs: Any = None,
    per_rep_scores: Optional[Sequence[Any]] = None,
    scores: Optional[Sequence[float]] = None,
    granularity: int = DEFAULT_GRANULARITY,
    margin_scale: float = 1.0,
    fallback_score: Optional[float] = None,
) -> dict[str, Any]:
    """Quantify verifier uncertainty from token entropy, repeat variance, and
    pairwise tournament margin.

    Args:
        token_logprobs: score-token distribution as ``[(tok, logprob), ...]``,
            a 1D array of logprobs/probabilities, or a token->logprob dict.
        per_rep_scores: scores across repeated evaluations (1D list, or 2D
            ``ProgressResult.per_rep_scores`` where the final column is used).
            ``None`` entries are ignored.
        scores: per-candidate scores (e.g. from ``VerifierResult.scores``) used
            to compute top-1 vs. top-2 margin.
        granularity: number of score tokens G for entropy normalization (20).
        margin_scale: reference margin corresponding to zero margin-uncertainty
            (1.0 for general [0, 1] scores; 0.25 for Bradley-Terry PPT
            mean_pref scores bounded in [sigmoid(-1), sigmoid(1)]).
        fallback_score: optional scalar score in [0, 1] used for boundary
            proximity uncertainty ``1 - 2*|s - 0.5|`` only when no other
            active uncertainty signal is available.

    Returns:
        Dict containing ``uncertainty`` (composite score in [0, 1]),
        ``entropy`` (Optional[float]), ``repeat_std`` (Optional[float]), and
        ``margin`` (Optional[float]).
    """
    entropy = normalized_shannon_entropy(token_logprobs, granularity=granularity)

    repeat_std: Optional[float] = None
    n_valid_reps = 0
    if per_rep_scores is not None:
        rep_list = list(per_rep_scores)
        if rep_list and isinstance(rep_list[0], (list, tuple)):
            # 2D ProgressResult.per_rep_scores: take the final checkpoint column
            col = [row[-1] for row in rep_list if row]
            valid = [float(v) for v in col if v is not None]
        else:
            valid = [float(v) for v in rep_list if v is not None]
        n_valid_reps = len(valid)
        if n_valid_reps > 0:
            repeat_std = float(np.std(valid, ddof=0))

    margin: Optional[float] = None
    if scores is not None and len(scores) >= 2:
        sorted_scores = sorted((float(s) for s in scores), reverse=True)
        margin = float(sorted_scores[0] - sorted_scores[1])

    active: list[float] = []
    if entropy is not None:
        active.append(entropy)
    if repeat_std is not None and n_valid_reps >= 2:
        active.append(min(1.0, 2.0 * repeat_std))
    if margin is not None:
        scale = max(1e-6, float(margin_scale))
        active.append(1.0 - min(1.0, max(0.0, margin / scale)))

    if active:
        composite = _noisy_or(active)
    elif fallback_score is not None:
        composite = float(min(1.0, max(0.0, 1.0 - 2.0 * abs(float(fallback_score) - 0.5))))
    else:
        composite = 0.0

    return {
        "uncertainty": float(min(1.0, max(0.0, composite))),
        "entropy": entropy,
        "repeat_std": repeat_std,
        "margin": margin,
    }


def extract_tag_logprobs(
    tokens: Optional[Sequence[str]],
    position_logprobs: Optional[Sequence[Sequence[Tuple[str, float]]]],
    tag: str,
) -> Optional[Sequence[Tuple[str, float]]]:
    """Locate the top-K logprob alternatives immediately after the last `tag`
    occurrence (mirroring `fine_grained_reward._find_tag_logprobs`)."""
    if not tokens or not position_logprobs:
        return None
    for suffix in (tag, tag[:-1]):
        found = None
        text_so_far = ""
        for i, tok in enumerate(tokens):
            text_so_far += tok
            if not tok.strip():
                continue
            if text_so_far.rstrip().endswith(suffix):
                if i + 1 < len(position_logprobs):
                    found = position_logprobs[i + 1]
        if found is not None:
            return found
    return None


def extract_progress_tag_logprobs(
    tokens: Optional[Sequence[str]],
    position_logprobs: Optional[Sequence[Sequence[Tuple[str, float]]]],
    checkpoint_idx: int,
) -> Optional[Sequence[Tuple[str, float]]]:
    """Locate the top-K logprob alternatives for `<c{checkpoint_idx}>`."""
    if not tokens or not position_logprobs:
        return None
    tag = f"<c{checkpoint_idx}>"
    joined = ""
    positions_after = []
    for j, tok in enumerate(tokens):
        joined += tok
        positions_after.append((len(joined), j + 1))
    idx = joined.find(tag)
    if idx < 0:
        return None
    target_char = idx + len(tag)
    for end_char, next_pos in positions_after:
        if end_char > target_char:
            answer_pos = next_pos - 1
            if 0 <= answer_pos < len(position_logprobs):
                return position_logprobs[answer_pos]
            break
    return None
