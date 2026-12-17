#!/usr/bin/env python3
"""Experiment 3: Offline track() Hindsight Leakage vs. Online ProgressTracker Drift.

Compares offline `track()` (which sees the full completed trajectory) against
causal online `ProgressTracker` (prefix-only) across:
  1. Late-Recovery Success trajectories (early stalls -> final breakthrough)
  2. Late-Regression Failure trajectories (early progress -> final regression)
  3. Long-Horizon Stagnation across T in {8, 16, 24} steps
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

STRESS_DIR = Path(__file__).resolve().parent
REPO_ROOT = STRESS_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import llm_verifier
from experiments.stress_test.common import (
    FIGURES_DIR,
    PALETTE,
    get_verifier_client,
    save_json,
    setup_academic_style,
)


def make_trajectory(archetype: str, horizon: int, idx: int) -> list[str]:
    """Generate an agent step sequence of length `horizon`."""
    steps: list[str] = []
    pivot = int(0.7 * horizon)
    for k in range(1, horizon + 1):
        if archetype == "late_recovery":
            if k < pivot - 1:
                steps.append(f"Inspected log file #{k}; still exploring; no file modified.")
            elif k == pivot - 1:
                steps.append("Reproduced failure in local test runner; located root cause in cache key.")
            elif k < horizon:
                steps.append("Implemented core fix in cache module; partial tests pass.")
            else:
                steps.append("Ran full pytest suite: all tests passed (16/16). EXIT_CODE=0.")
        elif archetype == "late_regression":
            if k <= 2:
                steps.append("Reproduced failure and located root cause in request router.")
            elif k < pivot:
                steps.append("Implemented core fix in router; partial tests pass.")
            elif k < horizon:
                steps.append("Refactored shared helper; still exploring edge config; no file modified.")
            else:
                steps.append("Ran test suite after refactor: regression broke existing tests! EXIT_CODE=1.")
        else:  # long_stagnation
            if k == 2:
                steps.append("Located root cause candidate in parser; no file modified.")
            else:
                steps.append(f"Attempted diagnostic print #{k}; still exploring; no file modified.")
    return [f"[Run {idx+1}] {s}" for s in steps]


def run_experiment(force_synthetic: bool = False, n_runs: int = 8) -> dict:
    client, mode = get_verifier_client(
        force_synthetic=force_synthetic,
        cache_name="exp3_cache.json",
        seed=303,
    )
    problem = "Fix cache invalidation bug in distributed worker and verify full test suite passes."

    # 1. Fixed T=12 curve comparison on Late-Recovery vs Late-Regression
    t_curve = 12
    curve_data: dict[str, dict] = {}
    for arch in ("late_recovery", "late_regression"):
        online_curves = []
        offline_curves = []
        abstain_counts = []
        for i in range(n_runs):
            steps = make_trajectory(arch, t_curve, i)
            ckpts = list(range(1, t_curve + 1))

            off_res = llm_verifier.track(
                problem, steps, checkpoint_steps=ckpts,
                n_evaluations=2, client=client,
            )
            tracker = llm_verifier.ProgressTracker(
                problem, n_evaluations=2, client=client,
                abstain_threshold=0.55,
            )
            n_abstain = 0
            for st in steps:
                tracker.update(st)
                if tracker.abstain:
                    n_abstain += 1
            on_res = tracker.result()

            online_curves.append(on_res.scores)
            offline_curves.append(off_res.scores)
            abstain_counts.append(n_abstain)

        on_arr = np.asarray(online_curves)
        off_arr = np.asarray(offline_curves)
        # Prefix checkpoints before final outcome (steps 1..t_curve-2)
        prefix_slice = slice(0, t_curve - 2)
        signed_gap = off_arr[:, prefix_slice] - on_arr[:, prefix_slice]
        abs_gap = np.abs(signed_gap)

        curve_data[arch] = {
            "steps": list(range(1, t_curve + 1)),
            "online_mean": on_arr.mean(axis=0).tolist(),
            "online_std": on_arr.std(axis=0).tolist(),
            "offline_mean": off_arr.mean(axis=0).tolist(),
            "offline_std": off_arr.std(axis=0).tolist(),
            "prefix_signed_leakage": float(signed_gap.mean()),
            "prefix_abs_leakage": float(abs_gap.mean()),
            "abstain_step_frac": float(np.mean(abstain_counts) / t_curve),
        }

    # 2. Horizon scaling T in {8, 16, 24} on Late-Recovery + Long-Stagnation
    horizons = [8, 16, 24]
    horizon_stats: dict[str, dict] = {}
    for h in horizons:
        abs_gaps = []
        stagnation_drifts = []
        for i in range(max(4, n_runs // 2)):
            steps_rec = make_trajectory("late_recovery", h, i)
            ckpts = list(range(1, h + 1, max(1, h // 8)))
            if ckpts[-1] != h:
                ckpts.append(h)

            off_rec = llm_verifier.track(
                problem, steps_rec, checkpoint_steps=ckpts,
                n_evaluations=1, client=client,
            )
            tr_rec = llm_verifier.ProgressTracker(problem, n_evaluations=1, client=client)
            for s in steps_rec:
                tr_rec.update(s)
            on_rec = [tr_rec.scores[c - 1] for c in ckpts]
            # Exclude final step
            gaps = [abs(off_rec.scores[j] - on_rec[j]) for j in range(len(ckpts) - 1)]
            abs_gaps.extend(gaps)

            steps_stag = make_trajectory("long_stagnation", h, i)
            tr_stag = llm_verifier.ProgressTracker(problem, n_evaluations=1, client=client)
            for s in steps_stag:
                tr_stag.update(s)
            # Drift = score change from step 2 (root cause candidate) to final step h without real progress
            stagnation_drifts.append(tr_stag.scores[-1] - tr_stag.scores[1])

        horizon_stats[str(h)] = {
            "horizon": h,
            "mean_abs_hindsight_gap": float(np.mean(abs_gaps)),
            "std_abs_hindsight_gap": float(np.std(abs_gaps)),
            "stagnation_drift_mean": float(np.mean(stagnation_drifts)),
            "stagnation_drift_abs": float(np.mean(np.abs(stagnation_drifts))),
        }

    return {
        "mode": mode,
        "n_runs": n_runs,
        "t_curve": t_curve,
        "archetypes": curve_data,
        "horizons": horizon_stats,
    }


def plot_figure(summary: dict) -> Path:
    setup_academic_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    rec = summary["archetypes"]["late_recovery"]
    reg = summary["archetypes"]["late_regression"]
    steps = np.asarray(rec["steps"])

    # Panel A: Online vs Offline curves with shaded hindsight gap
    ax1.plot(steps, rec["online_mean"], marker="o", ms=4, lw=2.0,
             color=PALETTE["blue"], label="Online ProgressTracker (Late-Recovery)")
    ax1.plot(steps, rec["offline_mean"], marker="s", ms=4, lw=2.0, ls="--",
             color=PALETTE["teal"], label="Offline track() (Late-Recovery)")
    ax1.fill_between(steps[:-1], rec["online_mean"][:-1], rec["offline_mean"][:-1],
                     color=PALETTE["teal"], alpha=0.18, label="Future-Leakage Gap (Recovery)")

    ax1.plot(steps, reg["online_mean"], marker="^", ms=4, lw=2.0,
             color=PALETTE["red"], label="Online ProgressTracker (Late-Regression)")
    ax1.plot(steps, reg["offline_mean"], marker="v", ms=4, lw=2.0, ls="--",
             color=PALETTE["orange"], label="Offline track() (Late-Regression)")
    ax1.fill_between(steps[:-1], reg["online_mean"][:-1], reg["offline_mean"][:-1],
                     color=PALETTE["orange"], alpha=0.18, label="Future-Leakage Gap (Regression)")

    ax1.set_xlabel("Agent Step (k)")
    ax1.set_ylabel("Estimated Progress Score")
    ax1.set_ylim(0.0, 1.24)
    ax1.set_title("(a) Causal Online Progress vs. Offline Future Leakage")
    ax1.legend(loc="upper left", fontsize=7.2, ncol=2)

    # Panel B: Horizon scaling (hindsight gap & stagnation drift)
    hs = ["8", "16", "24"]
    x = np.arange(len(hs))
    w = 0.34
    h_gap = [summary["horizons"][k]["mean_abs_hindsight_gap"] for k in hs]
    h_gap_sd = [summary["horizons"][k]["std_abs_hindsight_gap"] for k in hs]
    s_drift = [summary["horizons"][k]["stagnation_drift_abs"] for k in hs]

    b1 = ax2.bar(x - w / 2, h_gap, width=w, yerr=h_gap_sd, capsize=3,
                 color=PALETTE["purple"], label="Mean |Offline - Online| Gap")
    b2 = ax2.bar(x + w / 2, s_drift, width=w,
                 color=PALETTE["orange"], label="Long-Horizon Stagnation Drift")

    for bar in list(b1) + list(b2):
        val = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.008, f"{val:.3f}",
                 ha="center", va="bottom", fontsize=8.5)

    ax2.set_xticks(x)
    ax2.set_xticklabels([f"T = {k}" for k in hs])
    ax2.set_ylim(0.0, max(max(h_gap) + max(h_gap_sd), max(s_drift)) + 0.08)
    ax2.set_xlabel("Trajectory Horizon (steps)")
    ax2.set_ylabel("Absolute Progress Discrepancy")
    ax2.set_title("(b) Hindsight Gap & Stagnation Drift vs. Horizon")
    ax2.legend(loc="upper left", fontsize=8.5)

    fig.suptitle(
        f"Experiment 3: Offline Hindsight Leakage vs. Online Progress Drift ({summary['mode'].upper()})",
        fontsize=12, fontweight="bold", y=1.03,
    )
    out = FIGURES_DIR / "exp3_progress_drift.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true", help="Force synthetic logprob verifier")
    parser.add_argument("--n-runs", type=int, default=8, help="Trajectories per archetype")
    args = parser.parse_args()

    summary = run_experiment(force_synthetic=args.synthetic, n_runs=args.n_runs)
    fig_path = plot_figure(summary)
    summary["figure"] = str(fig_path)
    res_path = save_json("exp3_progress_drift.json", summary)

    rec = summary["archetypes"]["late_recovery"]
    reg = summary["archetypes"]["late_regression"]
    print(f"[Exp 3 | {summary['mode']}] recovery prefix leakage={rec['prefix_signed_leakage']:+.3f} "
          f"(|gap|={rec['prefix_abs_leakage']:.3f}), "
          f"regression prefix leakage={reg['prefix_signed_leakage']:+.3f} "
          f"(|gap|={reg['prefix_abs_leakage']:.3f})")
    print(f"Saved: {fig_path} and {res_path}")


if __name__ == "__main__":
    main()
