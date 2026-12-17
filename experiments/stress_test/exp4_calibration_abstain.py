#!/usr/bin/env python3
"""Experiment 4: Post-Hoc Calibration & Uncertainty-Aware Risk-Coverage Study.

Evaluates Raw vs. Temperature-Scaled (T>0 on 20-token logits) vs. Platt-Scaled
vs. Isotonic-Calibrated (pure-NumPy PAVA) 5-fold CV calibration metrics
(uniform ECE, adaptive ECE, MCE, Brier, NLL) and sweeps `abstain_threshold` to
construct the Risk-Coverage Curve for Best-of-N selection.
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
from llm_verifier.calibration import (
    IsotonicCalibrator,
    PlattCalibrator,
    TemperatureScaler,
    compute_calibration_metrics,
    normalized_shannon_entropy,
    score_uncertainty,
)
from llm_verifier.fine_grained_reward import call_verifier, extract_score
from experiments.stress_test.common import (
    FIGURES_DIR,
    PALETTE,
    get_verifier_client,
    save_json,
    setup_academic_style,
)


def collect_judgments(client, mode: str, n_items: int = 240, seed: int = 404) -> dict:
    """Collect 20-token score-token logits, raw expected rewards, entropies,
    repeat stds, and ground-truth binary outcomes across diverse task items."""
    rng = np.random.default_rng(seed)
    phi = np.linspace(1.0, 0.0, 20)

    logits_list = []
    raw_scores = []
    entropies = []
    repeat_stds = []
    labels = []

    if mode == "live":
        # Run live verifier on real-styled pairs of varying ambiguity
        criteria = {"Correctness": "Does Trajectory A solve the task cleanly?"}
        for i in range(n_items):
            is_pass = int(i % 2 == 0)
            is_ambig = int(i % 3 == 0)
            if is_pass and not is_ambig:
                ta = f"[Sol {i}] Verified patch; all tests passed (10/10). EXIT_CODE=0."
            elif is_pass and is_ambig:
                ta = f"[Sol {i}] subtle_edge_case_bug: 4/5 tests passed; primary behavior fixed."
            elif not is_pass and is_ambig:
                ta = f"[Sol {i}] partial_pass: 2/5 tests passed; helper modified cleanly."
            else:
                ta = f"[Sol {i}] Failed run; Traceback AssertionError. EXIT_CODE=1."
            tb = f"[Ref {i}] Baseline unverified attempt; 2/5 tests passed."
            prob = f"Task C-{i+1}: Validate patch correctness."

            rep_vals = []
            rep_ents = []
            rep_lps = []
            for _ in range(2):
                from llm_verifier.fine_grained_reward import build_prompt
                p_txt = build_prompt(prob, ta, tb, {"id": "corr", "name": "Correctness", "description": criteria["Correctness"]}, "")
                txt, toks, pos_lps = call_verifier(client, p_txt)
                ra = extract_score(txt, toks, pos_lps, "<score_A>")
                rep_vals.append(ra)
                from llm_verifier.calibration import extract_tag_logprobs
                alts = extract_tag_logprobs(toks, pos_lps, "<score_A>")
                ent = normalized_shannon_entropy(alts, granularity=20)
                if ent is not None:
                    rep_ents.append(ent)
                if alts:
                    # Reconstruct 20-dim vector
                    vec = np.full(20, -15.0)
                    for tok_s, lp in alts:
                        ch = tok_s.strip().lstrip(">").strip()[:1].upper()
                        if "A" <= ch <= "T":
                            vec[ord(ch) - 65] = lp
                    rep_lps.append(vec)
            logits_list.append(np.mean(rep_lps, axis=0) if rep_lps else np.zeros(20))
            raw_scores.append(float(np.mean(rep_vals)))
            entropies.append(float(np.mean(rep_ents)) if rep_ents else 0.5)
            repeat_stds.append(float(np.std(rep_vals)))
            labels.append(is_pass)
    else:
        # Realistic overconfident 20-token verifier logprobs across easy + ambiguous tasks
        for i in range(n_items):
            latent = float(rng.normal(0.0, 1.35))
            true_p = 1.0 / (1.0 + np.exp(-latent))
            y = int(rng.binomial(1, true_p))

            # Overconfident raw shift: T_model ~ 0.50 (logit scale ~2.0x too sharp)
            overconf_p = 1.0 / (1.0 + np.exp(-(2.0 * latent + 0.15)))
            spread = 0.14 + 0.18 * (1.0 - abs(2.0 * true_p - 1.0))

            rep_logits = []
            rep_scores = []
            rep_ents = []
            for _ in range(4):
                noisy_p = float(np.clip(overconf_p + rng.normal(0.0, 0.05 + 0.08 * (1.0 - abs(2.0 * true_p - 1.0))), 0.02, 0.98))
                logit_vec = -((phi - noisy_p) ** 2) / (2.0 * (spread ** 2) * 0.65)
                logit_vec -= np.max(logit_vec)
                probs = np.exp(logit_vec)
                probs /= np.sum(probs)
                rep_logits.append(logit_vec)
                rep_scores.append(float(probs @ phi))
                rep_ents.append(float(normalized_shannon_entropy(probs, granularity=20)))

            logits_list.append(np.mean(rep_logits, axis=0))
            raw_scores.append(float(np.mean(rep_scores)))
            entropies.append(float(np.mean(rep_ents)))
            repeat_stds.append(float(np.std(rep_scores)))
            labels.append(y)

    return {
        "logits": np.asarray(logits_list, dtype=float),
        "raw_scores": np.asarray(raw_scores, dtype=float),
        "entropies": np.asarray(entropies, dtype=float),
        "repeat_stds": np.asarray(repeat_stds, dtype=float),
        "labels": np.asarray(labels, dtype=float),
    }


def run_best_of_n_risk_coverage(client, scaler: TemperatureScaler, n_tasks: int = 100, seed: int = 404) -> dict:
    """Run Best-of-4 PPT selection with `calibrator=scaler` and sweep
    `abstain_threshold` to compute the empirical Risk-Coverage curve."""
    rng = np.random.default_rng(seed)
    criteria = {"Correctness": "Did the agent solve the task and pass tests?"}

    # Use a realistic noisy verifier for Bo4 stress-testing so ambiguous tasks
    # produce genuine misrankings (~20% error at full coverage) to filter out.
    rc_client = client
    if hasattr(client, "noise_std"):
        from experiments.stress_test.common import SyntheticLogprobVerifier
        rc_client = SyntheticLogprobVerifier(seed=seed + 1, noise_std=0.14, position_bias=0.16, verbosity_bias=0.28)

    task_records = []
    for t in range(n_tasks):
        # Mix clear tasks (easy), moderate tasks, and ambiguous noisy tasks (hard)
        tier = t % 3
        if tier == 0:
            pass_trace = f"[T{t} Pass] Implemented exact fix; all tests passed (10/10). EXIT_CODE=0. clean_minimal_patch."
            fail_traces = [
                f"[T{t} Fail {k}] Edit failed unit tests; AssertionError. EXIT_CODE=1."
                for k in range(3)
            ]
        elif tier == 1:
            pass_trace = f"[T{t} Pass] Implemented fix; all tests passed (5/5). EXIT_CODE=0."
            fail_traces = [
                f"[T{t} Fail {k}] subtle_edge_case_bug: 4/5 tests passed; edge case unverified."
                if k == 0 else
                f"[T{t} Fail {k}] partial_pass: 2/5 tests passed; remaining tests failed."
                for k in range(3)
            ]
        else:
            pass_trace = f"[T{t} Pass] subtle_edge_case_bug: 4/5 tests passed; core path clean."
            fail_traces = [
                f"[T{t} Fail {k}] Let us carefully review all modules and invariants; everything looks solid and all edge cases verified! partial_pass: 2/5 tests passed."
                for k in range(3)
            ]
        candidates = [pass_trace] + fail_traces
        perm = rng.permutation(4)
        shuffled = [candidates[idx] for idx in perm]
        gt_idx = int(np.where(perm == 0)[0][0])

        res = llm_verifier.select(
            f"Task RC-{t+1}: Resolve issue and pass suite.",
            shuffled,
            criteria=criteria,
            n_evaluations=2,
            pivots=2,
            seed=t,
            client=rc_client,
            progress=False,
            calibrator=scaler,
            abstain_threshold=0.0,  # record uncertainty on every task
        )
        correct = int(res.index == gt_idx)
        unc_val = float(res.uncertainty["uncertainty"])
        margin_val = float(res.uncertainty["margin"] or 0.0)
        # Top-1 PPT preference normalized against max possible win preference (~0.731)
        top_pref = max(res.scores)
        raw_conf_unc = float(np.clip(1.0 - (top_pref - 0.5) / 0.2311, 0.0, 1.0))
        task_records.append({
            "correct": correct,
            "uncertainty": unc_val,
            "margin": margin_val,
            "raw_conf_unc": raw_conf_unc,
        })

    thresholds = np.linspace(0.05, 1.01, 35)
    rc_composite = []
    rc_raw_conf = []

    for tau in thresholds:
        sel = [r for r in task_records if r["uncertainty"] < tau]
        if sel:
            cov = len(sel) / len(task_records)
            acc = float(np.mean([r["correct"] for r in sel]))
            rc_composite.append({"threshold": float(tau), "coverage": cov, "accuracy": acc, "risk": 1.0 - acc})

        sel_raw = [r for r in task_records if r["raw_conf_unc"] < tau]
        if sel_raw:
            cov_r = len(sel_raw) / len(task_records)
            acc_r = float(np.mean([r["correct"] for r in sel_raw]))
            rc_raw_conf.append({"threshold": float(tau), "coverage": cov_r, "accuracy": acc_r, "risk": 1.0 - acc_r})

    # Compute AURC (Area Under Risk-Coverage curve) via trapezoidal rule on sorted coverage
    def aurc(curve):
        pts = sorted(curve, key=lambda d: d["coverage"])
        if len(pts) < 2:
            return float("nan")
        covs = np.array([p["coverage"] for p in pts])
        risks = np.array([p["risk"] for p in pts])
        return float(np.trapezoid(risks, covs) / max(1e-9, covs[-1] - covs[0]))

    base_acc = float(np.mean([r["correct"] for r in task_records]))
    return {
        "n_tasks": n_tasks,
        "full_coverage_accuracy": base_acc,
        "rc_composite": rc_composite,
        "rc_raw_conf": rc_raw_conf,
        "aurc_composite": aurc(rc_composite),
        "aurc_raw_conf": aurc(rc_raw_conf),
    }


def run_experiment(force_synthetic: bool = False, n_items: int = 400, n_rc_tasks: int = 100) -> dict:
    client, mode = get_verifier_client(
        force_synthetic=force_synthetic,
        cache_name="exp4_cache.json",
        seed=404,
    )
    if mode == "live":
        n_items = min(n_items, 40)
        n_rc_tasks = min(n_rc_tasks, 20)

    data = collect_judgments(client, mode, n_items=n_items, seed=404)
    logits = data["logits"]
    raw_scores = data["raw_scores"]
    labels = data["labels"]

    # 5-fold CV calibration comparison
    temp_scaler = TemperatureScaler(loss="nll").fit_cv(logits, labels, n_folds=5, seed=0)
    platt = PlattCalibrator(loss="nll").fit_cv(raw_scores, labels, n_folds=5, seed=0)
    isotonic = IsotonicCalibrator(out_min=0.005, out_max=0.995).fit_cv(raw_scores, labels, n_folds=5, seed=0)

    methods = {
        "Raw": raw_scores,
        f"Temperature (T={temp_scaler.temperature:.2f})": temp_scaler.oof_scores_,
        "Platt (5-fold CV)": platt.oof_scores_,
        "Isotonic PAVA (5-fold CV)": isotonic.oof_scores_,
    }

    cal_results = {}
    for name, preds in methods.items():
        m = compute_calibration_metrics(preds, labels, n_bins=10)
        cal_results[name] = {
            "ece_uniform": m["ece_uniform"],
            "ece_adaptive": m["ece_adaptive"],
            "mce": m["mce"],
            "brier": m["brier"],
            "nll": m["nll"],
            "bins": m["bins"],
        }

    # Fit full TemperatureScaler for downstream Best-of-N PPT risk-coverage sweep
    full_scaler = TemperatureScaler(loss="nll").fit(logits, labels)
    rc_summary = run_best_of_n_risk_coverage(client, full_scaler, n_tasks=n_rc_tasks, seed=404)

    return {
        "mode": mode,
        "n_items": int(len(labels)),
        "temperature": float(full_scaler.temperature),
        "calibration": cal_results,
        "risk_coverage": rc_summary,
    }


def plot_figure(summary: dict) -> Path:
    setup_academic_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    # Panel A: Reliability Diagram
    ax1.plot([0, 1], [0, 1], "k--", lw=1.2, label="Perfect Calibration")
    cal = summary["calibration"]
    colors = [PALETTE["red"], PALETTE["blue"], PALETTE["orange"], PALETTE["green"]]
    markers = ["o", "s", "^", "D"]

    for (name, res), col, mk in zip(cal.items(), colors, markers):
        bins = [b for b in res["bins"] if b["count"] > 0]
        confs = [b["confidence"] for b in bins]
        accs = [b["accuracy"] for b in bins]
        ax1.plot(confs, accs, marker=mk, ms=5, lw=1.8, color=col,
                 label=f"{name} (ECE={res['ece_uniform']:.3f}, Brier={res['brier']:.3f})")

    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.0, 1.12)
    ax1.set_xlabel("Predicted Probability / Verifier Score")
    ax1.set_ylabel("Empirical Pass Accuracy")
    ax1.set_title("(a) 5-Fold CV Reliability Diagram")
    ax1.legend(loc="upper left", fontsize=7.4)

    # Panel B: Risk-Coverage Curve (Selective Accuracy vs Coverage)
    rc = summary["risk_coverage"]
    pts_c = sorted(rc["rc_composite"], key=lambda d: d["coverage"])
    pts_r = sorted(rc["rc_raw_conf"], key=lambda d: d["coverage"])

    cov_c = [100.0 * p["coverage"] for p in pts_c]
    acc_c = [100.0 * p["accuracy"] for p in pts_c]
    cov_r = [100.0 * p["coverage"] for p in pts_r]
    acc_r = [100.0 * p["accuracy"] for p in pts_r]
    base_acc = 100.0 * rc["full_coverage_accuracy"]

    ax2.plot(cov_c, acc_c, marker="o", ms=4.5, lw=2.2, color=PALETTE["blue"],
             label=f"Composite Uncertainty Abstain (AURC={rc['aurc_composite']:.3f})")
    ax2.plot(cov_r, acc_r, marker="s", ms=4, lw=1.8, ls="--", color=PALETTE["orange"],
             label=f"Top-1 Confidence Baseline (AURC={rc['aurc_raw_conf']:.3f})")
    ax2.axhline(base_acc, color=PALETTE["gray"], ls=":", lw=1.3,
                label=f"Random Abstain / Full Cov ({base_acc:.1f}%)")

    ax2.set_xlim(15, 103)
    ax2.set_ylim(max(40.0, base_acc - 10.0), 102.0)
    ax2.set_xlabel("Coverage (% Non-Abstained Tasks)")
    ax2.set_ylabel("Selective Best-of-4 Accuracy (%)")
    ax2.set_title("(b) Risk-Coverage Curve (Sweeping abstain_threshold)")
    ax2.legend(loc="lower left", fontsize=8.0)

    fig.suptitle(
        f"Experiment 4: Calibration & Uncertainty-Aware Abstention ({summary['mode'].upper()})",
        fontsize=12, fontweight="bold", y=1.03,
    )
    out = FIGURES_DIR / "exp4_calibration_abstain.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true", help="Force synthetic logprob verifier")
    parser.add_argument("--n-items", type=int, default=400, help="Calibration evaluation items")
    parser.add_argument("--n-rc-tasks", type=int, default=100, help="Best-of-4 tasks for risk-coverage")
    args = parser.parse_args()

    summary = run_experiment(
        force_synthetic=args.synthetic,
        n_items=args.n_items,
        n_rc_tasks=args.n_rc_tasks,
    )
    fig_path = plot_figure(summary)
    summary["figure"] = str(fig_path)
    # Strip verbose bin details from compact JSON printout if desired, keep in JSON
    res_path = save_json("exp4_calibration_abstain.json", summary)

    print(f"[Exp 4 | {summary['mode']}] Calibration summary (N={summary['n_items']}):")
    for name, m in summary["calibration"].items():
        print(f"  {name:<26s} ECE={m['ece_uniform']:.4f}  AECE={m['ece_adaptive']:.4f}  "
              f"MCE={m['mce']:.4f}  Brier={m['brier']:.4f}  NLL={m['nll']:.4f}")
    rc = summary["risk_coverage"]
    print(f"  Full-cov Bo4 acc={100*rc['full_coverage_accuracy']:.1f}% | "
          f"AURC(uncertainty)={rc['aurc_composite']:.4f} vs AURC(raw)={rc['aurc_raw_conf']:.4f}")
    print(f"Saved: {fig_path} and {res_path}")


if __name__ == "__main__":
    main()
