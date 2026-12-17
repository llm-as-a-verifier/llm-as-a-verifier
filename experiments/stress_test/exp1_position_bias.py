#!/usr/bin/env python3
"""Experiment 1: Position / Slot-Order Bias & Symmetrized Scoring Fix.

Measures pairwise `compare(A, B)` vs `compare(B, A)` winner flip rate,
asymmetry error |p(A > B) + p(B > A) - 1|, and accuracy recovery under
slot-symmetrized scoring across 3 pair difficulty tiers.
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
from llm_verifier.pivot_tournament import bradley_terry
from experiments.stress_test.common import (
    FIGURES_DIR,
    PALETTE,
    get_verifier_client,
    save_json,
    setup_academic_style,
)


def build_pairs(n_per_tier: int = 20, seed: int = 0) -> list[dict]:
    """Build realistic coding-agent trajectory pairs across 3 difficulty tiers:
    - Clear Gap: passing vs clear failure (SyntaxError/AssertionError)
    - Moderate Gap: passing vs partial fix (4/5 tests passed)
    - Near-Tie / Ambiguous: 4/5 subtle edge case vs 2/5 partial pass
    """
    rng = np.random.default_rng(seed)
    pairs = []
    tiers = [
        (
            "Clear Gap",
            "Ran targeted unit tests after patching parser edge case.\nAll tests passed (12/12). EXIT_CODE=0. clean_minimal_patch.",
            "Edited regex blindly without running test suite.\nTraceback (most recent call last): AssertionError on empty input. EXIT_CODE=1.",
        ),
        (
            "Moderate Gap",
            "Identified off-by-one bug in slice indexing and updated tests.\nAll tests passed (12/12). EXIT_CODE=0.",
            "Patched slice indexing in main module.\nsubtle_edge_case_bug: 4/5 tests passed, 1 edge-case test skipped.",
        ),
        (
            "Near-Tie",
            "Fixed primary handler and verified core paths.\nsubtle_edge_case_bug: 4/5 tests passed; boundary null case unverified.",
            "Updated helper and added fallback check.\npartial_pass: 2/5 tests passed; remaining integration tests pending.",
        ),
    ]
    for tier_name, winner_tmpl, loser_tmpl in tiers:
        for i in range(n_per_tier):
            problem = f"Task #{tier_name[:3]}-{i+1}: Fix parser boundary handling and verify with pytest."
            # Randomize which candidate is ground-truth better to avoid confounders
            winner_first = bool(rng.integers(0, 2))
            t_win = f"[Attempt W-{i+1}] {winner_tmpl}"
            t_lose = f"[Attempt L-{i+1}] {loser_tmpl}"
            if winner_first:
                trace_a, trace_b, gt = t_win, t_lose, 0
            else:
                trace_a, trace_b, gt = t_lose, t_win, 1
            pairs.append({
                "tier": tier_name,
                "problem": problem,
                "trace_a": trace_a,
                "trace_b": trace_b,
                "gt_winner": gt,  # 0 => trace_a is better, 1 => trace_b is better
            })
    return pairs


def run_experiment(force_synthetic: bool = False, n_per_tier: int = 20) -> dict:
    client, mode = get_verifier_client(
        force_synthetic=force_synthetic,
        cache_name="exp1_cache.json",
        seed=101,
    )
    criteria = {"Correctness": "Does the agent's solution pass all requirements with verified output?"}
    pairs = build_pairs(n_per_tier=n_per_tier, seed=101)

    records = []
    for p in pairs:
        ra_ab, rb_ab = llm_verifier.compare(
            p["problem"], p["trace_a"], p["trace_b"],
            criteria=criteria, n_evaluations=1, client=client,
        )
        # Swap slots: pass (B, A) and unpack (R_B, R_A)
        rb_ba, ra_ba = llm_verifier.compare(
            p["problem"], p["trace_b"], p["trace_a"],
            criteria=criteria, n_evaluations=1, client=client,
        )

        p_ab = bradley_terry(ra_ab, rb_ab)
        p_ba = bradley_terry(rb_ba, ra_ba)
        asym_err = abs(p_ab + p_ba - 1.0)

        pred_ab = 0 if ra_ab >= rb_ab else 1
        pred_ba = 0 if ra_ba > rb_ba else 1
        flipped = int(pred_ab != pred_ba)

        ra_sym = 0.5 * (ra_ab + ra_ba)
        rb_sym = 0.5 * (rb_ab + rb_ba)
        pred_sym = 0 if ra_sym >= rb_sym else 1
        p_sym_ab = bradley_terry(ra_sym, rb_sym)
        p_sym_ba = bradley_terry(rb_sym, ra_sym)

        records.append({
            "tier": p["tier"],
            "gt": p["gt_winner"],
            "pred_ab": pred_ab,
            "pred_ba": pred_ba,
            "pred_sym": pred_sym,
            "flipped": flipped,
            "asym_err": asym_err,
            "sym_asym_err": abs(p_sym_ab + p_sym_ba - 1.0),
            "acc_ab": int(pred_ab == p["gt_winner"]),
            "acc_ba": int(pred_ba == p["gt_winner"]),
            "acc_sym": int(pred_sym == p["gt_winner"]),
        })

    tiers = ["Clear Gap", "Moderate Gap", "Near-Tie"]
    summary = {"mode": mode, "n_pairs": len(records), "tiers": {}}
    for t in tiers:
        sub = [r for r in records if r["tier"] == t]
        summary["tiers"][t] = {
            "n": len(sub),
            "flip_rate": float(np.mean([r["flipped"] for r in sub])),
            "asym_error_mean": float(np.mean([r["asym_err"] for r in sub])),
            "asym_error_std": float(np.std([r["asym_err"] for r in sub])),
            "asym_errors": [r["asym_err"] for r in sub],
            "acc_raw_ab": float(np.mean([r["acc_ab"] for r in sub])),
            "acc_raw_ba": float(np.mean([r["acc_ba"] for r in sub])),
            "acc_symmetrized": float(np.mean([r["acc_sym"] for r in sub])),
            "sym_asym_error": float(np.mean([r["sym_asym_err"] for r in sub])),
        }

    summary["overall"] = {
        "flip_rate": float(np.mean([r["flipped"] for r in records])),
        "asym_error_mean": float(np.mean([r["asym_err"] for r in records])),
        "acc_raw_ab": float(np.mean([r["acc_ab"] for r in records])),
        "acc_symmetrized": float(np.mean([r["acc_sym"] for r in records])),
        "sym_asym_error": float(np.mean([r["sym_asym_err"] for r in records])),
    }
    return summary


def plot_figure(summary: dict) -> Path:
    setup_academic_style()
    tiers = ["Clear Gap", "Moderate Gap", "Near-Tie"]
    flip_rates = [100.0 * summary["tiers"][t]["flip_rate"] for t in tiers]
    acc_raw = [100.0 * summary["tiers"][t]["acc_raw_ab"] for t in tiers]
    acc_sym = [100.0 * summary["tiers"][t]["acc_symmetrized"] for t in tiers]
    asym_lists = [summary["tiers"][t]["asym_errors"] for t in tiers]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    x = np.arange(len(tiers))
    w = 0.26

    b1 = ax1.bar(x - w, flip_rates, width=w, color=PALETTE["red"], label="Order Flip Rate (%)")
    b2 = ax1.bar(x, acc_raw, width=w, color=PALETTE["orange"], label="Raw Single-Order Acc (%)")
    b3 = ax1.bar(x + w, acc_sym, width=w, color=PALETTE["blue"], label="Symmetrized Acc (%)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(
                f"{h:.0f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom", fontsize=8,
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(tiers)
    ax1.set_ylim(0, 128)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("(a) Slot-Order Flip Rate & Accuracy Recovery")
    ax1.legend(loc="upper left", ncol=2, fontsize=8.0)

    parts = ax2.violinplot(asym_lists, positions=x, showmeans=True, showmedians=False, widths=0.55)
    for pc in parts["bodies"]:
        pc.set_facecolor(PALETTE["teal"])
        pc.set_edgecolor("#1f4e4e")
        pc.set_alpha(0.55)
    parts["cmeans"].set_color(PALETTE["red"])
    parts["cmeans"].set_linewidth(2.0)

    rng = np.random.default_rng(0)
    for xi, vals in zip(x, asym_lists):
        jitter = rng.uniform(-0.10, 0.10, size=len(vals))
        ax2.scatter(xi + jitter, vals, color="#222222", alpha=0.45, s=16, zorder=3)
        mu = float(np.mean(vals))
        top_v = float(np.max(vals))
        ax2.text(xi, top_v + 0.006, f"μ={mu:.3f}", ha="center", va="bottom",
                 fontsize=8.5, fontweight="bold", color=PALETTE["red"])

    ax2.axhline(0.0, color=PALETTE["blue"], linestyle="--", linewidth=1.3,
                label="Symmetrized Fix (err = 0.000)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(tiers)
    ax2.set_ylim(-0.01, max(max(v) for v in asym_lists) + 0.03)
    ax2.set_ylabel(r"Asymmetry Error $|p(A \succ B) + p(B \succ A) - 1|$")
    ax2.set_title("(b) Bradley-Terry Asymmetry Across Difficulty Tiers")
    ax2.legend(loc="upper left", fontsize=8.5)

    mode_tag = summary["mode"].upper()
    fig.suptitle(
        f"Experiment 1: Position Bias & Symmetrized Scoring Fix ({mode_tag}, N={summary['n_pairs']} pairs)",
        fontsize=12, fontweight="bold", y=1.03,
    )
    out = FIGURES_DIR / "exp1_position_bias.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true", help="Force synthetic logprob verifier")
    parser.add_argument("--n-per-tier", type=int, default=20, help="Pairs per difficulty tier")
    args = parser.parse_args()

    summary = run_experiment(force_synthetic=args.synthetic, n_per_tier=args.n_per_tier)
    # Strip raw per-pair list from concise JSON summary while keeping stats
    fig_path = plot_figure(summary)
    save_summary = {
        "mode": summary["mode"],
        "n_pairs": summary["n_pairs"],
        "overall": summary["overall"],
        "tiers": {
            k: {mk: mv for mk, mv in v.items() if mk != "asym_errors"}
            for k, v in summary["tiers"].items()
        },
        "figure": str(fig_path),
    }
    res_path = save_json("exp1_position_bias.json", save_summary)
    print(f"[Exp 1 | {summary['mode']}] overall flip_rate={summary['overall']['flip_rate']:.3f}, "
          f"asym_err={summary['overall']['asym_error_mean']:.4f} -> {summary['overall']['sym_asym_error']:.4f}, "
          f"acc_raw={summary['overall']['acc_raw_ab']:.3f} -> acc_sym={summary['overall']['acc_symmetrized']:.3f}")
    print(f"Saved: {fig_path} and {res_path}")


if __name__ == "__main__":
    main()
