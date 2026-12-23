#!/usr/bin/env python3
"""
Inkling-2-Mini self-verification for painting (best of 10).

The candidates are watercolor paintings: 5 Christmas prompts x 10 paintings,
written as p5.brush sketches by Inkling-2-Mini after RL on the tinker-cookbook
`paint_rl` recipe. The verifier is the BASE Inkling-2-Mini on Tinker — the
same model family that painted them, without the RL weights — scoring pairs
of rendered images on the three criteria the recipe used as its training
reward (criteria/painting.md), with the score read from token logprobs.

Per prompt, a Probabilistic Pivot Tournament (pivots=4, K=2 repeated
verifications) picks one painting. The pick is then looked up in held-out
absolute grades from a different, stronger model (GPT-6.3 Astra by default),
which the verifier never sees:

    Average of 10  — a single sample (unrendered sketches score 0)
    Verifier pick  — what test-time scaling with self-verification gets
    Oracle         — the best of 10 by the held-out grader itself

Usage:
    export TINKER_API_KEY=...
    python scripts/run_painting_bo10.py
    python scripts/run_painting_bo10.py --seed 1 --max-workers 3000
"""

import argparse
import json
import os
import random
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from llm_verifier import pivot_tournament as ppt  # noqa: E402
from llm_verifier.benchmarks import BENCHMARKS  # noqa: E402
from llm_verifier.fine_grained_reward import (  # noqa: E402
    GRANULARITY,
    TINKER_MODEL,
    USAGE,
    LazyClient,
    MissingAPIKeyError,
    create_tinker_client,
    directed_reward,
    format_usage,
    load_dotenv,
    score_directed_pairs,
)
from llm_verifier.loaders import LOADERS, load_painting  # noqa: E402
from llm_verifier.prompts import load_prompts, select_criteria  # noqa: E402

load_dotenv(ROOT_DIR)

PIVOTS = 4
N_EVALUATIONS = 2
MAX_WORKERS = 2000


def _abs(path):
    return path if os.path.isabs(path) else os.path.join(ROOT_DIR, path)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=TINKER_MODEL,
                        help=f"Tinker verifier model (default: {TINKER_MODEL})")
    parser.add_argument("--pivots", type=int, default=PIVOTS)
    parser.add_argument("--n-evaluations", type=int, default=N_EVALUATIONS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-workers", type=int, default=MAX_WORKERS)
    parser.add_argument("--n-tasks", type=int, default=None,
                        help="only the first N prompts (smoke test)")
    args = parser.parse_args()

    cfg = BENCHMARKS["painting"]
    k, n_reps = args.pivots, args.n_evaluations
    note, all_criteria = load_prompts(cfg.prompts)
    criteria = select_criteria(all_criteria, cfg.criteria)
    criteria_ids = [c["id"] for c in criteria]

    print(f"Loading {cfg.name} ...")
    tasks, n_cand = LOADERS[cfg.loader](cfg.data, ROOT_DIR)
    failed = load_painting.failed
    if args.n_tasks:
        tasks = dict(list(sorted(tasks.items()))[:args.n_tasks])
    names = sorted(tasks)
    n_shown = sum(len(t) for t in tasks.values())
    print(f"  prompts={len(names)}  paintings={n_shown} rendered "
          f"(+{sum(failed[t] for t in names)} not rendered)  N={n_cand}")
    print(f"  verifier={args.model}  criteria={criteria_ids}  K={n_reps}  "
          f"pivots={k}  seed={args.seed}  max_workers={args.max_workers}")

    tag = "" if args.seed == 0 else f"_seed{args.seed}"
    cache_file = _abs(cfg.cache.replace(".json", f"{tag}.json"))
    os.makedirs(os.path.dirname(cache_file), exist_ok=True)
    lazy = LazyClient()
    lazy.get = lambda: _client(lazy, args)
    usage_before = USAGE.copy()

    def directed_for(scores):
        return lambda a, b, t: directed_reward(
            scores, t, a, b, criteria_ids, n_reps)

    rng = random.Random(args.seed)
    rings = {t: ppt.ring_cycle(len(tasks[t]), rng) for t in names}

    print("Phase A: ring pass")
    scores = score_directed_pairs(
        lazy, tasks, rings, criteria, note, n_reps, args.max_workers,
        cache_file, model=args.model)
    directed = directed_for(scores)

    pr_pairs = {}
    for t in names:
        n = len(tasks[t])
        w, c = [0.0] * n, [0] * n
        ppt.accumulate(rings[t], lambda a, b, t=t: directed(a, b, t), w, c)
        pr_pairs[t] = ppt.pivot_round_pairs(n, ppt.select_pivots(w, c, k))

    print("Phase B: pivot rounds")
    scores = score_directed_pairs(
        lazy, tasks, pr_pairs, criteria, note, n_reps, args.max_workers,
        cache_file, model=args.model)
    directed = directed_for(scores)

    graders = sorted(next(iter(tasks.values()))[0]["scores"])
    rows, comparisons = [], 0
    for t in names:
        trials = tasks[t]
        n = len(trials)
        w, c = [0.0] * n, [0] * n
        ppt.accumulate(rings[t], lambda a, b, t=t: directed(a, b, t), w, c)
        ppt.accumulate(pr_pairs[t], lambda a, b, t=t: directed(a, b, t), w, c)
        pref = [w[i] / c[i] if c[i] else 0.0 for i in range(n)]
        best = max(range(n), key=lambda i: (pref[i], -i))
        comparisons += len(rings[t]) + len(pr_pairs[t])
        rows.append({
            "task": t, "prompt": trials[0]["problem"],
            "selected": trials[best]["trial_name"],
            "candidates": [
                {"name": tr["trial_name"], "preference": round(pref[i], 4),
                 **tr["scores"]} for i, tr in enumerate(trials)],
            # Unrendered sketches count as 0 in the single-sample average.
            **{f"average_{g}": sum(tr["scores"][g] for tr in trials) / n_cand
               for g in graders},
            **{f"selected_{g}": trials[best]["scores"][g] for g in graders},
            **{f"oracle_{g}": max(tr["scores"][g] for tr in trials)
               for g in graders},
        })

    usage = USAGE - usage_before
    m = len(rows)

    def mean(key):
        return sum(r[key] for r in rows) / m

    lines = [
        "", "=" * 72, cfg.name,
        f"  g{GRANULARITY}  criteria={criteria_ids}  K={n_reps}  "
        f"pivots={k}  seed={args.seed}",
        f"  prompts={m}  N={n_cand}  rendered={n_shown}  "
        f"comparisons/prompt={comparisons / m:.1f}",
        "=" * 72,
    ]
    for g in graders:
        hits = sum(r[f"selected_{g}"] >= r[f"oracle_{g}"] - 1e-9 for r in rows)
        gap = mean(f"oracle_{g}") - mean(f"average_{g}")
        closed = ((mean(f"selected_{g}") - mean(f"average_{g}")) / gap
                  if gap else 0.0)
        lines += [
            f"Held-out grader: {g}",
            f"  {'Average of ' + str(n_cand):<28s}  {mean(f'average_{g}'):.3f}",
            f"  {'LLM-as-a-Verifier pick':<28s}  {mean(f'selected_{g}'):.3f}"
            f"   ({100 * closed:.0f}% of the gap to oracle; "
            f"picks an oracle-best painting on {hits}/{m} prompts)",
            f"  {'Oracle (Bo' + str(n_cand) + ')':<28s}  "
            f"{mean(f'oracle_{g}'):.3f}",
            "-" * 72,
        ]
    lines += [*format_usage(usage), ""]
    print("\n".join(lines))

    results_file = _abs(cfg.results.replace(".txt", f"{tag}.txt"))
    os.makedirs(os.path.dirname(results_file), exist_ok=True)
    with open(results_file, "w") as f:
        f.write("\n".join(lines))
    with open(results_file.replace(".txt", "_selections.json"), "w") as f:
        json.dump(rows, f, indent=1)
    print(f"Results saved: {results_file}")


def _client(lazy, args):
    if lazy._client is None:
        lazy._client = create_tinker_client(
            model=args.model, max_connections=args.max_workers)
    return lazy._client


if __name__ == "__main__":
    try:
        main()
    except MissingAPIKeyError as e:
        print(f"Error: {e}")
        sys.exit(1)
