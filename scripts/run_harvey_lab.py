#!/usr/bin/env python3
"""
Best-of-3 selection on Harvey LAB (legal work product), verified by
deepseek-flash.

Each agent model attempted the same 100 tasks three times (traces from the
Paralax export). Harvey LAB reports two numbers per attempt, and so does this
script, each as Pass@1 vs LLM-as-a-Verifier vs Oracle:

  * all-pass rate — the attempt meets every point of the task's rubric;
  * criterion pass rate — the share of the rubric's points it meets.

For each model this runs the tournament over the three attempts (pivots=1,
K=2). Only tasks whose attempts disagree on all-pass ("swing" tasks) can
change the all-pass rate, so by default only those are scored. The criterion
pass rate can also move on tasks where no attempt passes — most of the
benchmark — and `--score-no-pass` scores those as well (ring only, which for
three attempts is every pair, in both prompt orders once K >= 2).

Every comparison of a task opens with the same block — the task statement
and its source documents, ~60k tokens — so one comparison per task is scored
first to put that block in the backend's prefix cache before the rest fan
out.

Usage:
    python scripts/run_harvey_lab.py                       # all three models
    python scripts/run_harvey_lab.py deepseek-v4-flash     # one model
    python scripts/run_harvey_lab.py --criteria my.md --label mine
    python scripts/run_harvey_lab.py --score-no-pass \\
        --only responsiveness --pivots 0   # criterion pass rate, every task
"""

import argparse
import dataclasses
import json
import os
import random
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from llm_verifier import pivot_tournament as ppt  # noqa: E402
from llm_verifier.benchmarks import BENCHMARKS, HARVEY_LAB_MODELS  # noqa: E402
from llm_verifier.fine_grained_reward import (  # noqa: E402
    USAGE,
    LazyClient,
    MissingAPIKeyError,
    cache_key,
    default_max_workers,
    directed_reward,
    load_dotenv,
    score_directed_pairs,
)
from llm_verifier.loaders import LOADERS  # noqa: E402
from llm_verifier.prompts import load_prompts, select_criteria  # noqa: E402
from run import _abs, classify, report, run_benchmark  # noqa: E402

load_dotenv(ROOT_DIR)

N_TRIALS = 3
PIVOTS = 1
N_EVALUATIONS = 2


def _load_once(loader):
    """The loader replays every model's traces to rebuild a task's source
    documents; keep the latest model so the phases below share one load."""
    last = {}

    def load(data, root):
        key = data["model"]
        if key not in last:
            last.clear()
            last[key] = loader(data, root)
        return last[key]
    return load


LOADERS["harvey"] = _load_once(LOADERS["harvey"])


def warm_task_prefixes(tasks, rings, criteria, note, max_workers, cache_file):
    """Score one comparison per task (first ring pair, first criterion,
    first repeat) so the task's shared prompt prefix is cached. The result
    lands in the score cache, so the main run does not repeat it."""
    first = {task: ring[:1] for task, ring in rings.items()}
    print("Warm-up: one comparison per task")
    os.makedirs(os.path.dirname(cache_file), exist_ok=True)
    score_directed_pairs(LazyClient(), tasks, first, criteria[:1], note, 1,
                         max_workers, cache_file)


def rubric_rates(tasks, scores, swing_rings, no_pass_rings, criteria_ids,
                 n_reps, k):
    """Criterion pass rate (rubric points met / points in the rubric) of the
    average attempt, of the verifier's pick and of the best attempt, summed
    over tasks. A task the verifier has not scored counts at its average."""
    def scored(task, pairs):
        return all(cache_key(cid, task, a, b, rep) in scores
                   for a, b in pairs for cid in criteria_ids
                   for rep in range(n_reps))

    def pick(task, ring, pivots):
        return ppt.select_best(
            len(tasks[task]), ring, pivots,
            lambda a, b: directed_reward(scores, task, a, b, criteria_ids,
                                         n_reps))[0]

    out = dict(pass1=0.0, verifier=0.0, oracle=0.0, chosen=0, unscored=0)
    for task, trials in tasks.items():
        rates = [t["criteria_passed"] / t["criteria_total"] for t in trials]
        average = sum(rates) / len(rates)
        chosen = None
        if task in swing_rings:         # same pick as the all-pass table
            chosen = pick(task, swing_rings[task], k)
        elif task in no_pass_rings:
            if scored(task, no_pass_rings[task]):
                chosen = pick(task, no_pass_rings[task], 0)
            else:
                out["unscored"] += 1
        out["pass1"] += average
        out["verifier"] += average if chosen is None else rates[chosen]
        out["oracle"] += max(rates)
        out["chosen"] += chosen is not None
    return out


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="*", default=list(HARVEY_LAB_MODELS),
                        help="agent models to run (default: all three)")
    parser.add_argument("--criteria", default=None,
                        help="criteria file or name to use instead of "
                             "criteria/harvey_lab.md (all its criteria)")
    parser.add_argument("--only", nargs="+", default=None, metavar="ID",
                        help="use only these criterion ids of the file "
                             "(scores are cached per criterion, so a subset "
                             "of a finished run costs nothing)")
    parser.add_argument("--label", default=None,
                        help="suffix for this run's cache and results files")
    parser.add_argument("--score-no-pass", action="store_true",
                        help="also score the tasks where no attempt passes "
                             "(ring only), so the criterion pass rate is "
                             "the verifier's pick on every task")
    parser.add_argument("--n-evaluations", type=int, default=N_EVALUATIONS)
    parser.add_argument("--pivots", type=int, default=PIVOTS,
                        help="pivots k (default 1; 0 scores the ring only, "
                             "which for 3 attempts is already every pair "
                             "in both prompt orders)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-workers", type=int, default=None)
    args = parser.parse_args()
    unknown = [m for m in args.models if m not in HARVEY_LAB_MODELS]
    if unknown:
        parser.error(f"unknown model(s) {', '.join(unknown)}; "
                     f"choose from {', '.join(HARVEY_LAB_MODELS)}")

    label = f"_{args.label}" if args.label else ""
    only = f"_{'-'.join(args.only)}" if args.only else ""
    max_workers = args.max_workers or default_max_workers()
    rows = []       # (model label, metrics)
    for model in args.models:
        cfg = BENCHMARKS[f"harvey_lab_{model}"]
        if args.criteria:
            cfg = dataclasses.replace(cfg, prompts=args.criteria, criteria=[])
        if args.only:
            cfg = dataclasses.replace(cfg, criteria=args.only)
        # One score cache per model and criteria file (keys carry the
        # criterion and task ids, so criterion subsets share it); one
        # results file per subset.
        cache_file = _abs(cfg.cache.replace(".json", f"{label}.json"))
        note, all_criteria = load_prompts(cfg.prompts)
        criteria = select_criteria(all_criteria, cfg.criteria)
        tasks, _ = LOADERS[cfg.loader](cfg.data, ROOT_DIR)
        tasks = {name: trials[:N_TRIALS] for name, trials in tasks.items()}
        all_pass, swing = classify(tasks)
        no_pass = sorted(set(tasks) - set(all_pass) - set(swing))
        # Same seed and task order as run_benchmark, hence its rings.
        rng = random.Random(args.seed)
        swing_rings = {t: ppt.ring_cycle(len(tasks[t]), rng) for t in swing}
        rng = random.Random(f"no-pass:{args.seed}")
        no_pass_rings = {t: ppt.ring_cycle(len(tasks[t]), rng)
                         for t in no_pass}

        before = USAGE.copy()
        warm_task_prefixes(tasks, swing_rings, criteria, note, max_workers,
                           cache_file)
        out = run_benchmark(
            cfg, pivots=args.pivots, n_evaluations=args.n_evaluations,
            seed=args.seed, max_workers=max_workers, n_trials=N_TRIALS,
            cache_file=cache_file,
            results_file=cfg.results.replace(".txt", f"{label}{only}.txt"))
        if args.score_no_pass:
            print(f"Tasks with no passing attempt: {len(no_pass)}")
            warm_task_prefixes(tasks, no_pass_rings, criteria, note,
                               max_workers, cache_file)
            score_directed_pairs(
                LazyClient(), tasks, no_pass_rings, criteria, note,
                args.n_evaluations, max_workers, cache_file)
        out["usage"] = USAGE - before       # warm-ups included
        report(cfg, **out)

        scores = {}
        if os.path.exists(cache_file):
            with open(cache_file) as f:
                scores = json.load(f)
        out["rubric"] = rubric_rates(
            tasks, scores, swing_rings, no_pass_rings,
            out["criteria_ids"], args.n_evaluations, args.pivots)
        rows.append((HARVEY_LAB_MODELS[model], out))

    summarize(rows)


def summarize(rows):
    """All-pass rate and criterion pass rate per agent model, and pooled."""
    def all_pass(name, outs):
        n = sum(o["n_tasks"] for o in outs)
        swing = sum(o["n_swing"] for o in outs)
        floor = sum(o["oracle"] - o["n_swing"] for o in outs)  # all-pass tasks
        picked = sum(o["verifier"] for o in outs) - floor
        return (f"{name:<20s} {100 * sum(o['pass1'] for o in outs) / n:>7.1f}% "
                f"{100 * (floor + picked) / n:>8.1f}% "
                f"{100 * sum(o['oracle'] for o in outs) / n:>6.1f}% "
                f"{picked:>7d}/{swing:<5d}")

    def rubric(name, outs):
        n = sum(o["n_tasks"] for o in outs)
        r = [o["rubric"] for o in outs]
        return (f"{name:<20s} {100 * sum(x['pass1'] for x in r) / n:>7.2f}% "
                f"{100 * sum(x['verifier'] for x in r) / n:>8.2f}% "
                f"{100 * sum(x['oracle'] for x in r) / n:>6.2f}% "
                f"{sum(x['chosen'] for x in r):>7d}/{n:<5d}")

    tables = [
        ("all-pass rate", all_pass,
         f"{'Agent model':<20s} {'Pass@1':>8s} {'Verifier':>9s} "
         f"{'Oracle':>7s} {'swing picked':>13s}"),
        ("criterion pass rate", rubric,
         f"{'Agent model':<20s} {'Pass@1':>8s} {'Verifier':>9s} "
         f"{'Oracle':>7s} {'tasks chosen':>13s}"),
    ]
    for title, line, header in tables:
        print("\n" + "=" * 72)
        print(f"HARVEY LAB best-of-{N_TRIALS}, verified by deepseek-flash"
              f"  {title}")
        print(header)
        for name, out in rows:
            print(line(name, [out]))
        if len(rows) > 1:
            print(line("Pooled", [out for _, out in rows]))
    unscored = sum(out["rubric"]["unscored"] for _, out in rows)
    if unscored:
        print(f"  ({unscored} task sets with no passing attempt are not "
              "scored and count at their Pass@1 average; "
              "--score-no-pass scores them)")


if __name__ == "__main__":
    try:
        main()
    except MissingAPIKeyError as e:
        print(f"Error: {e}")
        sys.exit(1)
