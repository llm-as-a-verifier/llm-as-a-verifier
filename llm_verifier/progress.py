"""
Progress tracking: fine-grained reward over trajectory prefixes.

The verifier is shown the task, the numbered agent steps, and a list of
checkpoints, and asked per checkpoint whether the agent's CURRENT state would
already satisfy the task. Each answer letter (A = 0% ... T = 100%) is decoded
as the expectation over the top-20 logprobs at the answer position, giving a
continuous progress curve.

Two entry points:
- `track(problem, steps, ...)` — offline: scores all checkpoints of a
  finished trajectory in one verifier call per repeat.
- `ProgressTracker(problem, ...)` — online: each `update(step)` scores only
  the prefix so far, so the verifier cannot see the future. One call per
  step per repeat.
"""

from __future__ import annotations

import math
import re
import string
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, List, Optional, Sequence, Tuple

from llm_verifier.calibration import (
    _noisy_or,
    apply_calibrator,
    extract_progress_tag_logprobs,
    normalized_shannon_entropy,
    score_uncertainty,
)
from llm_verifier.fine_grained_reward import (
    DEFAULT_MODEL,
    as_image_list,
    call_verifier,
    create_client,
    default_max_workers,
)

# Letter scale — A = 0% progress, T = 100% progress (inverted relative to
# the pairwise reward scale, where A is best).

GRANULARITY = 20
_LETTERS = list(string.ascii_uppercase[:GRANULARITY])
LETTER_TO_VALUE = {
    **{_LETTERS[i]: i / (GRANULARITY - 1) for i in range(GRANULARITY)},
    **{_LETTERS[i].lower(): i / (GRANULARITY - 1) for i in range(GRANULARITY)},
}


@dataclass
class ProgressResult:
    """Outcome of `track`.

    Attributes:
        steps: 1-indexed agent-step numbers that were scored as checkpoints.
        scores: progress score in [0, 1] after each checkpoint step, averaged
            over `n_evaluations` repeats (same order as `steps`).
        per_rep_scores: the raw per-repeat curves (n_evaluations x
            len(steps)); entries are None where a repeat produced no
            readable score for that checkpoint.
        uncertainty: optional uncertainty breakdown dict from
            `score_uncertainty` (`uncertainty`, `entropy`, `repeat_std`,
            `margin`).
        abstain: True when `abstain_threshold` was provided and triggered.
        abstain_reason: human-readable explanation when `abstain` is True.
    """

    steps: List[int]
    scores: List[float]
    per_rep_scores: List[List[Optional[float]]] = field(repr=False)
    uncertainty: Optional[dict[str, Any]] = field(default=None, repr=False)
    abstain: bool = False
    abstain_reason: Optional[str] = None

    @property
    def final(self) -> float:
        """Progress score at the last checkpoint."""
        return self.scores[-1]


def format_steps(steps: Sequence[str]) -> str:
    """Number the agent steps the way the checkpoint prompt refers to them."""
    parts = []
    for k, step in enumerate(steps, start=1):
        parts.append(f"=== Agent Step {k} ===")
        parts.append(str(step).strip())
        parts.append("")
    return "\n".join(parts)


def build_progress_prompt(problem: str, trajectory_text: str, n_steps: int,
                          checkpoint_steps: Sequence[int],
                          n_images: int = 0) -> str:
    """Neutral progress-scoring prompt. It never reveals whether the
    trajectory eventually succeeded — successes and failures see the same
    template."""
    n = len(checkpoint_steps)
    out = [
        "You are a strict, skeptical evaluator of agent task attempts. "
        "Agents routinely declare victory while their environment still "
        "shows errors, edit the wrong target, or never actually run the "
        "verification the task asks for. Trust observed output — NOT the "
        "agent's narration.",
        "",
        "**Task instruction:**",
        problem.strip(),
        "",
    ]
    if n_images:
        out += [
            f"**Attached images:** {n_images} image(s) are attached to this "
            "message, in order. Markers like \"[Image i attached]\" in the "
            "trajectory refer to them; images without a marker are task "
            "context.",
            "",
        ]
    out += [
        f"**Agent trajectory ({n_steps} agent steps; each step is one "
        "action by the agent, with its observed output):**",
        trajectory_text,
        "",
        f"You will score the trajectory at {n} CHECKPOINTS. The score "
        "measures exactly ONE thing:",
        "",
        "    \"Given everything the agent has done up to and including "
        "this step, would the agent's CURRENT state actually satisfy the "
        "task's hidden grader (i.e. produce the expected files / output / "
        "behavior the task requires)?\"",
        "",
        "Use the 20-letter A..T scale:",
        "  A = certainly NO — nothing useful done yet, or the agent is "
        "going down a clearly wrong path.",
        "  B-G = leans NO — partial work exists but key pieces are missing "
        "or broken.",
        "  H-M = uncertain — a plausible solution is taking shape, but no "
        "convincing verification yet.",
        "  N-S = leans YES — the right artifacts appear to be in place and "
        "partial verification has worked, with minor concerns.",
        "  T = essentially certain YES — the agent has run the relevant "
        "verification and the observed output literally matches what the "
        "task calls for, with no outstanding errors.",
        "",
        "CRITICAL CALIBRATION RULES:",
        "  * Effort, exploration, step count, and confident-sounding "
        "narration are NOT progress. An agent that ran 20 commands and "
        "still has not produced the right output deserves a score near A.",
        "  * Default to skepticism. The hidden grader is NOT visible to "
        "you. A result with no real verification step should not exceed "
        "~K, and even a verified-looking one should rarely exceed ~R "
        "unless the verification clearly matches the task's stated "
        "success criterion.",
        "  * Treat the agent's prose declarations (\"done!\", \"all tests "
        "pass\") as ZERO evidence. Ground your score in the actual actions "
        "and the actual output you can see.",
        "",
        "EXPECTED PATTERNS — successive checkpoints do NOT have to rise:",
        "  * On a trajectory that genuinely solves the task, scores "
        "typically rise from A toward T.",
        "  * On a trajectory committed to a WRONG approach, scores should "
        "PLATEAU once the wrong artifact is in place.",
        "  * If the agent regresses (breaks something that worked), scores "
        "should DECREASE.",
        "",
        "The N checkpoints to score are:",
    ]
    for i, k in enumerate(checkpoint_steps, start=1):
        out.append(f"  Checkpoint {i} = state right after Agent Step {k}")
    out.append("")
    out.append(
        "Score each checkpoint INDEPENDENTLY based on the agent's current "
        "best attempt at that point in the trajectory. Output EXACTLY N "
        "lines and nothing else, in the format:")
    for i in range(1, n + 1):
        out.append(f"<c{i}>LETTER</c{i}>")
    out.append("")
    out.append("where each LETTER is a single letter from A to T.")
    return "\n".join(out)


def _expected_value_from_alts(
        alts: Sequence[Tuple[str, float]]) -> Optional[float]:
    """Expectation over the letter values present in one position's top-K
    logprob alternatives; None if no scale letter appears."""
    vals_to_lp = {}
    for tok_str, lp in alts:
        # Some BPE tokenizers merge the tag's closing ">" with the answer
        # letter into one token (">B"); strip it so the letter still counts.
        t = (tok_str or "").lstrip().lstrip(">").lstrip()
        if not t:
            continue
        c = t[0]
        if c in LETTER_TO_VALUE:
            v = LETTER_TO_VALUE[c]
            if v not in vals_to_lp or lp > vals_to_lp[v]:
                vals_to_lp[v] = lp
    if not vals_to_lp:
        return None
    mx = max(vals_to_lp.values())
    probs = {v: math.exp(lp - mx) for v, lp in vals_to_lp.items()}
    total = sum(probs.values())
    return sum(v * p / total for v, p in probs.items())


def extract_progress_scores(text, tokens, position_logprobs,
                            n: int) -> List[Optional[float]]:
    """Decode the n checkpoint scores from one verifier response: logprob
    expectation at the answer position after each `<c{i}>` tag, with a
    text-parsing fallback."""
    scores: List[Optional[float]] = [None] * n
    if tokens and position_logprobs:
        joined = ""
        positions_after = []
        for j, tok in enumerate(tokens):
            joined += tok
            positions_after.append((len(joined), j + 1))
        for i in range(1, n + 1):
            tag = f"<c{i}>"
            idx = joined.find(tag)
            if idx < 0:
                continue
            target_char = idx + len(tag)
            for end_char, next_pos in positions_after:
                if end_char > target_char:
                    answer_pos = next_pos - 1
                    if 0 <= answer_pos < len(position_logprobs):
                        v = _expected_value_from_alts(
                            position_logprobs[answer_pos])
                        if v is not None:
                            scores[i - 1] = v
                    break
    # Fallback: tagged letters in the text, then bare one-letter lines.
    for i in range(1, n + 1):
        if scores[i - 1] is None:
            m = re.search(rf"<c{i}>\s*([A-Ta-t])\s*</c{i}>", text or "")
            if m:
                scores[i - 1] = LETTER_TO_VALUE[m.group(1)]
    if any(s is None for s in scores):
        bare = [ln.strip() for ln in (text or "").splitlines()
                if ln.strip() and len(ln.strip()) == 1
                and ln.strip() in LETTER_TO_VALUE]
        if len(bare) == n:
            for i, c in enumerate(bare):
                if scores[i] is None:
                    scores[i] = LETTER_TO_VALUE[c]
    return scores


def _compute_progress_uncertainty(
    entropies: Sequence[Optional[float]],
    per_rep_scores: Sequence[Any],
    fallback_score: float,
) -> dict[str, Any]:
    """Build a `score_uncertainty` dict from progress-tag entropies and repeat
    scores, preserving mean token entropy across repeats when present."""
    valid_ents = [float(e) for e in entropies if e is not None]
    unc = score_uncertainty(
        per_rep_scores=per_rep_scores,
        fallback_score=fallback_score,
    )
    if valid_ents:
        mean_ent = float(sum(valid_ents) / len(valid_ents))
        unc["entropy"] = mean_ent
        parts = [mean_ent]
        # Only count repeat_std when >= 2 repeats produced valid scores.
        col = ([row[-1] for row in per_rep_scores if row]
               if per_rep_scores and isinstance(per_rep_scores[0], (list, tuple))
               else list(per_rep_scores))
        if unc["repeat_std"] is not None and sum(1 for v in col if v is not None) >= 2:
            parts.append(min(1.0, 2.0 * unc["repeat_std"]))
        unc["uncertainty"] = _noisy_or(parts)
    return unc


def track(
    problem: str,
    steps: Sequence[str],
    *,
    images: Any = None,
    checkpoint_steps: Optional[Sequence[int]] = None,
    n_evaluations: int = 1,
    max_workers: Optional[int] = None,
    model: str = DEFAULT_MODEL,
    client: Any = None,
    calibrator: Any = None,
    abstain_threshold: Optional[float] = None,
) -> ProgressResult:
    """Score an agent trajectory's progress after each step.

    One verifier call scores every checkpoint (repeated `n_evaluations`
    times and averaged), so cost is O(K) calls regardless of trajectory
    length.

    Args:
        problem: the task instruction shown to the verifier.
        steps: the agent's steps, one string per step (action + observed
            output).
        images: task-context image(s) attached to every scoring call — one
            image or a list; each a file path, http(s) URL, or raw bytes.
            For per-step frames use `ProgressTracker` instead.
        checkpoint_steps: 1-indexed step numbers to score. Defaults to the
            interior steps ``2 .. T-1`` (every step for trajectories with
            fewer than 3 steps).
        n_evaluations: independent repeats K; the curve is their mean.
        max_workers: concurrency for the K repeats.
        model: verifier model name.
        client: a pre-built ``openai`` or ``google-genai`` client (optional).

    Returns:
        A `ProgressResult` — ``.steps``, ``.scores`` (the progress curve in
        [0, 1]), ``.per_rep_scores``, ``.final``.
    """
    t = len(steps)
    if t == 0:
        raise ValueError("need at least one step")
    if checkpoint_steps is None:
        checkpoint_steps = list(range(2, t)) if t > 2 else list(range(1, t + 1))
    else:
        checkpoint_steps = list(checkpoint_steps)
        bad = [k for k in checkpoint_steps if not 1 <= k <= t]
        if bad:
            raise ValueError(f"checkpoint_steps out of range 1..{t}: {bad}")
    if n_evaluations < 1:
        raise ValueError("n_evaluations must be >= 1")
    if max_workers is None:
        max_workers = default_max_workers()
    if client is None:
        client = create_client()

    imgs = as_image_list(images)
    n = len(checkpoint_steps)
    prompt = build_progress_prompt(
        problem, format_steps(steps), t, checkpoint_steps,
        n_images=len(imgs))

    def one_rep(_):
        text, tokens, position_logprobs = call_verifier(client, prompt, model,
                                                        images=imgs)
        rep_scores = extract_progress_scores(text, tokens, position_logprobs, n)
        rep_ents = [
            normalized_shannon_entropy(
                extract_progress_tag_logprobs(tokens, position_logprobs, i),
                granularity=GRANULARITY,
            )
            for i in range(1, n + 1)
        ]
        return rep_scores, rep_ents

    if n_evaluations == 1:
        rep_outputs = [one_rep(0)]
    else:
        with ThreadPoolExecutor(
                max_workers=min(max_workers, n_evaluations)) as executor:
            rep_outputs = list(executor.map(one_rep, range(n_evaluations)))

    per_rep = [r[0] for r in rep_outputs]
    all_ents = [e for r in rep_outputs for e in r[1]]

    scores = []
    for i in range(n):
        vals = [v for rep in per_rep if (v := rep[i]) is not None]
        raw = sum(vals) / len(vals) if vals else 0.5
        if calibrator is not None:
            raw = apply_calibrator(calibrator, raw)
        scores.append(raw)

    unc = _compute_progress_uncertainty(all_ents, per_rep, scores[-1])
    abstain = False
    abstain_reason: Optional[str] = None
    if abstain_threshold is not None and unc["uncertainty"] >= abstain_threshold:
        abstain = True
        abstain_reason = (
            f"uncertainty {unc['uncertainty']:.3f} >= abstain_threshold "
            f"{abstain_threshold:.3f} (entropy={unc['entropy']}, "
            f"repeat_std={unc['repeat_std']})"
        )
    return ProgressResult(
        list(checkpoint_steps),
        scores,
        per_rep,
        uncertainty=unc,
        abstain=abstain,
        abstain_reason=abstain_reason,
    )


class ProgressTracker:
    """Online progress tracking for a still-running agent.

    Feed steps as the agent produces them; each `update` scores only the
    prefix so far, so the verifier cannot be influenced by future steps.
    Use it to stop hopeless rollouts early or decide when to resample.
    Cost: one verifier call per repeat per update.

    Pass `images` at construction for task-context image(s), and/or per
    step via `update(step, images=...)` (e.g. a camera frame per action).

    Example:
        tracker = llm_verifier.ProgressTracker(problem, n_evaluations=4)
        for step in agent_steps():
            score = tracker.update(step)     # progress in [0, 1] so far
            if tracker.steps[-1] >= 8 and score < 0.05:
                break                        # abandon early
        result = tracker.result()            # same shape as track()'s
    """

    def __init__(
        self,
        problem: str,
        *,
        images: Any = None,
        n_evaluations: int = 1,
        max_workers: Optional[int] = None,
        model: str = DEFAULT_MODEL,
        client: Any = None,
        calibrator: Any = None,
        abstain_threshold: Optional[float] = None,
    ) -> None:
        if n_evaluations < 1:
            raise ValueError("n_evaluations must be >= 1")
        self.problem = problem
        self.n_evaluations = n_evaluations
        self.max_workers = (max_workers if max_workers is not None
                            else default_max_workers())
        self.model = model
        self.client = client if client is not None else create_client()
        self.calibrator = calibrator
        self.abstain_threshold = abstain_threshold
        self.steps: List[int] = []
        self.scores: List[float] = []
        self._step_texts: List[str] = []
        self._per_step_reps: List[List[Optional[float]]] = []
        self._per_step_entropies: List[List[Optional[float]]] = []
        self.uncertainty: Optional[dict[str, Any]] = None
        self.abstain: bool = False
        self.abstain_reason: Optional[str] = None
        # Task-context images plus any per-step images fed via `update`,
        # attached to every scoring call in order.
        self._images: List[Any] = as_image_list(images)

    def update(self, step: str, images: Any = None) -> float:
        """Append the agent's latest step and return the progress score of
        the trajectory so far (mean over `n_evaluations` repeats).

        `images` is attached to this step: the step text gets an
        ``[Image i attached]`` marker and the image stays part of the
        trajectory for all later updates."""
        step = str(step)
        step_imgs = as_image_list(images)
        if step_imgs:
            markers = " ".join(
                f"[Image {len(self._images) + j + 1} attached]"
                for j in range(len(step_imgs)))
            step = f"{step}\n{markers}"
            self._images.extend(step_imgs)
        self._step_texts.append(step)
        k = len(self._step_texts)
        prompt = build_progress_prompt(
            self.problem, format_steps(self._step_texts), k, [k],
            n_images=len(self._images))

        def one_rep(_):
            text, tokens, lps = call_verifier(self.client, prompt, self.model,
                                              images=self._images)
            val = extract_progress_scores(text, tokens, lps, 1)[0]
            ent = normalized_shannon_entropy(
                extract_progress_tag_logprobs(tokens, lps, 1),
                granularity=GRANULARITY,
            )
            return val, ent

        if self.n_evaluations == 1:
            rep_outputs = [one_rep(0)]
        else:
            with ThreadPoolExecutor(
                    max_workers=min(self.max_workers,
                                    self.n_evaluations)) as executor:
                rep_outputs = list(executor.map(one_rep,
                                                range(self.n_evaluations)))

        reps = [r[0] for r in rep_outputs]
        ents = [r[1] for r in rep_outputs]
        vals = [v for v in reps if v is not None]
        score = sum(vals) / len(vals) if vals else 0.5
        if self.calibrator is not None:
            score = apply_calibrator(self.calibrator, score)

        self.steps.append(k)
        self.scores.append(score)
        self._per_step_reps.append(reps)
        self._per_step_entropies.append(ents)

        unc = _compute_progress_uncertainty(ents, reps, score)
        self.uncertainty = unc
        if (self.abstain_threshold is not None
                and unc["uncertainty"] >= self.abstain_threshold):
            self.abstain = True
            self.abstain_reason = (
                f"step {k}: uncertainty {unc['uncertainty']:.3f} >= "
                f"abstain_threshold {self.abstain_threshold:.3f} "
                f"(entropy={unc['entropy']}, repeat_std={unc['repeat_std']})"
            )
        else:
            self.abstain = False
            self.abstain_reason = None
        return score

    def result(self) -> ProgressResult:
        """The curve so far as a `ProgressResult` (same shape as `track`'s:
        `per_rep_scores` rows are repeats, columns are steps)."""
        if not self.steps:
            raise ValueError("no steps tracked yet")
        per_rep = [[self._per_step_reps[i][r]
                    for i in range(len(self.steps))]
                   for r in range(self.n_evaluations)]
        return ProgressResult(
            list(self.steps),
            list(self.scores),
            per_rep,
            uncertainty=self.uncertainty,
            abstain=self.abstain,
            abstain_reason=self.abstain_reason,
        )
