# Harvey LAB — results record

One section per version of `criteria/harvey_lab.md`, each with the prompt the
verifier was given and the result it produced. Reproduce a section by checking
out its commit and running `python scripts/run_harvey_lab.py` (the score cache
makes a rerun free once the scores exist; a fresh run calls the verifier).

Setup common to every section:

- **Traces:** [AbeHou/paralax-harvey-lab-traces](https://huggingface.co/datasets/AbeHou/paralax-harvey-lab-traces)
  — 3 agent models x 100 Harvey LAB tasks x 3 attempts, linked at `data/harvey_lab_trajs/`.
  (The export also holds Gemini 3.7 Flash runs, which are not part of this benchmark.)
- **Success:** an attempt passes a task only if it meets every point of the task's rubric (all-pass).
  The criterion pass rate is the share of rubric points met.
- **Verifier:** `deepseek-flash` (DeepSeek V4.1 Flash, high reasoning effort), best-of-3 selection,
  K=2 evaluations per criterion, pivots=1, seed 0.
- **Prompt:** the verifier sees the framework's pairwise prompt (`build_prompt` in
  `llm_verifier/fine_grained_reward.py`): the Ground Truth Note, the task statement and source
  documents, the two attempts' final submissions, the rating scale, then ONE criterion.

## Version 1 — criteria written from the assignment format, scored once

Three criteria (`responsiveness`, `accuracy`, `thoroughness`) written from what the agent itself
is given and ordinary review practice. They do not describe the benchmark's grader or its rubrics,
and were not selected or reworded by their effect on pass/fail outcomes: the text was fixed before
scoring and every task was scored once.

### Prompt (Ground Truth Note and criteria, verbatim)

> **Ground Truth Note.** This is a professional work-product task, not a coding task. The work product is the set of files the agent left under `submission/` (shown under FINAL SUBMISSION). Judge those files the way the supervising professional who gave the assignment would, against the task statement and the TASK MATERIALS. The agent's closing message and the run notes are its own account of the work: they are not part of the work product, and a claim made there counts only if the submitted files bear it out. Do not reward length, formatting, confident tone or self-reported checks — a longer submission is better only when what it adds is asked for, correct and useful. Verify what a submission says against the materials yourself instead of trusting how it reads.
>
> **Responsiveness to the Assignment** (`responsiveness`). Re-read the task statement and list what it asks for: each deliverable (file, type, name), each question to answer and each section, table or item the work must contain, the addressee and purpose, the side or client the work is written for, and any stated format, scope or length limit. Include instructions about this work that appear in the task materials themselves, such as a supervisor's email or a template to follow. Then check each submission against the list. Score HIGH when every item is delivered in the deliverable where it belongs and in the form requested; score LOW when a deliverable is missing, unfinished, cut off or in the wrong form, when a question is left unanswered or answered only in part, or when the work is written for the wrong reader or the wrong side. Ignore whether the content is correct and how deep the analysis goes — other criteria cover those.
>
> **Accuracy and Grounding** (`accuracy`). Check what each submission states against the TASK MATERIALS. Take its facts, names, dates, figures, defined terms, quotations and document or clause references and look them up; redo its calculations; check that each conclusion follows from the facts it cites and that the submission does not contradict itself. Statements of law or practice that go beyond the materials should be correct as far as you can tell and should not be passed off as coming from the record. Score HIGH when the statements you check hold up; score LOW for misread or misquoted documents, wrong figures or dates, arithmetic errors, invented facts, sources or authorities, and conclusions the cited facts do not support. Weigh an error by how much the reader would rely on the point. Ignore omissions and how much ground the submission covers — judge only whether what it does say is right.
>
> **Thoroughness of the Analysis** (`thoroughness`). Read the TASK MATERIALS and work out what a careful professional doing this assignment would need to notice and deal with: the issues, risks, inconsistencies, deadlines, obligations and open questions the documents raise that bear on what was asked. Then check how each submission handles them. Score HIGH when it identifies those matters and takes each far enough for the reader to act — what the issue is and where it arises, why it matters in this situation, and what should be done about it. Score LOW when material matters in the documents are missed, or are flagged without analysis, or the analysis is generic text that would fit any matter. Do not count volume: extra points that do not bear on the assignment add nothing. Ignore formatting and factual slips, which other criteria cover.

### All-pass rate

| Agent model | Pass@1 | LLM-as-a-Verifier | Oracle | Swing tasks picked right |
|---|---|---|---|---|
| DeepSeek V4 Flash | 28.7% | 31.0% | 42.0% | 16 of 27 |
| GLM 5.3 | 25.3% | 30.0% | 40.0% | 16 of 26 |
| Gemini 3.8 Flash | 21.0% | 29.0% | 35.0% | 21 of 27 |
| **Pooled** | **25.0%** | **30.0%** | **39.0%** | **53 of 80** |

"Swing tasks" are the task sets where some but not all of the three attempts pass; only they can
change the all-pass rate. Picking at random would get about 38 of the 80 right; always picking
the longest submission gets 40 of 80.

### Criterion pass rate

Only the swing tasks were scored with these criteria, so every other task counts at the average
of its three attempts. The 183 task sets where no attempt passes hold most of this metric's
headroom and can be scored with `--score-no-pass`.

| Agent model | Pass@1 | LLM-as-a-Verifier | Oracle | Tasks chosen by the verifier |
|---|---|---|---|---|
| DeepSeek V4 Flash | 88.03% | 88.01% | 91.95% | 27 of 100 |
| GLM 5.3 | 89.08% | 89.46% | 93.67% | 26 of 100 |
| Gemini 3.8 Flash | 90.94% | 90.85% | 94.72% | 27 of 100 |
| **Pooled** | **89.35%** | **89.44%** | **93.44%** | **80 of 300** |

### Notes

- Ring only (pivots=0) picks 53 of 80; K=1 picks 53. A single criterion picks 43
  (`responsiveness`), 49 (`accuracy`) or 47 (`thoroughness`).
- The verifier ranks the passing attempt above a failing one in 65% of 160 pass-vs-fail pairs.
- Its pick is the longest of the three submissions on 36 of 80 swing tasks (33% expected by chance).
- 1,920 scored comparisons, about 16k reasoning tokens each.
