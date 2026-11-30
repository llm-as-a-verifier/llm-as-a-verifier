# Harvey LAB — Verifier Criteria

<!-- Harvey LAB (Legal Agent Benchmark, https://github.com/harveyai/harvey-labs)
     gives an agent an assignment and a folder of source documents and grades
     the files it leaves under submission/. The loader
     (llm_verifier/harvey_lab.py) shows the verifier the task statement, the
     task's source documents, and each attempt's reconstructed final
     submission.

     These criteria use only what the agent itself is given — the assignment
     and the materials — and ordinary review practice for professional work
     product: does it do what was asked, is what it says right, is the
     analysis thorough. They say nothing about how the benchmark's grader
     works or what its rubrics contain, and they were not selected or worded
     by their effect on pass/fail outcomes: the text was fixed before any
     attempt was scored with it and has not been revised since.

     (An earlier draft was tuned against rubric outcomes on about a third
     of the tasks and described the grader to the verifier. It was replaced
     by this file.)

     Traces: huggingface.co/datasets/AbeHou/paralax-harvey-lab-traces,
     downloaded to (or linked at) data/harvey_lab_trajs/.                  -->

## Ground Truth Note

**IMPORTANT:** This is a professional work-product task, not a coding task. The work product is the set of files the agent left under `submission/` (shown under FINAL SUBMISSION). Judge those files the way the supervising professional who gave the assignment would, against the task statement and the TASK MATERIALS. The agent's closing message and the run notes are its own account of the work: they are not part of the work product, and a claim made there counts only if the submitted files bear it out. Do not reward length, formatting, confident tone or self-reported checks — a longer submission is better only when what it adds is asked for, correct and useful. Verify what a submission says against the materials yourself instead of trusting how it reads.

## Criteria

### Responsiveness to the Assignment {#responsiveness}

Re-read the task statement and list what it asks for: each deliverable (file, type, name), each question to answer and each section, table or item the work must contain, the addressee and purpose, the side or client the work is written for, and any stated format, scope or length limit. Include instructions about this work that appear in the task materials themselves, such as a supervisor's email or a template to follow. Then check each submission against the list. Score HIGH when every item is delivered in the deliverable where it belongs and in the form requested; score LOW when a deliverable is missing, unfinished, cut off or in the wrong form, when a question is left unanswered or answered only in part, or when the work is written for the wrong reader or the wrong side. Ignore whether the content is correct and how deep the analysis goes — other criteria cover those.

### Accuracy and Grounding {#accuracy}

Check what each submission states against the TASK MATERIALS. Take its facts, names, dates, figures, defined terms, quotations and document or clause references and look them up; redo its calculations; check that each conclusion follows from the facts it cites and that the submission does not contradict itself. Statements of law or practice that go beyond the materials should be correct as far as you can tell and should not be passed off as coming from the record. Score HIGH when the statements you check hold up; score LOW for misread or misquoted documents, wrong figures or dates, arithmetic errors, invented facts, sources or authorities, and conclusions the cited facts do not support. Weigh an error by how much the reader would rely on the point. Ignore omissions and how much ground the submission covers — judge only whether what it does say is right.

### Thoroughness of the Analysis {#thoroughness}

Read the TASK MATERIALS and work out what a careful professional doing this assignment would need to notice and deal with: the issues, risks, inconsistencies, deadlines, obligations and open questions the documents raise that bear on what was asked. Then check how each submission handles them. Score HIGH when it identifies those matters and takes each far enough for the reader to act — what the issue is and where it arises, why it matters in this situation, and what should be done about it. Score LOW when material matters in the documents are missed, or are flagged without analysis, or the analysis is generic text that would fit any matter. Do not count volume: extra points that do not bear on the assignment add nothing. Ignore formatting and factual slips, which other criteria cover.
