"""
Harvey LAB (Legal Agent Benchmark) loader.

Reads the Paralax Harvey LAB trace export (one parquet file per agent model,
one row per attempt) and turns each attempt into a verifier-ready trial.

A raw attempt is a 100k-token event log, most of it the agent paging through
the task's source documents. Harvey LAB grades only the files the agent left
under ``submission/``, so the loader rebuilds exactly that:

  * ``problem`` — the task statement plus the task's source documents,
    stitched back together from the pages the agents read. It is identical
    for every attempt at a task, so it is sent once per comparison and forms
    a prompt prefix shared by all of a task's comparisons.
  * ``trace`` — the final content of every file under ``submission/``,
    rebuilt by replaying the attempt's successful write / edit / build tool
    calls, followed by a short account of the run (which sources were read,
    the last validation result, harness notices) and the closing message.

The verifier never sees the rubric or the grade; ``reward`` is the held-out
all-pass label used only to score selection.
"""

import glob as globmod
import json
import os
import posixpath
import re
import shlex

# Size guards (characters). Deliverables and sources are legal documents, so
# they are kept whole wherever possible; the caps only bound pathological runs.
MAX_DELIVERABLE_CHARS = 150_000
MAX_SOURCE_CHARS = 700_000
MAX_CLOSING_CHARS = 4_000

_RC = re.compile(r"<returncode>(-?\d+)</returncode>")
_PAGE = re.compile(r"CAFL_READ_PAGE (\{.*?\})\n", re.S)
_CAFL = re.compile(r"^python3? -m cafl\.tools\.documents\s+(\S+)\s*(.*)$", re.S)
# Sections the run harness appended to the benchmark's own task statement.
_HARNESS_SECTIONS = ("\nRequired workflow for task type",
                     "\nRequired artifact workflow:",
                     "\nProposal diversity lens:")


def _norm(path):
    return posixpath.normpath(str(path).strip()) if path else ""


def _args(call):
    try:
        args = json.loads(call.get("tool_arguments_json") or "{}")
    except (json.JSONDecodeError, TypeError):
        return {}
    return args if isinstance(args, dict) else {}


def _ok(result):
    """True when a tool result reports success (exit code 0, not blocked)."""
    text = (result or {}).get("content") or ""
    m = _RC.search(text)
    return bool(m) and m.group(1) == "0" and "Command blocked" not in text[:400]


def _result_json(result):
    """The JSON object a document tool printed, or None."""
    text = (result or {}).get("content") or ""
    start, end = text.find("<output>"), text.rfind("</output>")
    if start < 0 or end < 0:
        return None
    try:
        payload = json.loads(text[start + 8:end])
    except (json.JSONDecodeError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _steps(events):
    """Yield ("call", call_event, result_event) for every tool call paired
    with its result, and ("msg", event, None) for everything else, in order.
    The log stores each batch as K calls followed by their K results."""
    i, n = 0, len(events)
    while i < n:
        if events[i]["role"] != "tool_call":
            yield "msg", events[i], None
            i += 1
            continue
        j = i
        while j < n and events[j]["role"] == "tool_call":
            j += 1
        k = j - i
        for a in range(k):
            res = events[j + a] if j + a < n else None
            if res is not None and res["role"] != "tool":
                res = None
            yield "call", events[i + a], res
        i = j
        while i < n and i < j + k and events[i]["role"] == "tool":
            i += 1


# ---------------------------------------------------------------------------
# Rendering of the JSON specs the document tools consume
# ---------------------------------------------------------------------------

def _cell(v):
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)


def _render_blocks(blocks):
    out = []
    for b in blocks:
        if not isinstance(b, dict):
            out.append(_cell(b))
            continue
        kind = b.get("type")
        if kind == "heading":
            out.append("#" * int(b.get("level") or 1) + " " + _cell(b.get("text", "")))
        elif kind == "table":
            head = b.get("headers") or b.get("columns") or b.get("header")
            if isinstance(head, list) and head:
                out.append(" | ".join(_cell(c) for c in head))
            for row in b.get("rows") or []:
                out.append(" | ".join(_cell(c) for c in row)
                           if isinstance(row, list) else _cell(row))
        elif kind in ("bullet", "numbered", "bullets", "list"):
            items = b.get("items")
            if not isinstance(items, list):
                items = [b.get("text", "")]
            out.extend("- " + _cell(it) for it in items)
        elif "text" in b and len(b) <= 3:
            out.append(_cell(b["text"]))
        else:
            out.append(json.dumps(b, ensure_ascii=False))
    return "\n".join(out)


def _render_sheets(sheets):
    out = []
    for s in sheets:
        if not isinstance(s, dict):
            out.append(_cell(s))
            continue
        out.append(f"== Sheet: {s.get('name', '')} ==")
        for row in s.get("rows") or []:
            out.append(" | ".join(_cell(c) for c in row)
                       if isinstance(row, list) else _cell(row))
        extra = {k: v for k, v in s.items() if k not in ("name", "rows")}
        if extra:
            out.append("(sheet options: "
                       + json.dumps(extra, ensure_ascii=False)[:2000] + ")")
    return "\n".join(out)


def _render_spec(text):
    """Readable form of a document-tool input: markdown/plain text passes
    through; JSON block / sheet / replacement / comment specs are flattened
    so the verifier reads prose instead of escaped JSON."""
    stripped = text.lstrip()
    if not stripped or stripped[0] not in "[{":
        return text
    try:
        spec = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return text
    try:
        return _flatten_spec(spec)
    except (TypeError, ValueError, AttributeError):
        # An unexpected spec shape: fall back to the JSON itself.
        return json.dumps(spec, ensure_ascii=False)


def _flatten_spec(spec):
    if isinstance(spec, dict):
        if isinstance(spec.get("blocks"), list):
            return _render_blocks(spec["blocks"])
        if isinstance(spec.get("sheets"), list):
            return _render_sheets(spec["sheets"])
        if isinstance(spec.get("replacements"), dict):
            return "\n".join(
                f"- replace: {_cell(old)}\n  with:    {_cell(new)}"
                for old, new in spec["replacements"].items())
    if isinstance(spec, list) and spec and all(isinstance(x, dict) for x in spec):
        if any("comment" in x or "anchor_text" in x for x in spec):
            return "\n".join(
                f"- comment on \"{_cell(x.get('anchor_text') or x.get('anchor') or '')}\": "
                f"{_cell(x.get('comment') or x.get('text') or '')}"
                for x in spec)
        if any("type" in x for x in spec):
            return _render_blocks(spec)
    return json.dumps(spec, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Workspace replay: rebuild the final content of submission/ from tool calls
# ---------------------------------------------------------------------------

class _Workspace:
    """Replays an attempt's successful file operations.

    ``text`` holds the text files the agent wrote (markdown drafts, JSON
    specs). ``docs`` holds built documents as provenance records
    ``{"how", "body", "base"}`` — what produced the file, the content that
    went in, and the document it was derived from (if any)."""

    def __init__(self):
        self.text = {}
        self.docs = {}
        self.validation = {}    # path -> (step, summary)
        self.built_at = {}      # path -> step of the last successful write
        self.unreplayed = 0     # successful edits we could not reproduce

    # -- text files --------------------------------------------------------
    def _snapshot(self, ref):
        """Content of a tool input given as a path or as inline JSON."""
        ref = str(ref)
        if ref.lstrip()[:1] in "[{":
            return "inline", _render_spec(ref)
        path = _norm(ref)
        if path in self.text:
            return path, _render_spec(self.text[path])
        return path, f"[content of {path} was not captured in the log]"

    def _resolve(self, path):
        """Provenance record for an existing file used as a tool input."""
        path = _norm(path)
        if path in self.docs:
            return self.docs[path]
        if path in self.text:
            return {"how": f"text file {path}", "body": self.text[path],
                    "base": None}
        if path.startswith("task_files/"):
            return {"how": f"the task's source document {path} "
                           "(see the task materials)", "body": "", "base": None}
        return {"how": f"{path} (content not captured in the log)",
                "body": "", "base": None}

    def _put(self, path, step, how, body="", base=None):
        path = _norm(path)
        if not path:
            return
        self.docs[path] = {"how": how, "body": body, "base": base}
        self.text.pop(path, None)
        self.built_at[path] = step

    # -- one tool call -----------------------------------------------------
    def apply(self, name, args, step, result):
        if name == "validate_document":
            self._record_validation(args, step, result)
            return
        if not _ok(result):
            return
        if name == "bash":
            self._apply_bash(args.get("command") or "", step, result)
        elif name == "write_text" and args.get("path"):
            path = _norm(args["path"])
            self.text[path] = str(args.get("content") or "")
            self.docs.pop(path, None)
            self.built_at[path] = step
        elif name == "append_text" and args.get("path"):
            path = _norm(args["path"])
            self.text[path] = self.text.get(path, "") + str(args.get("content") or "")
            self.docs.pop(path, None)
            self.built_at[path] = step
        elif name == "replace_text" and args.get("path"):
            self._replace_text(args, step)
        elif name == "copy_file":
            self._copy(args.get("source"), args.get("destination"), step)
        elif name == "write_docx":
            self._build(args, step, "write_docx")
        elif name == "write_xlsx":
            self._build({"content_file": args.get("spec_file"),
                         "output": args.get("output")}, step, "write_xlsx")
        elif name == "replace_docx":
            self._derive(args.get("source"), args.get("replacements_file"),
                         args.get("output"), step, "replace_docx",
                         "text replacements applied", result)
        elif name == "comment_docx":
            self._derive(args.get("source"), args.get("comments_file"),
                         args.get("output"), step, "comment_docx",
                         "Word comments added", result)
        elif name == "counter_redline_docx":
            who = args.get("author") or "the agent"
            self._derive(args.get("incoming"), args.get("decisions_file"),
                         args.get("output"), step, "counter_redline_docx",
                         f"tracked changes made by {who}", result)
        elif name == "redline_docx":
            self._redline(args.get("original"), args.get("revised"),
                          args.get("output"), step)

    def _record_validation(self, args, step, result):
        path = _norm(args.get("path"))
        text = (result or {}).get("content") or ""
        if '"valid": true' in text:
            summary = "valid"
        elif '"valid": false' in text:
            m = re.search(r'"errors":\s*(\[.*?\])', text, re.S)
            summary = "INVALID " + (m.group(1) if m else "")[:300]
        else:
            summary = "check did not run: " + " ".join(text.split())[:200]
        self.validation[path] = (step, summary)

    def _replace_text(self, args, step):
        path = _norm(args["path"])
        old, new = str(args.get("old") or ""), str(args.get("new") or "")
        cur = self.text.get(path)
        if cur is None or not old or old not in cur:
            self.unreplayed += 1
            return
        self.text[path] = (cur.replace(old, new) if args.get("replace_all")
                           else cur.replace(old, new, 1))
        self.built_at[path] = step

    def _copy(self, src, dst, step):
        src, dst = _norm(src), _norm(dst)
        if not src or not dst:
            return
        if src in self.text:
            self.text[dst] = self.text[src]
            self.docs.pop(dst, None)
        else:
            self.docs[dst] = self._resolve(src)
            self.text.pop(dst, None)
        self.built_at[dst] = step

    def _build(self, args, step, tool):
        out = args.get("output")
        if not out:
            return
        if args.get("content") and not (args.get("content_files")
                                        or args.get("content_file")):
            parts = [("inline content", _render_spec(str(args["content"])))]
        else:
            refs = args.get("content_files") or args.get("content_file") or []
            if isinstance(refs, str):
                refs = [refs]
            parts = [self._snapshot(r) for r in refs]
        how = f"built by {tool} from " + ", ".join(p for p, _ in parts)
        self._put(out, step, how, "\n\n".join(body for _, body in parts))

    def _derive(self, source, delta_ref, out, step, tool, label, result=None):
        if not out or not source:
            return
        _, delta = self._snapshot(delta_ref) if delta_ref else ("", "")
        # The tool reports what it actually applied; a requested change whose
        # anchor text was not found is absent from the file.
        info = _result_json(result) or {}
        asked, added = info.get("comments_requested"), info.get("comments_added")
        if isinstance(asked, int) and isinstance(added, int) and added < asked:
            label += (f" — the tool inserted only {added} of the {asked} "
                      "comments listed below; the others are NOT in the file "
                      "(their anchor text was not found)")
        applied = info.get("replacements")
        if isinstance(applied, dict):
            skipped = [old for old, n in applied.items() if not n]
            if skipped:
                delta += ("\n[NOT APPLIED — the text to replace was not found, "
                          "so these changes are absent from the file:]\n"
                          + "\n".join("- " + " ".join(str(old).split())[:300]
                                      for old in skipped))
        if isinstance(info.get("revisions"), int):
            label += f" ({info['revisions']} tracked revisions in the file)"
        self._put(out, step, f"{tool}: {label}", delta,
                  base=self._resolve(source))

    def _redline(self, original, revised, out, step):
        if not out or not revised:
            return
        self._put(out, step,
                  f"redline_docx: tracked-changes comparison showing how the "
                  f"revised text below differs from {_norm(original)}",
                  base=self._resolve(revised))

    def _apply_bash(self, command, step, result=None):
        command = command.strip()
        if any(op in command for op in ("|", ">", "&&", ";", "`", "$(")):
            return
        try:
            m = _CAFL.match(command)
            argv = shlex.split(m.group(2)) if m else shlex.split(command)
        except ValueError:
            return
        if not m:
            if argv[:1] == ["cp"] and len(argv) == 3:
                self._copy(argv[1], argv[2], step)
            return
        cmd = m.group(1)
        opts, pos, it = {}, [], iter(argv)
        for tok in it:
            if tok in ("--author", "--date"):
                opts[tok[2:]] = next(it, "")
            elif tok.startswith("--"):
                if tok in ("--help", "-h"):
                    return
            else:
                pos.append(tok)
        if cmd in ("build-docx", "build-xlsx", "build-pptx") and len(pos) == 2:
            self._build({"content_file": pos[0], "output": pos[1]}, step, cmd)
        elif cmd in ("write-xlsx", "write-docx") and len(pos) == 2:
            self._build({"content_file": pos[1], "output": pos[0]}, step, cmd)
        elif cmd == "replace-docx" and len(pos) == 3:
            self._derive(pos[0], pos[1], pos[2], step, cmd,
                         "text replacements applied", result)
        elif cmd == "comment-docx" and len(pos) == 3:
            self._derive(pos[0], pos[1], pos[2], step, cmd,
                         "Word comments added", result)
        elif cmd == "counter-redline-docx" and len(pos) == 3:
            who = opts.get("author") or "the agent"
            self._derive(pos[0], pos[1], pos[2], step, cmd,
                         f"tracked changes made by {who}", result)
        elif cmd in ("patch-xlsx", "patch-pptx") and len(pos) == 3:
            self._derive(pos[0], pos[1], pos[2], step, cmd, "cells patched",
                         result)
        elif cmd == "redline-docx" and len(pos) == 3:
            self._redline(pos[0], pos[1], pos[2], step)
        elif cmd in ("accept-docx", "reject-docx") and len(pos) == 2:
            verb = "accepted" if cmd == "accept-docx" else "rejected"
            self._put(pos[1], step, f"{cmd}: all tracked changes {verb}",
                      base=self._resolve(pos[0]))
        elif cmd == "recalculate-xlsx" and len(pos) == 2 and pos[0] != pos[1]:
            self._copy(pos[0], pos[1], step)


def _render_doc(doc, depth=0):
    """Flatten a provenance record: the base document first, then each
    layer applied on top of it."""
    if depth > 40:
        return "[... earlier history omitted ...]"
    parts = []
    if doc.get("base") is not None:
        parts.append(_render_doc(doc["base"], depth + 1))
    parts.append(f"[{doc['how']}]")
    if doc.get("body"):
        parts.append(doc["body"])
    return "\n".join(parts)


def _clip(text, limit):
    if len(text) <= limit:
        return text
    head, tail = int(limit * 0.7), int(limit * 0.3)
    return (text[:head]
            + f"\n[... {len(text) - head - tail:,} characters omitted ...]\n"
            + text[-tail:])


# ---------------------------------------------------------------------------
# Source documents: stitched from the pages agents read with read_document
# ---------------------------------------------------------------------------

def _collect_pages(events, store):
    """Add every task_files page seen in `events` to `store`
    (path -> {"total", "pages": {(start, end): text}})."""
    for e in events:
        if e["role"] != "tool":
            continue
        text = e.get("content") or ""
        m = _PAGE.search(text)
        if not m:
            continue
        try:
            head = json.loads(m.group(1))
            path, start, end = _norm(head["path"]), head["start"], head["end"]
            total = head["total_chars"]
        except (json.JSONDecodeError, KeyError, TypeError):
            continue
        if not path.startswith("task_files/"):
            continue
        body = text[m.end():]
        if "<output_head>" in text[:m.start()]:
            # Output was cut: only the head of the page is contiguous.
            cut = body.find("</output_head>")
            body = body[:cut] if cut >= 0 else ""
            end = min(end, start + len(body))
        else:
            cut = body.rfind("</output>")
            body = (body[:cut] if cut >= 0 else body).rstrip("\n")
        if not body or end <= start:
            continue
        doc = store.setdefault(path, {"total": total, "pages": {}})
        doc["total"] = max(doc["total"], total)
        key = (start, end)
        if len(body) > len(doc["pages"].get(key, "")):
            doc["pages"][key] = body


def _stitch(doc):
    """Join a document's pages in offset order. Redaction shifts lengths
    slightly, so overlapping pages are sliced proportionally."""
    total, pages = doc["total"], doc["pages"]
    out, pos = [], 0
    while pos < total:
        covering = [k for k in pages if k[0] <= pos < k[1]]
        if not covering:
            nxt = min((k[0] for k in pages if k[0] > pos), default=total)
            out.append(f"\n[... {nxt - pos:,} characters of this document "
                       "were not captured ...]\n")
            pos = nxt
            continue
        start, end = max(covering, key=lambda k: (k[0] == pos, k[1]))
        text = pages[(start, end)]
        if start < pos:
            text = text[int((pos - start) * len(text) / (end - start)):]
        out.append(text)
        pos = end
    return "".join(out)


def _render_sources(store):
    if not store:
        return "(no source documents were captured)"
    docs = {path: _stitch(doc) for path, doc in sorted(store.items())}
    size = sum(len(t) for t in docs.values())
    if size > MAX_SOURCE_CHARS:
        scale = MAX_SOURCE_CHARS / size
        docs = {p: _clip(t, max(4000, int(len(t) * scale)))
                for p, t in docs.items()}
    return "\n\n".join(f"--- {path} ---\n{text}" for path, text in docs.items())


# ---------------------------------------------------------------------------
# One attempt -> trace
# ---------------------------------------------------------------------------

def _task_statement(question):
    """The benchmark's own task statement, without the workflow / diversity
    instructions the run harness appended (those differ per attempt)."""
    cut = min((i for i in (question.find(s) for s in _HARNESS_SECTIONS)
               if i >= 0), default=len(question))
    return question[:cut].strip()


def format_trace(row, source_paths=()):
    """Verifier view of one attempt: final submission files, a short account
    of the run, and the agent's closing message."""
    ws = _Workspace()
    read = {}            # source path -> chars paged through read_document
    touched = set()      # source paths referenced by any tool call
    notices = []
    last_message = ""
    step = 0
    for kind, event, result in _steps(row["events"]):
        step = event.get("index", step)
        if kind == "msg":
            content = (event.get("content") or "").strip()
            if event["role"] == "assistant" and content:
                last_message = content
            elif event["role"] in ("user", "exit") and content:
                notices.append((step, " ".join(content.split())[:260]))
            continue
        name, args = event.get("tool_name") or "", _args(event)
        blob = event.get("tool_arguments_json") or ""
        for path in source_paths:
            if path in blob:
                touched.add(path)
        if name == "read_document" and result is not None:
            m = _PAGE.search(result.get("content") or "")
            if m:
                try:
                    head = json.loads(m.group(1))
                    p = _norm(head["path"])
                    read.setdefault(p, [0, head["total_chars"]])
                    read[p][0] = max(read[p][0], head["end"])
                except (json.JSONDecodeError, KeyError, TypeError):
                    pass
        ws.apply(name, args, step, result)

    parts = ["=== FINAL SUBMISSION ===",
             "(Each file under submission/ as the agent left it, rebuilt from "
             "its last successful write. This is the work product that gets "
             "graded.)", ""]
    submitted = sorted(p for p in set(ws.docs) | set(ws.text)
                       if p.startswith("submission/"))
    if not submitted:
        parts.append("(nothing was ever successfully written under submission/)")
    for path in submitted:
        doc = ws.docs.get(path) or {"how": "written as a text file",
                                    "body": ws.text[path], "base": None}
        parts.append(f"--- {path} ---")
        parts.append(_clip(_render_doc(doc), MAX_DELIVERABLE_CHARS))
        parts.append("")

    parts.append("=== HOW THE RUN WENT ===")
    if source_paths:
        full, partial, unopened = [], [], []
        for path in source_paths:
            name = path.split("/", 1)[-1]
            seen, total = read.get(path, [0, 0])
            if total and seen >= total:
                full.append(name)
            elif seen or path in touched:
                partial.append(f"{name} ({100 * seen // total}% paged)"
                               if total else name)
            else:
                unopened.append(name)
        parts.append(f"Source documents read to the end: {len(full)} of "
                     f"{len(source_paths)}.")
        if partial:
            parts.append("Opened but not paged to the end: " + "; ".join(partial))
        if unopened:
            parts.append("Never opened: " + "; ".join(unopened))
    for path in submitted:
        built = ws.built_at.get(path, 0)
        if path in ws.validation:
            vstep, summary = ws.validation[path]
            when = ("after the last write" if vstep >= built
                    else "BEFORE the last write — final version unchecked")
            parts.append(f"validate_document {path}: {summary} ({when})")
        else:
            parts.append(f"validate_document {path}: never run")
    if notices:
        parts.append("Harness notices during the run:")
        parts.extend(f"- step {s}: {text}" for s, text in notices[-8:])
    parts += ["", "=== AGENT'S CLOSING MESSAGE (its own account, unverified) ===",
              _clip(last_message, MAX_CLOSING_CHARS) or "(none)"]
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

def load_harvey(data, root):
    """Load one agent model's attempts.

    `data`: ``{"traces_dir": <export dir>, "model": <parquet stem>}``.
    Source documents are stitched from every model's reads of the same task,
    so the task context does not depend on how thoroughly one attempt
    happened to read."""
    try:
        import pyarrow.parquet as pq
    except ImportError as e:
        raise ImportError(
            "the Harvey LAB loader reads parquet traces: pip install pyarrow"
        ) from e

    traces_dir = data["traces_dir"]
    if not os.path.isabs(traces_dir):
        traces_dir = os.path.join(root, traces_dir)
    files = sorted(globmod.glob(os.path.join(traces_dir, "data", "*.parquet")))
    if not files:
        raise FileNotFoundError(
            f"no parquet traces under {traces_dir}/data — download "
            "AbeHou/paralax-harvey-lab-traces there (see criteria/harvey_lab.md)")

    sources = {}     # task_id -> page store
    rows = []
    for path in files:
        mine = os.path.splitext(os.path.basename(path))[0] == data["model"]
        columns = ["task_id", "events"] + (
            ["attempt", "question", "all_pass", "trace_id",
             "criteria_passed", "criteria_total"] if mine else [])
        table = pq.read_table(path, columns=columns)
        for batch in table.to_batches(max_chunksize=8):
            for row in batch.to_pylist():
                _collect_pages(row["events"],
                               sources.setdefault(row["task_id"], {}))
                if mine:
                    rows.append(row)
    if not rows:
        raise FileNotFoundError(
            f"no traces for model {data['model']!r} in {traces_dir}/data")

    tasks = {}
    rendered = {}
    for row in sorted(rows, key=lambda r: (r["task_id"], r["attempt"])):
        task_id = row["task_id"]
        store = sources.get(task_id, {})
        if task_id not in rendered:
            rendered[task_id] = _render_sources(store)
        problem = (f"{_task_statement(row['question'])}\n\n"
                   "=== TASK MATERIALS (the source documents under "
                   "task_files/) ===\n\n" + rendered[task_id])
        tasks.setdefault(task_id, []).append({
            "trial_name": row["trace_id"],
            "reward": 1 if row["all_pass"] else 0,
            # rubric points met / in the rubric (the criterion pass rate)
            "criteria_passed": row["criteria_passed"],
            "criteria_total": row["criteria_total"],
            "problem": problem,
            "trace": format_trace(row, sorted(store)),
        })
    n_runs = max(len(v) for v in tasks.values())
    return tasks, n_runs
