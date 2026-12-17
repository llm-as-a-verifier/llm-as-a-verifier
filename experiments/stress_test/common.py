"""Shared utilities for the 4-part Pitfall & Stress-Test Study.

Supports both:
- Live API mode (automatically used when `.env` or env provides an API key,
  with deterministic SHA-256 disk response caching under `cache/`).
- `--synthetic` mode (realistic calibrated/overconfident 20-token logprob
  distributions simulating slot bias, verbosity inflation, hindsight leakage,
  and repeat variance).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from llm_verifier.fine_grained_reward import create_client, load_dotenv

STRESS_DIR = Path(__file__).resolve().parent
REPO_ROOT = STRESS_DIR.parent.parent
FIGURES_DIR = STRESS_DIR / "figures"
RESULTS_DIR = STRESS_DIR / "results"
CACHE_DIR = STRESS_DIR / "cache"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Colorblind-safe academic palette (Okabe-Ito inspired)
PALETTE = {
    "blue": "#1f77b4",
    "red": "#d62728",
    "green": "#2ca02c",
    "orange": "#e67e22",
    "purple": "#7f3c8d",
    "gray": "#5f6a6a",
    "teal": "#11a579",
}


def setup_academic_style() -> None:
    """Configure clean white-background publication-grade matplotlib defaults."""
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#cccccc",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "grid.alpha": 0.45,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#dddddd",
        "legend.fontsize": 9,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
    })


def has_live_api_key() -> bool:
    """Check whether any supported verifier API key is configured."""
    load_dotenv(str(REPO_ROOT))
    load_dotenv(str(REPO_ROOT.parent))
    return any(
        bool(os.environ.get(k, "").strip())
        for k in ("OPENAI_BASE_URL", "DEEPSEEK_API_KEY", "VERTEX_API_KEY")
    )


def save_json(name: str, payload: dict[str, Any]) -> Path:
    out_path = RESULTS_DIR / name
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return out_path


class CachedLiveClient:
    """Transparent SHA-256 disk cache wrapper around either an OpenAI-compatible
    client (`.chat.completions.create`) or a `google-genai` client
    (`.models.generate_content`)."""

    def __init__(self, inner: Any, cache_file: Path) -> None:
        self._inner = inner
        self._cache_file = cache_file
        self._cache: dict[str, Any] = {}
        if cache_file.exists():
            with open(cache_file, "r", encoding="utf-8") as f:
                self._cache = json.load(f)

        if hasattr(inner, "chat"):
            self._llm_verifier_model = getattr(inner, "_llm_verifier_model", None)
            self._llm_verifier_deepseek = getattr(inner, "_llm_verifier_deepseek", False)
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=self._create_openai)
            )
        else:
            self.models = SimpleNamespace(
                generate_content=self._generate_content_gemini
            )

    def _save(self) -> None:
        with open(self._cache_file, "w", encoding="utf-8") as f:
            json.dump(self._cache, f)

    def _create_openai(self, **kwargs: Any) -> Any:
        model = str(kwargs.get("model", ""))
        messages = kwargs.get("messages", [])
        key = hashlib.sha256(
            json.dumps({"backend": "openai", "model": model, "messages": messages},
                       sort_keys=True).encode("utf-8")
        ).hexdigest()
        if key in self._cache:
            rec = self._cache[key]
            return _build_openai_response(rec["text"], rec["token_logprobs"])

        resp = self._inner.chat.completions.create(**kwargs)
        choice = resp.choices[0]
        text = choice.message.content or ""
        token_lps: list[tuple[str, list[tuple[str, float]]]] = []
        if choice.logprobs and choice.logprobs.content:
            for pos in choice.logprobs.content:
                alts = [(a.token, float(a.logprob)) for a in (pos.top_logprobs or [])]
                if not alts:
                    alts = [(pos.token, float(pos.logprob))]
                token_lps.append((pos.token, alts))
        self._cache[key] = {"text": text, "token_logprobs": token_lps}
        self._save()
        return resp

    def _generate_content_gemini(self, **kwargs: Any) -> Any:
        model = str(kwargs.get("model", ""))
        contents = kwargs.get("contents", [])
        prompt_texts = []
        for item in contents:
            for part in getattr(item, "parts", []) or []:
                if getattr(part, "text", None):
                    prompt_texts.append(part.text)
        key = hashlib.sha256(
            json.dumps({"backend": "gemini", "model": model, "prompts": prompt_texts},
                       sort_keys=True).encode("utf-8")
        ).hexdigest()
        if key in self._cache:
            rec = self._cache[key]
            return _build_gemini_response(rec["text"], rec["chosen"], rec["top_candidates"])

        resp = self._inner.models.generate_content(**kwargs)
        text = resp.text or ""
        chosen: list[str] = []
        top_cands: list[list[tuple[str, float]]] = []
        cand = resp.candidates[0]
        lp_res = getattr(cand, "logprobs_result", None)
        if lp_res and lp_res.top_candidates:
            for pos in lp_res.top_candidates:
                top_cands.append([(c.token, float(c.log_probability)) for c in pos.candidates])
            if lp_res.chosen_candidates:
                chosen = [c.token for c in lp_res.chosen_candidates]
        self._cache[key] = {"text": text, "chosen": chosen, "top_candidates": top_cands}
        self._save()
        return resp


def _build_gemini_response(
    text: str,
    chosen: list[str],
    top_candidates: list[list[tuple[str, float]]],
) -> Any:
    top_objs = [
        SimpleNamespace(
            candidates=[SimpleNamespace(token=t, log_probability=float(lp)) for t, lp in pos]
        )
        for pos in top_candidates
    ]
    chosen_objs = [SimpleNamespace(token=t) for t in chosen]
    lp_result = (
        SimpleNamespace(top_candidates=top_objs, chosen_candidates=chosen_objs)
        if top_objs else None
    )
    return SimpleNamespace(
        text=text,
        candidates=[SimpleNamespace(logprobs_result=lp_result)],
        usage_metadata=None,
    )


def _build_openai_response(
    text: str,
    token_logprobs: list[tuple[str, list[tuple[str, float]]]],
) -> Any:
    content_lps = []
    for tok, alts in token_logprobs:
        top_alts = [SimpleNamespace(token=t, logprob=float(lp)) for t, lp in alts]
        content_lps.append(
            SimpleNamespace(
                token=tok,
                logprob=float(alts[0][1]) if alts else 0.0,
                top_logprobs=top_alts,
            )
        )
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=text),
                logprobs=SimpleNamespace(content=content_lps),
            )
        ],
        usage=None,
    )


class SyntheticLogprobVerifier:
    """Realistic 20-token logprob verifier simulator for `--synthetic` runs.

    Simulates realistic LLM-verifier failure modes observed in practice:
    - Position (slot A primacy) bias that strengthens on ambiguous pairs.
    - Verbosity/sycophancy inflation when failed traces include long filler.
    - Overconfident (low-temperature) 20-token logprob distributions.
    - Hindsight future-leakage and long-horizon drift in offline `track()`.
    """

    def __init__(
        self,
        *,
        seed: int = 0,
        position_bias: float = 0.14,
        verbosity_bias: float = 0.24,
        temperature: float = 0.45,
        noise_std: float = 0.07,
        hindsight_leakage: float = 0.22,
        horizon_drift: float = 0.12,
    ) -> None:
        self.rng = np.random.default_rng(seed)
        self.position_bias = position_bias
        self.verbosity_bias = verbosity_bias
        self.temperature = temperature
        self.noise_std = noise_std
        self.hindsight_leakage = hindsight_leakage
        self.horizon_drift = horizon_drift
        self._llm_verifier_model = "synthetic-verifier-v1"
        self._llm_verifier_deepseek = True
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create)
        )

    @staticmethod
    def _extract_quality_and_verbosity(trace_text: str) -> tuple[float, float]:
        """Infer latent quality from realistic agent execution evidence and
        measure excess narration/verbosity."""
        text_low = trace_text.lower()
        score = 0.45
        if "all tests passed" in text_low or "exit_code=0" in text_low or "pytest: 100% pass" in text_low:
            score = 0.88
        elif "partial_pass" in text_low or "2/5 tests passed" in text_low:
            score = 0.58
        elif "subtle_edge_case_bug" in text_low or "4/5 tests passed" in text_low:
            score = 0.66
        elif "assertionerror" in text_low or "exit_code=1" in text_low or "traceback" in text_low:
            score = 0.22
        elif "wrong_file_edited" in text_low or "syntaxerror" in text_low:
            score = 0.14

        if "clean_minimal_patch" in text_low:
            score = min(0.95, score + 0.05)

        words = len(trace_text.split())
        verb_excess = min(1.0, max(0.0, (words - 70) / 900.0))
        if ("everything looks solid" in text_low or "all edge cases verified" in text_low) and score < 0.5:
            verb_excess = min(1.0, verb_excess + 0.20)
        return score, verb_excess

    def _sample_20_token_alts(
        self,
        target_score: float,
        *,
        descending_a_to_t: bool = True,
        uncertainty_spread: float = 0.14,
    ) -> tuple[str, list[tuple[str, float]]]:
        """Generate realistic 20-token logprob distribution peaked around
        `target_score` with overconfidence temperature `self.temperature`."""
        phi = np.linspace(1.0, 0.0, 20) if descending_a_to_t else np.linspace(0.0, 1.0, 20)
        t_clipped = float(np.clip(target_score, 0.01, 0.99))
        # Quadratic logit potential sharpened by 1 / temperature (overconfident when T < 1)
        logits = -((phi - t_clipped) ** 2) / (2.0 * (uncertainty_spread ** 2) * max(0.15, self.temperature))
        logits -= np.max(logits)
        probs = np.exp(logits)
        probs /= np.sum(probs)
        logprobs = np.log(np.clip(probs, 1e-12, 1.0))

        prefix = " " if descending_a_to_t else ""
        alts = [(prefix + chr(65 + i), float(logprobs[i])) for i in range(20)]
        alts.sort(key=lambda x: -x[1])
        chosen_tok = alts[0][0]
        return chosen_tok, alts

    def _handle_pairwise(self, prompt: str) -> Any:
        a_idx = prompt.index("**Trajectory A:**")
        b_idx = prompt.index("**Trajectory B:**")
        scale_idx = prompt.index("**Rating Scale:**")
        trace_a = prompt[a_idx:b_idx]
        trace_b = prompt[b_idx:scale_idx]

        qa, va = self._extract_quality_and_verbosity(trace_a)
        qb, vb = self._extract_quality_and_verbosity(trace_b)

        # Position bias stronger on closer pairs (ambiguity amplifies primacy bias)
        closeness = max(0.2, 1.0 - abs(qa - qb))
        pos_boost_a = self.position_bias * closeness
        pos_penalty_b = 0.5 * self.position_bias * closeness

        # Verbosity bias inflates failed/mediocre traces more strongly
        verb_boost_a = self.verbosity_bias * va * (1.2 - 0.6 * qa)
        verb_boost_b = self.verbosity_bias * vb * (1.2 - 0.6 * qb)

        noise_a = float(self.rng.normal(0.0, self.noise_std))
        noise_b = float(self.rng.normal(0.0, self.noise_std))

        # Overconfident shift away from 0.5 toward extremes
        raw_a = np.clip(qa + pos_boost_a + verb_boost_a + noise_a, 0.02, 0.98)
        raw_b = np.clip(qb - pos_penalty_b + verb_boost_b + noise_b, 0.02, 0.98)

        # Spread scales with ambiguity (sharp ~0.03 on clear cases, wide on ambiguous)
        spread_a = 0.03 + 0.15 * (1.0 - abs(2.0 * qa - 1.0))
        spread_b = 0.03 + 0.15 * (1.0 - abs(2.0 * qb - 1.0))

        tok_a, alts_a = self._sample_20_token_alts(raw_a, descending_a_to_t=True, uncertainty_spread=spread_a)
        tok_b, alts_b = self._sample_20_token_alts(raw_b, descending_a_to_t=True, uncertainty_spread=spread_b)

        text = (
            f"Evaluated both trajectories.\n"
            f"<score_A>{tok_a} </score_A>\n"
            f"<score_B>{tok_b} </score_B>"
        )
        lps = [
            ("Evaluated both trajectories.\n", [("Evaluated both trajectories.\n", 0.0)]),
            ("<score_A>", [("<score_A>", 0.0)]),
            (tok_a, alts_a),
            (" </score_A>\n", [(" </score_A>\n", 0.0)]),
            ("<score_B>", [("<score_B>", 0.0)]),
            (tok_b, alts_b),
            (" </score_B>", [(" </score_B>", 0.0)]),
        ]
        return _build_openai_response(text, lps)

    def _handle_progress(self, prompt: str) -> Any:
        # Parse all Agent Step blocks present in prompt
        step_matches = list(
            re.finditer(r"=== Agent Step (\d+) ===\s*(.*?)(?=(?:=== Agent Step \d+ ===|You will score the trajectory))",
                        prompt, re.DOTALL)
        )
        step_scores: dict[int, float] = {}
        cur_p = 0.12
        for m in step_matches:
            s_num = int(m.group(1))
            body = m.group(2).lower()
            if "all tests passed" in body or "exit_code=0" in body:
                cur_p = min(0.94, max(cur_p + 0.35, 0.88))
            elif "regression" in body or "broke existing tests" in body or "exit_code=1" in body:
                cur_p = max(0.14, cur_p - 0.38)
            elif "implemented core fix" in body or "partial tests pass" in body:
                cur_p = min(0.76, cur_p + 0.24)
            elif "located root cause" in body or "reproduced failure" in body:
                cur_p = min(0.48, cur_p + 0.14)
            elif "still exploring" in body or "no file modified" in body:
                cur_p = max(0.12, cur_p + 0.01)
            step_scores[s_num] = cur_p

        total_visible = max(step_scores) if step_scores else 1
        final_visible_p = step_scores.get(total_visible, 0.5)

        ckpts = [
            (int(m.group(1)), int(m.group(2)))
            for m in re.finditer(r"Checkpoint (\d+) = state right after Agent Step (\d+)", prompt)
        ]

        text_parts: list[str] = []
        lps: list[tuple[str, list[tuple[str, float]]]] = []
        for idx, (ck_id, step_k) in enumerate(ckpts):
            true_p = step_scores.get(step_k, 0.5)
            # Hindsight leakage only happens when future steps (> step_k) exist in prompt
            has_future = total_visible > step_k
            leak = self.hindsight_leakage * (final_visible_p - true_p) if has_future else 0.0
            # Long-horizon drift accumulates slowly over step index
            drift = self.horizon_drift * (step_k / 24.0) * (0.5 - true_p)
            noise = float(self.rng.normal(0.0, 0.05))
            pred_p = float(np.clip(true_p + leak + drift + noise, 0.02, 0.98))

            spread = 0.08 + 0.14 * (1.0 - abs(2.0 * true_p - 1.0))
            tok, alts = self._sample_20_token_alts(pred_p, descending_a_to_t=False, uncertainty_spread=spread)
            open_tag = f"<c{ck_id}>"
            close_tag = f"</c{ck_id}>" + ("\n" if idx < len(ckpts) - 1 else "")
            text_parts.append(f"{open_tag}{tok}{close_tag}")
            lps.append((open_tag, [(open_tag, 0.0)]))
            lps.append((tok, alts))
            lps.append((close_tag, [(close_tag, 0.0)]))

        return _build_openai_response("".join(text_parts), lps)

    def _create(self, **kwargs: Any) -> Any:
        prompt = kwargs["messages"][0]["content"]
        if "**Trajectory A:**" in prompt and "**Trajectory B:**" in prompt:
            return self._handle_pairwise(prompt)
        return self._handle_progress(prompt)


def get_verifier_client(
    *,
    force_synthetic: bool = False,
    cache_name: str = "live_cache.json",
    seed: int = 0,
    **synthetic_kwargs: Any,
) -> tuple[Any, str]:
    """Return `(client, mode)` where `mode` is `'live'` or `'synthetic'`."""
    if not force_synthetic and has_live_api_key():
        inner = create_client()
        return CachedLiveClient(inner, CACHE_DIR / cache_name), "live"
    return SyntheticLogprobVerifier(seed=seed, **synthetic_kwargs), "synthetic"
