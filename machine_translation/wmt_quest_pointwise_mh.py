"""
wmt_quest_pointwise_mh.py
=========================

QUEST-Pointwise: the pairwise-vs-pointwise ablation for Pref-MH.

Everything is held identical to `wmt_quest_pref_mh.py` -- same suffix proposal, same
generator, same CometKiwi reward shown as a hint, same task brief / reasoning / MQM /
back-translation prompt scaffolding, same judge model, same number of judge samples per
step -- with exactly ONE change:

    Pref-MH      : shows the judge BOTH candidates, asks which is better,
                   accepts with  min(1, (n_t/n') * K/(N-K+1))
    Pointwise-MH : shows the judge ONE candidate, asks for a 1-10 grade,
                   accepts with  min(1, (n_t/n') * exp((s' - s)/beta))

So this is structurally QUEST (`wmt_quest_baseline.py`) with the LLM's mean grade
substituted for `clamp_logit(COMET)` as the reward. That makes it the clean middle point
between the two: it isolates *pairwise comparison* as the contribution, separately from
*using an LLM at all*.

Judge-call parity
-----------------
Pref-MH draws N votes per chain per step (two prompts, n_a + n_b = N samples). This draws
N grades per chain per step (one prompt, n = N samples) and averages them. Same number of
generated samples; one fewer prefill, so if anything this is slightly cheaper.

The CURRENT translation's grade is cached and only recomputed when a move is accepted --
mirroring how QUEST caches `current_comet`. That keeps it at N judge samples per step.
Pass --rescore_current to re-grade both sides every step (2N samples); that removes any
staleness from a stochastic judge at double the cost.

beta
----
Grades live on a 1-10 scale, so beta is on that scale too: beta=1.0 means a one-point
grade difference gives a likelihood ratio of e. This is a free parameter that Pref-MH does
NOT have (K/(N-K+1) is parameter-free given N), so sweep it the same way you sweep QUEST's
beta and report pointwise at its BEST beta -- otherwise you are comparing against an
untuned ablation, which is the criticism you already received once.

Usage: see --help, and the run commands in the chat that accompanied this file.
"""

import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import json
import logging
import re
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from wmt_quest_pref_mh import (
    CometAwareServerJudge,
    CometAwareVLLMJudge,
    CometQEReward,
    SuffixVLLMGenerator,
    back_translate_batch,
    propose_suffix_batch,
)
from wmt_quest_baseline import clamp_logit  # the exact transform QUEST applies to COMET
from wmt_independent_mh_clean import (
    SimpleChainOutputs,
    clean_translation_for_judge,
    format_outputs,
    generate_full_translations,
    load_wmt_data,
    resolve_generator_config,
    save_simple_exp,
    set_seed,
    shard_input_data,
)

try:
    from transformers import AutoTokenizer
except Exception:  # pragma: no cover
    AutoTokenizer = None

for _n in ("pytorch_lightning", "lightning", "lightning.pytorch"):
    logging.getLogger(_n).setLevel(logging.ERROR)


# --------------------------------------------------------------------------------------
# Pointwise judge
# --------------------------------------------------------------------------------------

class PointwiseJudgeMixin:
    """
    Single-candidate grading. Deliberately reuses the SAME information blocks as the
    pairwise judge (task brief, calibrated COMET note, back-translation, MQM error list)
    so that the only difference between the two methods is comparative vs absolute
    judgement -- not what the judge was told.
    """

    RATING_MIN = 1.0
    RATING_MAX = 10.0

    def _pointwise_task_brief(self) -> str:
        if not getattr(self, "task_brief", False):
            return ""
        return (
            "TASK CONTEXT\n"
            "A translation is being refined by repeated local edits. At each step a new "
            "candidate translation is produced and graded, and higher-graded candidates "
            "are kept and built on further. Your grades compound over hundreds of steps, "
            "so a systematic bias -- always grading high, or always grading low -- "
            "degrades the final translation far more than any single mistake does.\n"
            "Grade as a professional human annotator would: first on how completely and "
            "accurately the meaning of the source is conveyed; only then on how naturally "
            "it reads in the target language. An accurate but slightly clumsy translation "
            "deserves a higher grade than a fluent one that changes, drops, or invents "
            "meaning. Use the full range of the scale -- if everything scores 7 or 8 the "
            "grades carry no information.\n\n"
        )

    def _pointwise_answer_block(self, mention_comet: bool = False) -> str:
        if getattr(self, "mqm", False):
            return (
                "Briefly list the translation's errors as \"category: severity\" using "
                "categories {mistranslation, omission, addition, off-target/untranslated, "
                "grammar/fluency, terminology} and severity {minor, major, critical}; "
                "write \"none\" if it is error-free. Weigh adequacy errors "
                "(mistranslation, omission, addition, off-target) above minor fluency "
                "issues. Then, on a NEW line, output exactly \"Rating: N\" where N is an "
                "integer from 1 to 10. You MUST always finish with the Rating line."
            )
        if getattr(self, "reasoning", False):
            comet_clause = (
                " and explicitly state whether you agree with the automatic quality score "
                "and why (it is a useful but imperfect signal you may override)"
                if mention_comet else ""
            )
            return (
                "Reason in 2-4 short sentences: assess the translation on the criteria "
                f"above{comet_clause}. Then, on a NEW line, output exactly \"Rating: N\" "
                "where N is an integer from 1 to 10. You MUST always finish with the "
                "Rating line."
            )
        return ("Answer with exactly one integer from 1 to 10 on a line of the form "
                "\"Rating: N\".\nDo not explain.")

    def _pointwise_system_prompt(self) -> str:
        if getattr(self, "mqm", False):
            return (
                "You are a professional machine translation judge. List the translation's "
                "errors (category: severity), then ALWAYS end with a line \"Rating: N\" "
                "where N is 1-10. Never omit the Rating line."
            )
        if getattr(self, "reasoning", False):
            return (
                "You are a professional machine translation judge. Reason in a few short "
                "sentences, then ALWAYS end with a line \"Rating: N\" where N is 1-10. "
                "Never omit the Rating line."
            )
        return ("You are a strict machine translation judge. You must answer with a line "
                "\"Rating: N\" where N is an integer from 1 to 10.")

    def _pointwise_bt_block(self, bt: Optional[str], source_language: str) -> str:
        if not bt:
            return ""
        return (
            f"\nBack-translation to {source_language} (round-trip check -- compare it to "
            f"the SOURCE above to catch dropped, added, or mistranslated meaning):\n{bt}\n"
        )

    def _build_pointwise_prompt(
        self, *, source_sentence: str, source_language: str, target_language: str,
        translation: str, comet: Optional[float] = None, bt: Optional[str] = None,
    ) -> str:
        comet_block = ""
        if comet is not None:
            comet_block = (
                f"\nAutomatic quality estimate (reference-free COMET-QE, range 0-100, "
                f"higher is better): {comet:.1f}\n\n{self._comet_note()}\n"
            )
        return f"""You are a professional machine translation evaluator.

{self._pointwise_task_brief()}Source language: {source_language}
Target language: {target_language}

Source sentence:
{source_sentence}

Translation:
{translation}
{self._pointwise_bt_block(bt, source_language)}{comet_block}
Grade the translation on a scale from 1 (unusable) to 10 (flawless).

Evaluation criteria, in order:
1. Faithfulness and adequacy: preserves the meaning of the source.
2. Fluency: natural, grammatical {target_language}.
3. No hallucinated or unrelated content.
4. Appropriate style and terminology.

{self._pointwise_answer_block(mention_comet=comet is not None)}
"""

    @classmethod
    def _parse_rating(cls, text: Optional[str]) -> Optional[float]:
        """Extract the final 1-10 grade. Returns None on failure (e.g. a truncated
        trace) rather than guessing -- same discipline as _parse_reasoned_ab."""
        if text is None:
            return None
        raw = str(text)
        labeled = re.findall(
            r"(?:final\s*)?(?:rating|score|grade)\s*[:\-]?\s*\*{0,2}\s*"
            r"(\d{1,2}(?:\.\d+)?)\s*(?:/\s*10)?",
            raw, flags=re.I,
        )
        if labeled:
            try:
                v = float(labeled[-1])
            except ValueError:
                return None
            return min(cls.RATING_MAX, max(cls.RATING_MIN, v))
        # a trailing line that is just a number
        for line in reversed([ln.strip() for ln in raw.splitlines() if ln.strip()]):
            m = re.fullmatch(r"\*{0,2}(\d{1,2}(?:\.\d+)?)\*{0,2}\s*(?:/\s*10)?", line)
            if m:
                v = float(m.group(1))
                if cls.RATING_MIN <= v <= cls.RATING_MAX:
                    return v
                return None
        return None

    def grade_texts(
        self, *,
        input_data: List[Dict[str, Any]],
        texts: List[str],
        comet: Optional[Sequence[float]] = None,
        n_samples: int = 5,
        comet_scale: float = 100.0,
        show_comet: bool = True,
        bt: Optional[Sequence[str]] = None,
        collect: bool = False,
    ) -> np.ndarray:
        """Mean of n_samples grades per text. NaN where every sample failed to parse."""
        if not texts:
            self.last_grade_traces = []
            return np.zeros(0, dtype=np.float64)

        system_prompt = self._pointwise_system_prompt()
        prompts = []
        for i, txt in enumerate(texts):
            s = input_data[i]
            prompts.append(self._format_prompt(
                self._build_pointwise_prompt(
                    source_sentence=s["source_sentence"],
                    source_language=s["source_language"],
                    target_language=s["target_language"],
                    translation=clean_translation_for_judge(txt),
                    comet=(float(comet[i]) * comet_scale
                           if (show_comet and comet is not None) else None),
                    bt=(bt[i] if bt is not None else None),
                ),
                system_prompt=system_prompt,
            ))

        # Running tally so the paper can state the judge budget instead of asserting it.
        self.total_samples = getattr(self, "total_samples", 0) + len(prompts) * int(n_samples)
        self.total_prompts = getattr(self, "total_prompts", 0) + len(prompts)

        samples = self._sample_n(prompts, int(n_samples))

        out = np.full(len(texts), np.nan, dtype=np.float64)
        traces: List[List[Dict[str, Any]]] = []
        n_fail = 0
        for i, outs in enumerate(samples):
            vals, tr = [], []
            for o in outs:
                v = self._parse_rating(o)
                if v is None:
                    n_fail += 1
                else:
                    vals.append(v)
                if collect:
                    tr.append({"rating": v, "text": o})
            if vals:
                out[i] = float(np.mean(vals))
            traces.append(tr)
        self.last_grade_traces = traces
        self.last_parse_failures = n_fail
        return out


class PointwiseServerJudge(PointwiseJudgeMixin, CometAwareServerJudge):
    """Pointwise judge over a remote vLLM OpenAI server (the setup you are running)."""


class PointwiseVLLMJudge(PointwiseJudgeMixin, CometAwareVLLMJudge):
    """Pointwise judge sharing the generator's in-process vLLM engine."""


# --------------------------------------------------------------------------------------
# Acceptance
# --------------------------------------------------------------------------------------

def transform_grades(mean_grades: np.ndarray, mode: str, comet_clamp: float = 1e-3,
                     lo: float = 1.0, hi: float = 10.0) -> np.ndarray:
    """Map mean 1-10 grades to the reward used in the acceptance ratio.

    mode="raw"   : reward = the mean grade itself. Simplest; beta absorbs the scale.
    mode="logit" : reward = clamp_logit((grade - 1)/9), i.e. the SAME transform QUEST
                   applies to CometKiwi. Use this when you want beta to carry the same
                   meaning in both methods (and to reuse QUEST's swept beta range).

    Deliberately a fixed, per-text function. Do NOT normalise using batch or step
    statistics: the reward would then depend on the chain's current state, the target
    distribution would move every step, and detailed balance would no longer hold.
    """
    g = np.asarray(mean_grades, dtype=np.float64)
    if mode == "raw":
        return g
    if mode == "logit":
        out = np.full_like(g, np.nan)
        ok = np.isfinite(g)
        if ok.any():
            unit = (g[ok] - lo) / float(hi - lo)          # 1..10 -> 0..1
            out[ok] = np.asarray(clamp_logit(unit, comet_clamp), dtype=np.float64)
        return out
    raise ValueError(f"unknown score_transform: {mode}")


def pointwise_accept_probs(
    s_cur: np.ndarray, s_prop: np.ndarray, beta: float,
    n_current: Sequence[int], n_proposal: Sequence[int],
    logratio_clamp: float = 20.0,
) -> np.ndarray:
    """min(1, (n_t/n') * exp((s' - s)/beta)).

    Same Hastings length ratio as QUEST and Pref-MH (the p_LM suffix terms cancel on the
    shared prefix); only the reward differs. NaN grades (total parse failure) are treated
    as "no information": the reward ratio collapses to 1 and acceptance is decided by the
    length ratio alone.
    """
    cur = np.asarray(s_cur, dtype=np.float64)
    prop = np.asarray(s_prop, dtype=np.float64)
    delta = prop - cur
    delta = np.where(np.isfinite(delta), delta, 0.0)
    log_reward_ratio = delta / float(beta)
    nc = np.asarray([max(int(x), 1) for x in n_current], dtype=np.float64)
    npr = np.asarray([max(int(x), 1) for x in n_proposal], dtype=np.float64)
    log_transition_ratio = np.log(nc / npr)
    summed = np.clip(log_reward_ratio + log_transition_ratio,
                     -logratio_clamp, logratio_clamp)
    return np.minimum(1.0, np.exp(summed))


# --------------------------------------------------------------------------------------
# Chain
# --------------------------------------------------------------------------------------

def run_quest_pointwise_mh(
    *,
    input_data: List[Dict[str, Any]],
    generator: SuffixVLLMGenerator,
    reward: Optional[CometQEReward],
    judge: PointwiseJudgeMixin,
    steps: int,
    beta: float,
    n_samples: int,
    score_transform: str = "raw",
    comet_clamp: float = 1e-3,
    show_comet: bool = True,
    rescore_current: bool = False,
    backtranslation: bool = False,
    backtranslation_max_new_tokens: int = 160,
    logratio_clamp: float = 20.0,
    generation_top_p: float = 1.0,
    generation_min_p: float = 0.0,
    seed: int = 0,
    trace_path: Optional[str] = None,
    trace_every: int = 1,
    trace_max_examples: int = -1,
) -> SimpleChainOutputs:
    from tqdm import tqdm

    m = len(input_data)
    sources = [d["source_sentence"] for d in input_data]
    references = [d.get("reference_sentence", "") for d in input_data]
    tok = generator.tokenizer
    rng = np.random.default_rng(seed)

    attempts = np.zeros(m, dtype=np.int64)
    acceptances = np.zeros(m, dtype=np.int64)
    noops = np.zeros(m, dtype=np.int64)
    parse_failures = 0

    trace_fh = None
    if trace_path is not None:
        os.makedirs(os.path.dirname(trace_path) or ".", exist_ok=True)
        trace_fh = open(trace_path, "w", encoding="utf-8")
        print(f"Writing judge traces -> {trace_path} (every {trace_every} steps, "
              f"{'all' if trace_max_examples < 0 else trace_max_examples} sentences/step)")

    print("Sampling initial translations (ancestral)...")
    current_texts = generate_full_translations(
        generator, input_data, top_p=generation_top_p, min_p=generation_min_p
    )
    current_comet = (reward.score(sources, current_texts, references)
                     if reward is not None else np.zeros(m))
    current_bt = None
    if backtranslation:
        current_bt = back_translate_batch(
            generator, input_data, current_texts,
            max_new_tokens=backtranslation_max_new_tokens)

    print(f"Grading initial translations ({n_samples} samples each)...")
    current_score = judge.grade_texts(
        input_data=input_data, texts=current_texts, comet=current_comet,
        n_samples=n_samples, show_comet=show_comet, bt=current_bt)
    current_len = [
        len(tok.encode(clean_translation_for_judge(t), add_special_tokens=False))
        for t in current_texts
    ]

    state_path: List[Dict[str, Any]] = [{
        "t": 0,
        "text": current_texts,
        "accepted": [True] * m,
        "accept_prob": [1.0] * m,
        "judge_score_current": current_score.tolist(),
        "judge_score_proposal": [None] * m,
        "comet_current": list(current_comet),
        "comet_proposal": [None] * m,
        "is_noop": [False] * m,
        "index": [0] * m,
        "n_current_tokens": list(current_len),
        "n_proposal_tokens": [None] * m,
        "length_ratio": [None] * m,
        "proposal_text": [None] * m,
        "acceptance_rate_so_far": [0.0] * m,
    }]

    for t in tqdm(range(1, steps + 1), desc="quest_pointwise_mh"):
        attempts += 1

        (proposal_texts, indices, n_current, n_proposal, _prefix) = propose_suffix_batch(
            generator, input_data, current_texts, rng=rng,
            temperature=generator.temperature,
            top_p=generation_top_p, min_p=generation_min_p,
        )

        # No-op short-circuit: an unchanged proposal cannot move the chain, so never
        # spend judge samples on it (the suffix proposal regenerates the current text
        # verbatim a large fraction of the time).
        noop_mask = np.array(
            [clean_translation_for_judge(p) == clean_translation_for_judge(c)
             for p, c in zip(proposal_texts, current_texts)], dtype=bool)
        noops += noop_mask.astype(np.int64)
        active = [i for i in range(m) if not noop_mask[i]]

        proposal_comet = np.array(current_comet, dtype=np.float64)
        if reward is not None and active:
            sub = reward.score([sources[i] for i in active],
                               [proposal_texts[i] for i in active],
                               [references[i] for i in active])
            for k, i in enumerate(active):
                proposal_comet[i] = sub[k]

        prop_bt_full: List[Optional[str]] = [None] * m
        if backtranslation and active:
            sub_bt = back_translate_batch(
                generator, [input_data[i] for i in active],
                [proposal_texts[i] for i in active],
                max_new_tokens=backtranslation_max_new_tokens)
            for k, i in enumerate(active):
                prop_bt_full[i] = sub_bt[k]

        proposal_score = np.array(current_score, dtype=np.float64)
        grade_traces: List[List[Dict[str, Any]]] = [[] for _ in range(m)]
        if active:
            sub_scores = judge.grade_texts(
                input_data=[input_data[i] for i in active],
                texts=[proposal_texts[i] for i in active],
                comet=[proposal_comet[i] for i in active],
                n_samples=n_samples, show_comet=show_comet,
                bt=([prop_bt_full[i] for i in active] if backtranslation else None),
                collect=trace_fh is not None,
            )
            for k, i in enumerate(active):
                proposal_score[i] = sub_scores[k]
            parse_failures += int(getattr(judge, "last_parse_failures", 0) or 0)
            if trace_fh is not None:
                tr = getattr(judge, "last_grade_traces", None) or []
                for k, i in enumerate(active):
                    if k < len(tr):
                        grade_traces[i] = tr[k]

        if rescore_current and active:
            sub_cur = judge.grade_texts(
                input_data=[input_data[i] for i in active],
                texts=[current_texts[i] for i in active],
                comet=[current_comet[i] for i in active],
                n_samples=n_samples, show_comet=show_comet,
                bt=([current_bt[i] for i in active] if (backtranslation and current_bt) else None),
            )
            for k, i in enumerate(active):
                if np.isfinite(sub_cur[k]):
                    current_score[i] = sub_cur[k]

        # Grades stay raw for logging; the acceptance ratio uses the transformed reward.
        accept_probs = pointwise_accept_probs(
            transform_grades(current_score, score_transform, comet_clamp),
            transform_grades(proposal_score, score_transform, comet_clamp),
            beta, n_current, n_proposal, logratio_clamp)
        accept_probs = np.where(noop_mask, 0.0, accept_probs)
        accepted = (np.random.rand(m) < accept_probs) & (~noop_mask)
        acceptances += accepted.astype(np.int64)

        length_ratio = [float(max(nc, 1)) / float(max(npr, 1))
                        for nc, npr in zip(n_current, n_proposal)]

        for i, ok in enumerate(accepted):
            if ok:
                current_texts[i] = proposal_texts[i]
                current_comet[i] = proposal_comet[i]
                current_score[i] = proposal_score[i]
                current_len[i] = n_proposal[i]
                if backtranslation and current_bt is not None:
                    current_bt[i] = prop_bt_full[i]

        # Effective rate: accepts among steps that had a REAL (different) proposal.
        rates = acceptances / np.maximum(attempts - noops, 1)

        if trace_fh is not None and (t % max(1, trace_every) == 0):
            n_log = m if trace_max_examples < 0 else min(m, trace_max_examples)
            for i in range(n_log):
                sc, sp = current_score[i], proposal_score[i]
                # K/n_votes are synthesised so the existing adjudication tooling
                # (which derives the judge's preference from K) works unchanged.
                if not (np.isfinite(sc) and np.isfinite(sp)) or sp == sc:
                    k_equiv = n_samples / 2.0
                else:
                    k_equiv = float(n_samples) if sp > sc else 0.0
                trace_fh.write(json.dumps({
                    "t": t,
                    "dataset_index": input_data[i].get("dataset_index"),
                    "source": input_data[i].get("source_sentence"),
                    "reference": input_data[i].get("reference_sentence"),
                    "current_text": current_texts[i],
                    "proposal_text": proposal_texts[i],
                    "current_bt": current_bt[i] if (backtranslation and current_bt) else None,
                    "proposal_bt": prop_bt_full[i],
                    "comet_current": float(current_comet[i]),
                    "comet_proposal": float(proposal_comet[i]),
                    "judge_score_current": None if not np.isfinite(sc) else float(sc),
                    "judge_score_proposal": None if not np.isfinite(sp) else float(sp),
                    "K": k_equiv,
                    "n_votes": int(n_samples),
                    "accept_prob": float(accept_probs[i]),
                    "accepted": bool(accepted[i]),
                    "is_noop": bool(noop_mask[i]),
                    "length_ratio": float(length_ratio[i]),
                    "grades": grade_traces[i],
                }, ensure_ascii=False) + "\n")
            trace_fh.flush()

        state_path.append({
            "t": t,
            "text": list(current_texts),
            "accepted": accepted.tolist(),
            "accept_prob": accept_probs.tolist(),
            "judge_score_current": [None if not np.isfinite(x) else float(x)
                                    for x in current_score],
            "judge_score_proposal": [None if not np.isfinite(x) else float(x)
                                     for x in proposal_score],
            "comet_current": list(current_comet),
            "comet_proposal": list(proposal_comet),
            "is_noop": noop_mask.tolist(),
            "index": [int(i) for i in indices],
            "n_current_tokens": [int(x) for x in n_current],
            "n_proposal_tokens": [int(x) for x in n_proposal],
            "length_ratio": length_ratio,
            "proposal_text": proposal_texts,
            "acceptance_rate_so_far": rates.tolist(),
        })

    if trace_fh is not None:
        trace_fh.close()

    noop_pct = 100.0 * float(np.sum(noops)) / max(float(np.sum(attempts)), 1.0)
    print(f"No-op proposals: {noop_pct:.1f}% of steps (judge skipped on those)")
    print(f"Judge parse failures: {parse_failures}")
    print(f"Judge budget: {getattr(judge, 'total_samples', 0)} samples "
          f"over {getattr(judge, 'total_prompts', 0)} prompts "
          f"({n_samples} samples/candidate/step)")
    print(f"Final EFFECTIVE acceptance rate: "
          f"{float(np.mean(acceptances / np.maximum(attempts - noops, 1))):.4f}")
    return SimpleChainOutputs(state_path=state_path)


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="QUEST-Pointwise: 1-10 LLM grading instead of pairwise preference.")
    p.add_argument("--llm", default="custom")
    p.add_argument("--generator_model_path", type=str, default=None)
    p.add_argument("--prompt_style", choices=["preset", "chat", "plain", "custom"],
                   default="chat")
    p.add_argument("--custom_prompt_template", type=str, default=None)
    p.add_argument("--stop_tokens", nargs="*", default=None)

    p.add_argument("--language_pair", type=str, default="de-en")
    p.add_argument("--year", type=str, default="23")
    p.add_argument("--dataset_limit", type=int, default=None)
    p.add_argument("--num_batches", type=int, default=1)
    p.add_argument("--batch_idx", type=int, default=0)
    p.add_argument("--start_idx", type=int, default=None)
    p.add_argument("--end_idx", type=int, default=None)

    p.add_argument("--steps", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save_path", type=str, default="mt-outputs/quest_pointwise")

    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_p", type=float, default=1.0)
    p.add_argument("--min_p", type=float, default=0.0)
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--max_prompt_length", type=int, default=1200)
    p.add_argument("--device_count", type=int, default=1)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    p.add_argument("--generator_dtype", type=str, default="bfloat16")
    p.add_argument("--download_dir", type=str, default=None)
    p.add_argument("--enforce_eager", action="store_true", default=True)
    p.add_argument("--no_enforce_eager", dest="enforce_eager", action="store_false")
    p.add_argument("--enable_chunked_prefill", action="store_true", default=False)
    p.add_argument("--max_model_len", type=int, default=4096)
    p.add_argument("--tokenizer_mode", choices=["auto", "slow"], default="auto")

    # judge
    p.add_argument("--judge_backend", choices=["same_vllm", "vllm_server"],
                   default="vllm_server")
    p.add_argument("--judge_base_url", type=str, default="http://localhost:8003/v1",
                   help="Comma-separated list for multiple replicas.")
    p.add_argument("--judge_server_model", type=str,
                   default="Qwen/Qwen2.5-32B-Instruct")
    p.add_argument("--judge_server_chat", action="store_true", default=False)
    p.add_argument("--judge_tokenizer_path", type=str, default=None)
    p.add_argument("--judge_api_key", type=str, default="EMPTY")
    p.add_argument("--judge_server_concurrency", type=int, default=32)
    p.add_argument("--judge_server_request_chunk", type=int, default=4)
    p.add_argument("--judge_batch_size", type=int, default=64)
    p.add_argument("--judge_temperature", type=float, default=0.7)
    p.add_argument("--judge_top_p", type=float, default=0.9)
    p.add_argument("--judge_max_new_tokens", type=int, default=8)
    p.add_argument("--judge_do_sample", action="store_true", default=True)
    p.add_argument("--judge_nsample_max_seqs", type=int, default=64)
    p.add_argument("--judge_reasoning", action="store_true", default=False)
    p.add_argument("--judge_reasoning_max_new_tokens", type=int, default=256)
    p.add_argument("--judge_mqm", action="store_true", default=False)
    p.add_argument("--judge_task_brief", action="store_true", default=False)
    p.add_argument("--judge_hide_comet", dest="judge_show_comet",
                   action="store_false", default=True)
    p.add_argument("--judge_backtranslation", action="store_true", default=False)
    p.add_argument("--backtranslation_max_new_tokens", type=int, default=160)
    p.add_argument("--n_samples", type=int, default=5,
                   help="Judge grades per candidate per step (averaged). Set equal to "
                        "Pref-MH's --n_votes for call parity.")
    p.add_argument("--rescore_current", action="store_true", default=False,
                   help="Re-grade the current text every step (2N judge samples). "
                        "Default caches it, matching Pref-MH's N samples/step.")
    p.add_argument("--judge_beta", type=float, default=1.0,
                   help="exp((s'-s)/beta) on the 1-10 grade scale. SWEEP THIS like "
                        "QUEST's beta and report pointwise at its best value.")
    p.add_argument("--score_transform", choices=["raw", "logit"], default="raw",
                   help="raw: reward = mean 1-10 grade (beta absorbs the scale). "
                        "logit: reward = clamp_logit((grade-1)/9), the SAME transform "
                        "QUEST applies to CometKiwi, so beta means the same thing in "
                        "both methods. Sweep beta separately per transform.")
    p.add_argument("--comet_clamp", type=float, default=1e-3,
                   help="Clamp for --score_transform logit. QUEST default 1e-3.")
    p.add_argument("--logratio_clamp", type=float, default=20.0)

    p.add_argument("--judge_save_traces", action="store_true", default=False)
    p.add_argument("--judge_trace_path", type=str, default=None)
    p.add_argument("--judge_trace_every", type=int, default=1)
    p.add_argument("--judge_trace_max_examples", type=int, default=-1)

    # reward (shown to the judge as a hint, exactly as in Pref-MH)
    p.add_argument("--comet_model", type=str, default="Unbabel/wmt23-cometkiwi-da-xl")
    p.add_argument("--comet_batch_size", type=int, default=8)
    p.add_argument("--comet_gpus", type=int, default=1)
    p.add_argument("--comet_devices", type=str, default="0")
    p.add_argument("--comet_use_reference", dest="comet_reference_free",
                   action="store_false", default=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    print("Loading dataset...")
    data = load_wmt_data(language_pair=args.language_pair, year=args.year,
                         dataset_limit=args.dataset_limit)
    input_data, shard_info = shard_input_data(
        data, start_idx=args.start_idx, end_idx=args.end_idx,
        num_batches=args.num_batches, batch_idx=args.batch_idx)
    print("Selected shard: " + json.dumps(shard_info, indent=2))

    generator_model_path, prompt_template, prompt_style, stop_tokens = (
        resolve_generator_config(args)
    )

    generator = SuffixVLLMGenerator(
        model_path=generator_model_path,
        prompt_template=prompt_template,
        prompt_style=prompt_style,
        max_new_tokens=args.max_new_tokens,
        max_prompt_length=args.max_prompt_length,
        stop_tokens=stop_tokens,
        temperature=args.temperature,
        tensor_parallel_size=args.device_count,
        gpu_memory_utilization=args.gpu_memory_utilization,
        dtype=args.generator_dtype,
        download_dir=args.download_dir,
        enforce_eager=args.enforce_eager,
        seed=args.seed,
        max_model_len=args.max_model_len,
        extra_engine_kwargs={"enable_chunked_prefill": args.enable_chunked_prefill},
        tokenizer_mode=args.tokenizer_mode,
    )

    judge_kwargs = dict(
        batch_size=args.judge_batch_size,
        temperature=args.judge_temperature,
        top_p=args.judge_top_p,
        max_new_tokens=args.judge_max_new_tokens,
        do_sample=args.judge_do_sample,
        seed=args.seed,
        vote_mode="nsample",
        nsample_max_seqs=args.judge_nsample_max_seqs,
        pervote_call_cap=256,
        reasoning=args.judge_reasoning,
        reasoning_max_new_tokens=args.judge_reasoning_max_new_tokens,
        mqm=args.judge_mqm,
        task_brief=args.judge_task_brief,
        collect_traces=args.judge_save_traces,
    )

    if args.judge_backend == "vllm_server":
        judge: PointwiseJudgeMixin = PointwiseServerJudge(
            base_url=args.judge_base_url,
            server_model_name=args.judge_server_model,
            tokenizer=(None if args.judge_server_chat else
                       AutoTokenizer.from_pretrained(
                           args.judge_tokenizer_path or args.judge_server_model,
                           trust_remote_code=True,
                           use_fast=(args.tokenizer_mode != "slow"))),
            use_chat=args.judge_server_chat,
            api_key=args.judge_api_key,
            concurrency=args.judge_server_concurrency,
            request_chunk=args.judge_server_request_chunk,
            **judge_kwargs,
        )
    else:
        judge = PointwiseVLLMJudge(
            vllm_model=generator.model, tokenizer=generator.tokenizer,
            model_path=generator_model_path, **judge_kwargs)

    comet_devices = [int(x) for x in str(args.comet_devices).split(",") if x.strip() != ""]
    reward = CometQEReward(
        model_path=args.comet_model, batch_size=args.comet_batch_size,
        gpus=args.comet_gpus, devices=comet_devices or None,
        reference_free=args.comet_reference_free)

    trace_path = None
    if args.judge_save_traces:
        trace_path = args.judge_trace_path or os.path.join(
            args.save_path,
            f"judge_traces_{args.language_pair.replace('-', '_')}"
            f"_batch{args.batch_idx}.jsonl")

    chain_outputs = run_quest_pointwise_mh(
        input_data=input_data, generator=generator, reward=reward, judge=judge,
        steps=args.steps, beta=args.judge_beta, n_samples=args.n_samples,
        score_transform=args.score_transform, comet_clamp=args.comet_clamp,
        show_comet=args.judge_show_comet, rescore_current=args.rescore_current,
        backtranslation=args.judge_backtranslation,
        backtranslation_max_new_tokens=args.backtranslation_max_new_tokens,
        logratio_clamp=args.logratio_clamp,
        generation_top_p=args.top_p, generation_min_p=args.min_p, seed=args.seed,
        trace_path=trace_path, trace_every=args.judge_trace_every,
        trace_max_examples=args.judge_trace_max_examples,
    )

    meta = {
        "method": "quest_pointwise_mh",
        "proposal": "quest_suffix_uniform_index",
        "acceptance": ("min(1, (n_current/n_proposal) * exp((s'-s)/judge_beta)) "
                       f"with s = {args.score_transform}(mean grade)"),
        "target_note": (
            "Pointwise ablation of Pref-MH: identical proposal, generator, COMET hint and "
            "prompt scaffolding, but the judge grades ONE candidate 1-10 instead of "
            "comparing two. Reward = mean of n_samples grades."
        ),
        "steps": args.steps,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "min_p": args.min_p,
        "max_new_tokens": args.max_new_tokens,
        "max_model_len": args.max_model_len,
        "prompt_style": prompt_style,
        "custom_prompt_template": args.custom_prompt_template,
        "stop_tokens": stop_tokens,
        "llm": args.llm,
        "generator_model_path": generator_model_path,
        "language_pair": args.language_pair,
        "year": args.year,
        "dataset_limit": args.dataset_limit,
        "seed": args.seed,
        "at": datetime.now().isoformat(),
        "judge_backend": args.judge_backend,
        "judge_model_path": (args.judge_server_model
                             if args.judge_backend == "vllm_server"
                             else generator_model_path),
        "judge_device": (args.judge_base_url if args.judge_backend == "vllm_server"
                         else "same_vllm"),
        "judge_temperature": args.judge_temperature,
        "judge_top_p": args.judge_top_p,
        "judge_do_sample": args.judge_do_sample,
        "judge_show_comet": args.judge_show_comet,
        "judge_reasoning": args.judge_reasoning,
        "judge_mqm": args.judge_mqm,
        "judge_task_brief": args.judge_task_brief,
        "judge_backtranslation": args.judge_backtranslation,
        "judge_reasoning_max_new_tokens": args.judge_reasoning_max_new_tokens,
        "n_samples": args.n_samples,
        "n_votes": args.n_samples,  # alias, so filenames/parity tooling line up
        "judge_beta": args.judge_beta,
        "score_transform": args.score_transform,
        "comet_clamp": args.comet_clamp,
        "rescore_current": args.rescore_current,
        "judge_samples_total": getattr(judge, "total_samples", None),
        "judge_prompts_total": getattr(judge, "total_prompts", None),
        "logratio_clamp": args.logratio_clamp,
        "comet_model": args.comet_model,
        "comet_reference_free": args.comet_reference_free,
        "comet_devices": comet_devices,
        **shard_info,
    }

    outputs = format_outputs(chain_outputs, input_data)
    path = save_simple_exp(save_path=args.save_path, meta=meta,
                           input_data=input_data, outputs=outputs)
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
