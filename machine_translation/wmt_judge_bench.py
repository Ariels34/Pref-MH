"""
wmt_judge_bench.py
==================

Score a judge configuration on a FIXED labelled benchmark, with no MCMC and no
generator. Turns "is my judge better than COMET?" from a 5-hour chain run into a
few-minute classification job, so prompt variants can actually be compared.

Input is the file written by:
    wmt_xcomet_adjudicate.py --export_bench bench/judge_bench_de_en.jsonl
i.e. real (source, current, proposal, reference) pairs from your own traces, labelled by
reference-based XCOMET (`gold`), each carrying the CometKiwi verdict (`qe_pred`) so the
QE baseline is measured on exactly the same items.

The judge is driven through `CometAwareServerJudge.vote_counts_with_scores`, the SAME
code path the real run uses -- identical prompt construction, identical A/B position
swapping, identical vote parsing. So a win here is a win in the chain.

Because the judge is served over HTTP, this script needs no GPU of its own. Point it at
the judge server you already have up.

Prompt variants (the thing you are actually here to compare):
  --prompt_style native      your current MT-evaluator prompt (default)
  --prompt_style prometheus  Prometheus-2 relative-grading template with a score rubric,
                             which is what M-Prometheus was trained on
  --prompt_lang de           German scaffolding instead of English (the ANSWER token
                             stays English so parsing cannot silently break)
plus the real flags: --judge_reasoning / --judge_mqm / --judge_task_brief / --show_comet.

Usage:
    # baseline: your current prompt
    python wmt_judge_bench.py --bench bench/judge_bench_de_en.jsonl \
        --judge_base_url http://localhost:8002/v1 \
        --judge_server_model Unbabel/M-Prometheus-7B \
        --judge_server_chat --judge_reasoning --n_votes 5 --label native

    # the hypothesis: this model wants its own template
    python wmt_judge_bench.py ... --prompt_style prometheus --label prometheus

    # the language question
    python wmt_judge_bench.py ... --prompt_lang de --label german
"""

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from wmt_quest_pref_mh import CometAwareServerJudge  # noqa: E402

_LANG_NAME_DE = {
    "German": "Deutsch", "English": "Englisch", "French": "Franzosisch",
    "Spanish": "Spanisch", "Czech": "Tschechisch", "Russian": "Russisch",
    "Chinese": "Chinesisch", "Japanese": "Japanisch", "Ukrainian": "Ukrainisch",
}

# The rubric Prometheus grades against. Adequacy first, matching how MQM weights errors.
_MT_RUBRIC = (
    "Which translation would a professional human annotator prefer? Judge first on "
    "adequacy -- how completely and accurately the meaning of the source is conveyed, "
    "with no content dropped, added, or altered, and no wrong names, numbers, dates or "
    "units. Judge second on fluency -- natural, grammatical target-language text. A "
    "translation that is accurate but slightly clumsy is better than one that is fluent "
    "but changes the meaning. A translation left in the source language, or copied from "
    "it, is the worst possible outcome."
)


class PrometheusJudge(CometAwareServerJudge):
    """
    Prompts in the Prometheus-2 relative-grading format the model was trained on, rather
    than a free-form 'you are an MT evaluator' instruction. Prometheus models are known
    to be format-sensitive; off-template prompting is a plausible reason a purpose-built
    judge underperforms a 0.6B QE model.
    """

    def _judge_system_prompt(self) -> str:
        return "You are a fair judge assistant."

    def _pairwise(self, *, source_sentence, source_language, target_language,
                  option_a, option_b, comet_block="", bt_block="") -> str:
        return (
            "###Task Description:\n"
            "An instruction, two responses to evaluate, and a score rubric representing "
            "an evaluation criteria are given.\n"
            "1. Write a detailed feedback that assesses the quality of the two responses "
            "strictly based on the given score rubric, not evaluating in general.\n"
            "2. After writing the feedback, choose the better response between Response A "
            "and Response B.\n"
            "3. The output format should look as follows: \"Feedback: (write a feedback "
            "for criteria) [RESULT] (A or B)\"\n"
            "4. Please do not generate any other opening, closing, and explanations.\n\n"
            f"###Instruction:\nTranslate the following {source_language} sentence into "
            f"{target_language}.\n\n{source_sentence}\n\n"
            f"###Response A:\n{option_a}\n\n"
            f"###Response B:\n{option_b}\n"
            f"{bt_block}{comet_block}\n"
            f"###Score Rubric:\n{_MT_RUBRIC}\n\n"
            "###Feedback:"
        )

    def _build_pairwise_user_prompt(self, *, source_sentence, source_language,
                                    target_language, option_a, option_b,
                                    bt_a=None, bt_b=None) -> str:
        return self._pairwise(
            source_sentence=source_sentence, source_language=source_language,
            target_language=target_language, option_a=option_a, option_b=option_b,
            bt_block=self._bt_block(bt_a, bt_b, source_language))

    def _build_pairwise_user_prompt_with_comet(self, *, source_sentence, source_language,
                                               target_language, option_a, option_b,
                                               comet_a, comet_b, bt_a=None,
                                               bt_b=None) -> str:
        comet_block = (
            f"\n###Automatic quality estimates (reference-free COMET-QE, 0-100):\n"
            f"Response A: {comet_a:.1f}\nResponse B: {comet_b:.1f}\n"
            f"{self._comet_note()}\n")
        return self._pairwise(
            source_sentence=source_sentence, source_language=source_language,
            target_language=target_language, option_a=option_a, option_b=option_b,
            comet_block=comet_block,
            bt_block=self._bt_block(bt_a, bt_b, source_language))


class GermanPromptJudge(CometAwareServerJudge):
    """
    Same prompt, German scaffolding. The final answer token stays "Answer: A"/"Answer: B"
    in English on purpose: switching it to "Antwort:" would break _parse_reasoned_ab and
    silently convert every vote into a coin flip, which would look exactly like "German
    prompting is worse" without being it.
    """

    def _judge_system_prompt(self) -> str:
        return ("Sie sind ein professioneller Bewerter fuer maschinelle Uebersetzung. "
                "Begruenden Sie kurz und beenden Sie Ihre Antwort IMMER mit einer Zeile "
                "\"Answer: A\" oder \"Answer: B\".")

    def _answer_block_de(self) -> str:
        if getattr(self, "reasoning", False) or getattr(self, "mqm", False):
            return ("Begruenden Sie in 2-4 kurzen Saetzen anhand der obigen Kriterien. "
                    "Geben Sie dann in einer NEUEN Zeile genau \"Answer: A\" oder "
                    "\"Answer: B\" aus. Die letzte Zeile MUSS diese Form haben.")
        return "Antworten Sie mit genau einem Buchstaben: A oder B.\nKeine Erklaerung."

    def _pairwise_de(self, *, source_sentence, source_language, target_language,
                     option_a, option_b, comet_block="") -> str:
        src = _LANG_NAME_DE.get(source_language, source_language)
        tgt = _LANG_NAME_DE.get(target_language, target_language)
        return (
            f"Ausgangssprache: {src}\nZielsprache: {tgt}\n\n"
            f"Ausgangssatz:\n{source_sentence}\n\n"
            f"Uebersetzung A:\n{option_a}\n\n"
            f"Uebersetzung B:\n{option_b}\n{comet_block}\n"
            "Waehlen Sie die bessere Uebersetzung.\n\n"
            "Bewertungskriterien, in dieser Reihenfolge:\n"
            "1. Texttreue und Angemessenheit: Die Bedeutung des Ausgangstextes bleibt "
            "vollstaendig erhalten.\n"
            f"2. Sprachfluss: natuerliches, grammatikalisch korrektes {tgt}.\n"
            "3. Keine halluzinierten oder inhaltlich fremden Zusaetze.\n"
            "4. Angemessener Stil und angemessene Terminologie.\n\n"
            f"{self._answer_block_de()}\n")

    def _build_pairwise_user_prompt(self, *, source_sentence, source_language,
                                    target_language, option_a, option_b,
                                    bt_a=None, bt_b=None) -> str:
        return self._pairwise_de(
            source_sentence=source_sentence, source_language=source_language,
            target_language=target_language, option_a=option_a, option_b=option_b)

    def _build_pairwise_user_prompt_with_comet(self, *, source_sentence, source_language,
                                               target_language, option_a, option_b,
                                               comet_a, comet_b, bt_a=None,
                                               bt_b=None) -> str:
        block = (f"\nAutomatische Qualitaetsschaetzung (referenzfreies COMET-QE, 0-100, "
                 f"hoeher ist besser):\n- Uebersetzung A: {comet_a:.1f}\n"
                 f"- Uebersetzung B: {comet_b:.1f}\n\nDiese Werte stammen von einem "
                 f"kleinen Modell und sind fehleranfaellig. Nutzen Sie sie als Hinweis, "
                 f"nicht als Antwort.\n")
        return self._pairwise_de(
            source_sentence=source_sentence, source_language=source_language,
            target_language=target_language, option_a=option_a, option_b=option_b,
            comet_block=block)


def load_bench(path: str, limit: Optional[int]) -> List[Dict[str, Any]]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if limit:
        rows = rows[:limit]
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark a judge config offline.")
    ap.add_argument("--bench", required=True, help="JSONL from --export_bench.")
    ap.add_argument("--label", default="run")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None, help="Write per-item results to this JSONL.")

    ap.add_argument("--judge_base_url", default="http://localhost:8002/v1")
    ap.add_argument("--judge_server_model", required=True)
    ap.add_argument("--judge_server_chat", action="store_true")
    ap.add_argument("--judge_tokenizer_path", default=None)
    ap.add_argument("--tokenizer_mode", choices=["auto", "slow"], default="auto")
    ap.add_argument("--judge_api_key", default="EMPTY")
    ap.add_argument("--judge_server_concurrency", type=int, default=16)
    ap.add_argument("--judge_server_request_chunk", type=int, default=4)

    ap.add_argument("--prompt_style", choices=["native", "prometheus"], default="native")
    ap.add_argument("--prompt_lang", choices=["en", "de"], default="en")
    ap.add_argument("--n_votes", type=int, default=5)
    ap.add_argument("--judge_reasoning", action="store_true")
    ap.add_argument("--judge_mqm", action="store_true")
    ap.add_argument("--judge_task_brief", action="store_true")
    ap.add_argument("--show_comet", action="store_true",
                    help="Show the CometKiwi hint (default hidden, matching --judge_hide_comet).")
    ap.add_argument("--judge_reasoning_max_new_tokens", type=int, default=256)
    ap.add_argument("--judge_temperature", type=float, default=0.7)
    ap.add_argument("--judge_top_p", type=float, default=0.9)
    ap.add_argument("--source_language", default="German")
    ap.add_argument("--target_language", default="English")
    args = ap.parse_args()

    rows = load_bench(args.bench, args.limit)
    if not rows:
        raise SystemExit("empty benchmark file")
    print(f"benchmark: {len(rows)} labelled pairs from {args.bench}")

    if args.prompt_style == "prometheus" and args.prompt_lang == "de":
        raise SystemExit("--prompt_style prometheus and --prompt_lang de are exclusive.")
    cls = (PrometheusJudge if args.prompt_style == "prometheus"
           else GermanPromptJudge if args.prompt_lang == "de"
           else CometAwareServerJudge)

    tokenizer = None
    if not args.judge_server_chat:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            args.judge_tokenizer_path or args.judge_server_model,
            trust_remote_code=True, use_fast=(args.tokenizer_mode != "slow"))

    judge = cls(
        base_url=args.judge_base_url, server_model_name=args.judge_server_model,
        tokenizer=tokenizer, use_chat=args.judge_server_chat,
        api_key=args.judge_api_key, concurrency=args.judge_server_concurrency,
        request_chunk=args.judge_server_request_chunk,
        batch_size=len(rows), temperature=args.judge_temperature, top_p=args.judge_top_p,
        max_new_tokens=8, do_sample=True, seed=0,
        vote_mode="nsample", nsample_max_seqs=64, pervote_call_cap=256,
        reasoning=args.judge_reasoning,
        reasoning_max_new_tokens=args.judge_reasoning_max_new_tokens,
        mqm=args.judge_mqm, task_brief=args.judge_task_brief, collect_traces=True,
    )

    input_data = [{"source_sentence": r["source"],
                   "source_language": args.source_language,
                   "target_language": args.target_language} for r in rows]

    print(f"judging with n_votes={args.n_votes}, style={args.prompt_style}, "
          f"lang={args.prompt_lang}, comet={'shown' if args.show_comet else 'hidden'} ...")
    K = judge.vote_counts_with_scores(
        input_data=input_data,
        current_texts=[r["current_text"] for r in rows],
        proposal_texts=[r["proposal_text"] for r in rows],
        current_comet=[r.get("comet_current", 0.0) for r in rows],
        proposal_comet=[r.get("comet_proposal", 0.0) for r in rows],
        n_votes=args.n_votes,
        show_comet=args.show_comet,
    )

    N = args.n_votes
    tally = Counter()
    per_item = []
    for r, k in zip(rows, K):
        k = int(k)
        pred = "proposal" if k > N - k else ("current" if k < N - k else "tie")
        gold = r["gold"]
        qe = r.get("qe_pred", "tie")
        tally["n"] += 1
        if pred != "tie":
            tally["judge_n"] += 1
            tally["judge_hit"] += int(pred == gold)
        else:
            tally["judge_tie"] += 1
        if qe != "tie":
            tally["qe_n"] += 1
            tally["qe_hit"] += int(qe == gold)
        if pred != "tie" and qe != "tie":
            tally["both_n"] += 1
            if pred == qe:
                tally["agree"] += 1
            else:
                tally["dis_n"] += 1
                tally["dis_judge_right"] += int(pred == gold)
                tally["dis_qe_right"] += int(qe == gold)
        per_item.append({**r, "K": k, "judge_pred": pred})

    traces = getattr(judge, "last_vote_traces", None) or []
    n_votes_total = sum(len(t) for t in traces)
    n_parse_fail = sum(1 for t in traces for v in t if v.get("choice") is None)

    def pct(h, n):
        return (100.0 * h / n) if n else float("nan")

    print(f"\n===== {args.label} =====")
    print(f"items:                 {tally['n']}   judge ties: {tally['judge_tie']}")
    if n_votes_total:
        print(f"vote parse failures:   {n_parse_fail}/{n_votes_total} "
              f"({pct(n_parse_fail, n_votes_total):.1f}%)   "
              f"<- high means the prompt/parser mismatch, NOT a bad judge")
    print(f"JUDGE  accuracy:       {pct(tally['judge_hit'], tally['judge_n']):.1f}%  "
          f"(n={tally['judge_n']})")
    print(f"COMET-QE accuracy:     {pct(tally['qe_hit'], tally['qe_n']):.1f}%  "
          f"(n={tally['qe_n']})")
    print(f"judge<->QE agreement:  {pct(tally['agree'], tally['both_n']):.1f}%  "
          f"(n={tally['both_n']})")
    print(f"--- on disagreements (n={tally['dis_n']}) ---")
    print(f"   judge right: {pct(tally['dis_judge_right'], tally['dis_n']):.1f}%   "
          f"QE right: {pct(tally['dis_qe_right'], tally['dis_n']):.1f}%")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with Path(args.out).open("w", encoding="utf-8") as f:
            for it in per_item:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        print(f"\nper-item results -> {args.out}")


if __name__ == "__main__":
    main()
