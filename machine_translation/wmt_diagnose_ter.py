"""
wmt_diagnose_ter.py
===================

Diagnose the high-TER (degenerate) final states in a Pref-MH / QUEST(-Pref) output dir.

CPU-only, no GPU / no COMET download needed: it scores the FINAL chain state per example
with sentence TER/BLEU/chrF (same selection the evaluator uses), ranks by TER, and for the
worst ones prints WHY they are bad -- empty / runaway length / repetition / wrong-language
heuristics -- plus whether the chain *started* fine and degraded, and whether the stored
self-COMET-QE rated the garbage highly (reward-hacking signal).

Usage:
    python wmt_diagnose_ter.py --dir outputs/DE_EN_llama_single_model_quest_pref_500
    python wmt_diagnose_ter.py --dir outputs/... --top_k 20 --full

Read the aggregate block first (how common each failure mode is), then the per-example
breakdowns. If the worst finals have HIGH self-COMET-QE, the reward/judge is being fooled
by degenerate text; if they are runaway-length or repetitive, it is a generation/stop-token
problem in the suffix proposal.
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from sacrebleu.metrics import BLEU, CHRF, TER

_MARKERS = ["<|im_end|>", "<|im_start|>", "</s>", "<s>"]


def clean_text(text: Any) -> str:
    if text is None:
        return ""
    s = str(text)
    for m in _MARKERS:
        s = s.replace(m, "")
    return s.strip()


def final_nonempty(outputs: List[Dict[str, Any]]) -> Optional[Tuple[int, Dict[str, Any]]]:
    """Last output row whose text is non-empty -- matches evaluate_*'s 'final' mode."""
    for pos in range(len(outputs) - 1, -1, -1):
        o = outputs[pos]
        if isinstance(o, dict) and clean_text(o.get("text", "")):
            return pos, o
    return None


def first_nonempty(outputs: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    for o in outputs:
        if isinstance(o, dict) and clean_text(o.get("text", "")):
            return o
    return None


def repetition_ratio(text: str, n: int = 4) -> float:
    """Fraction of n-grams that are duplicates (0 = none, ->1 = highly repetitive)."""
    toks = text.split()
    if len(toks) <= n:
        return 0.0
    grams = [tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)]
    counts = Counter(grams)
    dup = sum(v - 1 for v in counts.values() if v > 1)
    return dup / max(1, len(grams))


def type_token_ratio(text: str) -> float:
    toks = text.split()
    if not toks:
        return 0.0
    return len(set(toks)) / len(toks)


def degeneracy_flags(hyp: str, ref: str) -> List[str]:
    flags: List[str] = []
    h_toks = hyp.split()
    r_toks = ref.split()
    n_h, n_r = len(h_toks), max(1, len(r_toks))

    if not hyp.strip():
        flags.append("EMPTY")
    if 0 < n_h < 0.4 * n_r:
        flags.append("too_short")
    if n_h > 3.0 * n_r:
        flags.append(f"runaway_len(x{n_h / n_r:.1f})")
    if repetition_ratio(hyp) > 0.2:
        flags.append(f"repetition({repetition_ratio(hyp):.2f})")
    if n_h >= 8 and type_token_ratio(hyp) < 0.4:
        flags.append(f"low_ttr({type_token_ratio(hyp):.2f})")
    # crude prompt-leakage / meta-text heuristic
    if re.search(r"\b(translation|source|target|answer|assistant|here is|sure,)\b", hyp, re.I):
        flags.append("meta_text?")
    return flags


def load_instances(root: str) -> List[Tuple[Path, Dict[str, Any], Dict[str, Any]]]:
    root_path = Path(root)
    files = sorted(p for p in root_path.rglob("*.json") if p.is_file())
    if not files:
        raise FileNotFoundError(f"No .json files under {root}")
    out = []
    for path in files:
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        meta = payload.get("meta", {})
        for inst in payload.get("instances", []):
            out.append((path, meta, inst))
    return out


def _get_input(inst: Dict[str, Any]) -> Dict[str, Any]:
    return inst.get("inputs", inst.get("input", {}))


def _as_float(x: Any) -> Optional[float]:
    try:
        return float(x)
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Diagnose high-TER final states.")
    ap.add_argument("--dir", required=True, help="Output dir of a Pref-MH / QUEST(-Pref) run.")
    ap.add_argument("--top_k", type=int, default=15, help="How many worst-TER examples to show.")
    ap.add_argument("--ter_threshold", type=float, default=80.0,
                    help="Count finals with sent_TER above this as 'degenerate' in the summary.")
    ap.add_argument("--trunc", type=int, default=400, help="Chars to show per text (use --full for all).")
    ap.add_argument("--full", action="store_true", help="Do not truncate displayed texts.")
    args = ap.parse_args()

    bleu = BLEU(effective_order=True)
    chrf = CHRF()
    ter = TER()

    rows: List[Dict[str, Any]] = []
    n_no_final = 0

    for path, meta, inst in load_instances(args.dir):
        inp = _get_input(inst)
        outputs = inst.get("outputs", []) or []
        ref = clean_text(inp.get("reference_sentence", inp.get("reference", "")))
        src = clean_text(inp.get("source_sentence", inp.get("source", "")))

        fin = final_nonempty(outputs)
        if fin is None:
            n_no_final += 1
            continue
        fin_pos, fin_row = fin
        hyp = clean_text(fin_row.get("text", ""))

        sent_ter = ter.sentence_score(hyp, [ref]).score if ref else float("nan")
        sent_bleu = bleu.sentence_score(hyp, [ref]).score if ref else float("nan")
        sent_chrf = chrf.sentence_score(hyp, [ref]).score if ref else float("nan")

        init_row = first_nonempty(outputs)
        init_hyp = clean_text(init_row.get("text", "")) if init_row else ""
        init_ter = ter.sentence_score(init_hyp, [ref]).score if (ref and init_hyp) else float("nan")

        accepted_count = sum(
            1 for o in outputs if isinstance(o, dict) and bool(o.get("accepted", False))
        )
        n_states = sum(1 for o in outputs if isinstance(o, dict))

        # self-COMET stored during the chain (variant: comet_current; baseline: comet_current).
        final_comet = _as_float(fin_row.get("comet_current", fin_row.get("comet", None)))
        init_comet = _as_float(init_row.get("comet_current")) if init_row else None

        # last accepted proposal text (what moved the chain), for inspection.
        last_accepted_prop = ""
        last_accepted_t = None
        for o in outputs:
            if isinstance(o, dict) and bool(o.get("accepted", False)) and o.get("proposal_text"):
                last_accepted_prop = clean_text(o.get("proposal_text", ""))
                last_accepted_t = o.get("t")

        rows.append({
            "file": path.name,
            "batch_idx": meta.get("batch_idx"),
            "example_id": inp.get("dataset_index", inp.get("id", src[:40])),
            "src": src,
            "ref": ref,
            "hyp": hyp,
            "sent_ter": sent_ter,
            "sent_bleu": sent_bleu,
            "sent_chrf": sent_chrf,
            "n_hyp_tok": len(hyp.split()),
            "n_ref_tok": len(ref.split()),
            "final_t": fin_row.get("t", fin_pos),
            "n_states": n_states,
            "accepted_count": accepted_count,
            "final_comet": final_comet,
            "init_hyp": init_hyp,
            "init_ter": init_ter,
            "init_comet": init_comet,
            "last_accepted_prop": last_accepted_prop,
            "last_accepted_t": last_accepted_t,
            "flags": degeneracy_flags(hyp, ref),
        })

    if not rows:
        raise RuntimeError("No scorable instances found.")

    n = len(rows)
    degen = [r for r in rows if r["sent_ter"] >= args.ter_threshold]
    clean_rows = [r for r in rows if r["sent_ter"] < args.ter_threshold]

    def mean(xs):
        xs = [x for x in xs if x == x]  # drop nan
        return sum(xs) / len(xs) if xs else float("nan")

    flag_counts = Counter(f.split("(")[0] for r in rows for f in r["flags"])

    print("=" * 90)
    print(f"DIAGNOSTIC SUMMARY for {args.dir}")
    print("=" * 90)
    print(f"instances scored:            {n}   (skipped, no non-empty final: {n_no_final})")
    print(f"mean sent_TER (all):         {mean(r['sent_ter'] for r in rows):.2f}")
    print(f"# with TER >= {args.ter_threshold:<5.0f}:          {len(degen)}  ({100*len(degen)/n:.1f}%)")
    print(f"mean sent_TER (degenerate):  {mean(r['sent_ter'] for r in degen):.2f}")
    print(f"mean sent_TER (rest):        {mean(r['sent_ter'] for r in clean_rows):.2f}")
    print(f"mean self-COMET (degenerate):{mean(r['final_comet'] for r in degen if r['final_comet'] is not None):.4f}"
          f"   <- if HIGH, COMET-QE is fooled by garbage (reward-hacking)")
    print(f"mean self-COMET (rest):      {mean(r['final_comet'] for r in clean_rows if r['final_comet'] is not None):.4f}")
    print("failure-mode flag counts (final states):")
    for flag, c in flag_counts.most_common():
        print(f"    {flag:<16} {c}")
    # how often the chain started better than it ended
    degraded = [r for r in rows if r["init_ter"] == r["init_ter"] and r["sent_ter"] > r["init_ter"] + 10]
    print(f"chains that DEGRADED (final TER > initial TER + 10): {len(degraded)}  ({100*len(degraded)/n:.1f}%)")
    print()

    def show(t: str) -> str:
        t = t.replace("\n", " ⏎ ")
        if args.full or len(t) <= args.trunc:
            return t
        return t[: args.trunc] + f" …[+{len(t)-args.trunc} chars]"

    worst = sorted(rows, key=lambda r: (r["sent_ter"] if r["sent_ter"] == r["sent_ter"] else -1),
                   reverse=True)[: args.top_k]

    print("=" * 90)
    print(f"TOP {len(worst)} WORST-TER FINAL STATES")
    print("=" * 90)
    for rank, r in enumerate(worst, 1):
        print(f"\n#{rank}  TER={r['sent_ter']:.1f}  BLEU={r['sent_bleu']:.1f}  chrF={r['sent_chrf']:.1f}"
              f"  | ex={r['example_id']} batch={r['batch_idx']} file={r['file']}")
        print(f"    tokens: hyp={r['n_hyp_tok']} ref={r['n_ref_tok']}"
              f"  ratio={r['n_hyp_tok']/max(1,r['n_ref_tok']):.1f}"
              f"  | chain: states={r['n_states']} accepts={r['accepted_count']} final_t={r['final_t']}")
        fc = f"{r['final_comet']:.4f}" if r['final_comet'] is not None else "n/a"
        ic = f"{r['init_comet']:.4f}" if r['init_comet'] is not None else "n/a"
        print(f"    self-COMET-QE: final={fc}  initial={ic}"
              f"   | initial TER={r['init_ter']:.1f}" if r['init_ter'] == r['init_ter']
              else f"    self-COMET-QE: final={fc} initial={ic}")
        print(f"    flags: {r['flags'] or ['(none — genuinely poor translation, not degenerate)']}")
        print(f"    SOURCE:   {show(r['src'])}")
        print(f"    REFERENCE:{show(r['ref'])}")
        print(f"    INITIAL:  {show(r['init_hyp'])}")
        print(f"    FINAL:    {show(r['hyp'])}")
        if r["last_accepted_prop"] and r["last_accepted_prop"] != r["hyp"]:
            print(f"    last accepted proposal (t={r['last_accepted_t']}): {show(r['last_accepted_prop'])}")

    print("\n" + "=" * 90)
    print("HOW TO READ THIS")
    print("=" * 90)
    print(
        "- flags EMPTY / runaway_len / repetition / low_ttr  -> generation problem: the\n"
        "  suffix proposal or stop tokens are producing broken text. Fix generation\n"
        "  (stop tokens, max_new_tokens, prompt) -- not the judge.\n"
        "- degenerate finals with HIGH self-COMET-QE          -> COMET-QE is being gamed;\n"
        "  the reward/judge accepts garbage it scores highly. A stronger judge or a sanity\n"
        "  filter (length/repetition guard on proposals) helps.\n"
        "- chains that DEGRADED (final worse than initial)    -> a bad proposal was accepted\n"
        "  mid-chain; inspect the 'last accepted proposal' line.\n"
        "- flags empty AND self-COMET low                     -> genuinely hard example, not\n"
        "  a bug; nothing to fix."
    )


if __name__ == "__main__":
    main()
