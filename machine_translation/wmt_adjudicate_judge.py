"""
wmt_adjudicate_judge.py
=======================

Adjudicate the judge's per-step decisions against the REFERENCE, from the judge-trace
JSONL written by wmt_quest_pref_mh.py (--judge_save_traces). Answers, at scale, the
questions you cannot resolve by eyeballing single examples:

  1. How often does the JUDGE's preferred candidate match the reference-preferred one?
  2. How often does COMET's preferred candidate match the reference?
  3. On JUDGE-vs-COMET disagreements, who is right more often (vs the reference)?  <- the
     "does the pairwise judge add value over the reward" number.
  4. Of the ACCEPTED moves, how many actually improved the reference score vs worsened it?
     (Are the judge's accepts good moves, or is it degrading chains?)

"Reference-preferred" is decided by a reference-based metric per candidate; default chrF
(CPU, no GPU). Swap to TER with --metric ter. For a stronger semantic anchor, re-score
with your XCOMET pipeline instead -- but chrF over many decisions is a fine first cut.

No-op steps (proposal == current) are excluded. Ties (|score diff| < --eps) are excluded
from agreement rates (nothing to be right about).

Usage:
    python wmt_adjudicate_judge.py --traces outputs/.../judge_traces_de_en_batch3.jsonl
    # compare show-COMET vs hide-COMET:
    python wmt_adjudicate_judge.py --traces show.jsonl --label_a showCOMET \
                                   --traces_b hide.jsonl --label_b hideCOMET
    # dump the disagreement cases to eyeball:
    python wmt_adjudicate_judge.py --traces show.jsonl --dump_disagreements 25
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from sacrebleu.metrics import CHRF, TER

_MARKERS = ["<|im_end|>", "<|im_start|>", "</s>", "<s>"]


def clean_text(text: Any) -> str:
    if text is None:
        return ""
    s = str(text)
    for m in _MARKERS:
        s = s.replace(m, "")
    return s.strip()


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _pref(score_proposal: float, score_current: float, eps: float,
          higher_is_better: bool) -> str:
    diff = score_proposal - score_current
    if not higher_is_better:
        diff = -diff
    if diff > eps:
        return "proposal"
    if diff < -eps:
        return "current"
    return "tie"


def adjudicate(rows: List[Dict[str, Any]], metric_name: str, eps: float,
               ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    if metric_name == "chrf":
        metric = CHRF()
        higher_is_better = True
    elif metric_name == "ter":
        metric = TER()
        higher_is_better = False
    else:
        raise ValueError(f"Unknown metric: {metric_name}")

    n_total = 0
    n_noop = 0
    n_ref_tie = 0

    judge_vs_ref_hit = judge_vs_ref_n = 0
    comet_vs_ref_hit = comet_vs_ref_n = 0
    judge_comet_agree = judge_comet_n = 0

    # disagreement (judge vs comet, both decisive) adjudicated by reference
    disagree_judge_right = disagree_comet_right = disagree_ref_tie = 0
    disagreements: List[Dict[str, Any]] = []

    # accepted moves: did they improve the reference score?
    acc_better = acc_worse = acc_tie = 0

    for r in rows:
        cur = clean_text(r.get("current_text"))
        prop = clean_text(r.get("proposal_text"))
        ref = clean_text(r.get("reference"))
        if not ref or not (cur or prop):
            continue
        n_total += 1
        if cur == prop:
            n_noop += 1
            continue

        s_cur = metric.sentence_score(cur, [ref]).score
        s_prop = metric.sentence_score(prop, [ref]).score
        ref_pref = _pref(s_prop, s_cur, eps, higher_is_better)

        K = int(r.get("K", 0))
        N = int(r.get("n_votes", 1))
        judge_pref = "proposal" if K > N - K else ("current" if K < N - K else "tie")

        cc = float(r.get("comet_current", 0.0))
        cp = float(r.get("comet_proposal", 0.0))
        comet_pref = _pref(cp, cc, 1e-6, True)

        # accepted-move quality
        if bool(r.get("accepted", False)):
            if ref_pref == "proposal":
                acc_better += 1
            elif ref_pref == "current":
                acc_worse += 1
            else:
                acc_tie += 1

        if ref_pref == "tie":
            n_ref_tie += 1
        else:
            if judge_pref != "tie":
                judge_vs_ref_n += 1
                judge_vs_ref_hit += int(judge_pref == ref_pref)
            if comet_pref != "tie":
                comet_vs_ref_n += 1
                comet_vs_ref_hit += int(comet_pref == ref_pref)

        if judge_pref != "tie" and comet_pref != "tie":
            judge_comet_n += 1
            judge_comet_agree += int(judge_pref == comet_pref)
            if judge_pref != comet_pref:
                if ref_pref == "tie":
                    disagree_ref_tie += 1
                elif judge_pref == ref_pref:
                    disagree_judge_right += 1
                elif comet_pref == ref_pref:
                    disagree_comet_right += 1
                disagreements.append({
                    "t": r.get("t"), "dataset_index": r.get("dataset_index"),
                    "judge_pref": judge_pref, "comet_pref": comet_pref,
                    "ref_pref": ref_pref, "K": K, "N": N,
                    "s_cur": round(s_cur, 2), "s_prop": round(s_prop, 2),
                    "comet_cur": round(cc, 4), "comet_prop": round(cp, 4),
                    "source": r.get("source"), "reference": ref,
                    "current_text": cur, "proposal_text": prop,
                })

    def rate(h, n):
        return (100.0 * h / n) if n else float("nan")

    summary = {
        "metric": metric_name,
        "n_logged": n_total,
        "n_noop_proposals": n_noop,
        "noop_fraction_pct": rate(n_noop, n_total),
        "n_ref_ties_excluded": n_ref_tie,
        "judge_matches_reference_pct": rate(judge_vs_ref_hit, judge_vs_ref_n),
        "judge_matches_reference_n": judge_vs_ref_n,
        "comet_matches_reference_pct": rate(comet_vs_ref_hit, comet_vs_ref_n),
        "comet_matches_reference_n": comet_vs_ref_n,
        "judge_comet_agreement_pct": rate(judge_comet_agree, judge_comet_n),
        "judge_comet_agreement_n": judge_comet_n,
        "disagreements_n": disagree_judge_right + disagree_comet_right + disagree_ref_tie,
        "on_disagreement_judge_right_pct": rate(
            disagree_judge_right, disagree_judge_right + disagree_comet_right),
        "on_disagreement_comet_right_pct": rate(
            disagree_comet_right, disagree_judge_right + disagree_comet_right),
        "on_disagreement_ref_tie": disagree_ref_tie,
        "accepted_moves_ref_better": acc_better,
        "accepted_moves_ref_worse": acc_worse,
        "accepted_moves_ref_tie": acc_tie,
        "accepted_moves_net_improving_pct": rate(acc_better, acc_better + acc_worse),
    }
    return summary, disagreements


def print_summary(label: str, s: Dict[str, Any]) -> None:
    print(f"\n===== {label}  (metric: {s['metric']}) =====")
    print(f"logged decisions:            {s['n_logged']}")
    print(f"  no-op (proposal==current): {s['n_noop_proposals']} "
          f"({s['noop_fraction_pct']:.1f}%)   <- wasted judge votes")
    print(f"  reference ties excluded:   {s['n_ref_ties_excluded']}")
    print(f"JUDGE matches reference:     {s['judge_matches_reference_pct']:.1f}%  "
          f"(n={s['judge_matches_reference_n']})")
    print(f"COMET matches reference:     {s['comet_matches_reference_pct']:.1f}%  "
          f"(n={s['comet_matches_reference_n']})")
    print(f"judge<->COMET agreement:     {s['judge_comet_agreement_pct']:.1f}%  "
          f"(n={s['judge_comet_agreement_n']})")
    print(f"--- when JUDGE and COMET DISAGREE (n={s['disagreements_n']}, "
          f"ref-ties={s['on_disagreement_ref_tie']}) ---")
    print(f"   judge right vs reference: {s['on_disagreement_judge_right_pct']:.1f}%")
    print(f"   COMET right vs reference: {s['on_disagreement_comet_right_pct']:.1f}%   "
          f"<- if judge > COMET here, the judge ADDS VALUE")
    print(f"--- ACCEPTED moves (real chain moves) ---")
    print(f"   improved reference: {s['accepted_moves_ref_better']}   "
          f"worsened: {s['accepted_moves_ref_worse']}   "
          f"tie: {s['accepted_moves_ref_tie']}")
    print(f"   net improving:      {s['accepted_moves_net_improving_pct']:.1f}%   "
          f"<- <50% means the judge's accepts are degrading chains")


def main() -> None:
    ap = argparse.ArgumentParser(description="Adjudicate judge decisions vs the reference.")
    ap.add_argument("--traces", required=True, help="judge-trace JSONL (show-COMET run).")
    ap.add_argument("--label_a", default="run")
    ap.add_argument("--traces_b", default=None, help="Optional second JSONL to compare.")
    ap.add_argument("--label_b", default="run_b")
    ap.add_argument("--metric", choices=["chrf", "ter"], default="chrf",
                    help="Reference metric per candidate. chrf (default) or ter.")
    ap.add_argument("--eps", type=float, default=1.0,
                    help="Min metric gap to call a winner (below = ref tie). Default 1.0.")
    ap.add_argument("--dump_disagreements", type=int, default=0,
                    help="Print up to K judge-vs-COMET disagreement cases from --traces.")
    args = ap.parse_args()

    rows_a = load_jsonl(args.traces)
    sum_a, disagree_a = adjudicate(rows_a, args.metric, args.eps)
    print_summary(args.label_a, sum_a)

    if args.traces_b:
        rows_b = load_jsonl(args.traces_b)
        sum_b, _ = adjudicate(rows_b, args.metric, args.eps)
        print_summary(args.label_b, sum_b)
        print("\n===== comparison =====")
        print(f"judge-matches-ref:  {args.label_a}={sum_a['judge_matches_reference_pct']:.1f}%"
              f"   {args.label_b}={sum_b['judge_matches_reference_pct']:.1f}%")
        print(f"accepts net-improving: {args.label_a}={sum_a['accepted_moves_net_improving_pct']:.1f}%"
              f"   {args.label_b}={sum_b['accepted_moves_net_improving_pct']:.1f}%")
        print("(If hide-COMET matches the reference as well as / better than show-COMET, "
              "the COMET hint is anchoring the judge, not helping it.)")

    if args.dump_disagreements > 0:
        print(f"\n===== up to {args.dump_disagreements} judge-vs-COMET disagreements ({args.label_a}) =====")
        for d in disagree_a[: args.dump_disagreements]:
            winner = ("JUDGE right" if d["judge_pref"] == d["ref_pref"]
                      else "COMET right" if d["comet_pref"] == d["ref_pref"] else "ref tie")
            print(f"\n t={d['t']} ex={d['dataset_index']}  [{winner}]  "
                  f"judge->{d['judge_pref']} (K={d['K']}/{d['N']})  "
                  f"comet->{d['comet_pref']}  ref->{d['ref_pref']}  "
                  f"({args.metric}: cur={d['s_cur']} prop={d['s_prop']} | "
                  f"comet cur={d['comet_cur']} prop={d['comet_prop']})")
            print(f"   SRC : {d['source']}")
            print(f"   REF : {d['reference']}")
            print(f"   CUR : {d['current_text']}")
            print(f"   PROP: {d['proposal_text']}")


if __name__ == "__main__":
    main()
