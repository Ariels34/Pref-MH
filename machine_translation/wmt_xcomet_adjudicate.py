"""
wmt_xcomet_adjudicate.py
========================

Re-adjudicate judge decisions using the metric you are ACTUALLY EVALUATED ON
(reference-based XCOMET), instead of chrF.

Why this exists
---------------
`wmt_adjudicate_judge.py` scores each candidate with chrF (surface n-gram overlap).
But the paper's headline number is reference-based XCOMET. "The judge is worse than
CometKiwi at predicting chrF" is not the question. The question is:

    On the decisions where the judge and CometKiwi disagree, whose pick scores
    higher under reference-based XCOMET -- the metric that decides the paper?

This script answers that, and reports the chrF-oracle numbers side by side so you can
see how much the oracle choice mattered.

It also does two things the chrF version cannot:

  * STRATIFIES BY GAP SIZE. Most suffix proposals are tiny local edits where the
    reference gap is noise and nobody has real signal. Accuracy on near-ties tells you
    nothing. The number that matters is accuracy on decisions with a LARGE oracle gap,
    because those are the ones that move the final chain state.

  * EXPORTS A FROZEN OFFLINE BENCHMARK (--export_bench). Decisive pairs with their
    oracle labels, as a standalone JSONL. You can then iterate on judge prompts and
    judge models against that file in MINUTES, with no MCMC sampling at all, instead
    of burning a multi-hour chain run per prompt variant.

Caveat you should state in the paper: XCOMET and CometKiwi are the same model family
trained on overlapping human data (WMT DA/MQM). An XCOMET oracle is therefore
STRUCTURALLY FAVOURABLE to a CometKiwi reward -- they share inductive biases. Beating
CometKiwi under an XCOMET oracle is a strictly harder test than it looks. Reporting
both oracles (XCOMET + chrF) is the honest presentation, since they fail differently.

Usage
-----
    # main run: oracle = reference-based XCOMET
    python wmt_xcomet_adjudicate.py \
        --traces outputs/RUN/judge_traces_de_en_batch3.jsonl \
        --comet_model Unbabel/XCOMET-XL --comet_gpus 1 --comet_batch_size 8

    # several shards at once, and export the offline judge benchmark
    python wmt_xcomet_adjudicate.py \
        --traces outputs/RUN/judge_traces_*.jsonl \
        --comet_model Unbabel/XCOMET-XL \
        --export_bench bench/judge_bench_de_en.jsonl --bench_min_gap 0.05

    # cache scores so re-running the analysis is free
    python wmt_xcomet_adjudicate.py --traces ... --cache bench/xcomet_cache.json
"""

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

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


# ---------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------

def score_with_comet(
    triples: List[Tuple[str, str, str]],
    comet_model: str,
    batch_size: int,
    gpus: int,
) -> List[float]:
    """triples = [(src, mt, ref), ...] -> reference-based COMET/XCOMET scores."""
    from comet import download_model, load_from_checkpoint

    print(f"Loading COMET model: {comet_model}")
    model_path = download_model(comet_model)
    model = load_from_checkpoint(model_path)

    data = [{"src": s, "mt": m, "ref": r} for s, m, r in triples]
    print(f"Scoring {len(data)} (src, mt, ref) triples...")
    pred = model.predict(data, batch_size=batch_size, gpus=gpus, progress_bar=True)

    if hasattr(pred, "scores"):
        scores = pred.scores
    elif isinstance(pred, dict) and "scores" in pred:
        scores = pred["scores"]
    else:
        scores = pred[0] if isinstance(pred, (tuple, list)) else pred
    return [float(x) for x in scores]


def chrf_scores(pairs: List[Tuple[str, str]]) -> List[float]:
    """pairs = [(hyp, ref), ...] -> sentence chrF."""
    from sacrebleu.metrics import CHRF

    metric = CHRF()
    return [metric.sentence_score(h, [r]).score for h, r in pairs]


# ---------------------------------------------------------------------
# Adjudication
# ---------------------------------------------------------------------

def _pref(s_prop: float, s_cur: float, eps: float) -> str:
    d = s_prop - s_cur
    if d > eps:
        return "proposal"
    if d < -eps:
        return "current"
    return "tie"


def build_decisions(paths: List[str]) -> List[Dict[str, Any]]:
    """Load traces, drop no-ops, keep one record per (source, cur, prop) decision."""
    seen = set()
    out: List[Dict[str, Any]] = []
    n_rows = n_noop = 0
    for p in paths:
        for r in load_jsonl(p):
            cur = clean_text(r.get("current_text"))
            prop = clean_text(r.get("proposal_text"))
            ref = clean_text(r.get("reference"))
            src = clean_text(r.get("source"))
            if not ref or not src or not (cur or prop):
                continue
            n_rows += 1
            if cur == prop:
                n_noop += 1
                continue
            key = (src, cur, prop)
            if key in seen:
                continue
            seen.add(key)

            K = int(r.get("K", 0))
            N = int(r.get("n_votes", 0)) or max(K, 1)
            out.append({
                "t": r.get("t"),
                "dataset_index": r.get("dataset_index"),
                "source": src,
                "reference": ref,
                "current_text": cur,
                "proposal_text": prop,
                "comet_current": float(r.get("comet_current", 0.0)),
                "comet_proposal": float(r.get("comet_proposal", 0.0)),
                "K": K,
                "n_votes": N,
                "accepted": bool(r.get("accepted", False)),
            })
    print(f"loaded {n_rows} logged rows | no-ops dropped: {n_noop} "
          f"({100.0 * n_noop / max(n_rows, 1):.1f}%) | unique decisions: {len(out)}")
    return out


def adjudicate(decisions: List[Dict[str, Any]], oracle_key: str, eps: float,
               qe_eps: float = 1e-6) -> Dict[str, Any]:
    """Compare judge and CometKiwi against `oracle_key` ({oracle}_cur / _prop)."""
    j_hit = j_n = c_hit = c_n = 0
    agree = agree_n = 0
    dis_j = dis_c = dis_tie = 0
    acc_better = acc_worse = 0
    n_tie = 0

    # stratified by |oracle gap|
    bins = [(eps, 0.05), (0.05, 0.10), (0.10, float("inf"))]
    strat = {i: {"j_hit": 0, "j_n": 0, "c_hit": 0, "c_n": 0} for i in range(len(bins))}

    for d in decisions:
        o_cur = d[f"{oracle_key}_cur"]
        o_prop = d[f"{oracle_key}_prop"]
        o_pref = _pref(o_prop, o_cur, eps)
        gap = abs(o_prop - o_cur)

        K, N = d["K"], d["n_votes"]
        j_pref = "proposal" if K > N - K else ("current" if K < N - K else "tie")
        c_pref = _pref(d["comet_proposal"], d["comet_current"], qe_eps)

        if d["accepted"]:
            if o_pref == "proposal":
                acc_better += 1
            elif o_pref == "current":
                acc_worse += 1

        if o_pref == "tie":
            n_tie += 1
        else:
            b = next(i for i, (lo, hi) in enumerate(bins) if lo <= gap < hi) \
                if gap >= eps else None
            if j_pref != "tie":
                j_n += 1
                hit = int(j_pref == o_pref)
                j_hit += hit
                if b is not None:
                    strat[b]["j_n"] += 1
                    strat[b]["j_hit"] += hit
            if c_pref != "tie":
                c_n += 1
                hit = int(c_pref == o_pref)
                c_hit += hit
                if b is not None:
                    strat[b]["c_n"] += 1
                    strat[b]["c_hit"] += hit

        if j_pref != "tie" and c_pref != "tie":
            agree_n += 1
            if j_pref == c_pref:
                agree += 1
            elif o_pref == "tie":
                dis_tie += 1
            elif j_pref == o_pref:
                dis_j += 1
            else:
                dis_c += 1

    def rate(h, n):
        return (100.0 * h / n) if n else float("nan")

    return {
        "oracle": oracle_key,
        "eps": eps,
        "n_decisions": len(decisions),
        "n_oracle_ties": n_tie,
        "judge_pct": rate(j_hit, j_n), "judge_n": j_n,
        "qe_pct": rate(c_hit, c_n), "qe_n": c_n,
        "agreement_pct": rate(agree, agree_n), "agreement_n": agree_n,
        "dis_n": dis_j + dis_c + dis_tie,
        "dis_judge_pct": rate(dis_j, dis_j + dis_c),
        "dis_qe_pct": rate(dis_c, dis_j + dis_c),
        "dis_decisive_n": dis_j + dis_c,
        "dis_oracle_ties": dis_tie,
        "acc_net_improving_pct": rate(acc_better, acc_better + acc_worse),
        "acc_better": acc_better, "acc_worse": acc_worse,
        "strat": [
            {"lo": bins[i][0], "hi": bins[i][1],
             "judge_pct": rate(strat[i]["j_hit"], strat[i]["j_n"]), "judge_n": strat[i]["j_n"],
             "qe_pct": rate(strat[i]["c_hit"], strat[i]["c_n"]), "qe_n": strat[i]["c_n"]}
            for i in range(len(bins))
        ],
    }


def print_summary(label: str, s: Dict[str, Any]) -> None:
    print(f"\n===== {label}   (oracle: {s['oracle']}, eps={s['eps']}) =====")
    print(f"decisions (no-ops removed):  {s['n_decisions']}   "
          f"oracle ties excluded: {s['n_oracle_ties']}")
    print(f"JUDGE   matches oracle:      {s['judge_pct']:.1f}%  (n={s['judge_n']})")
    print(f"COMET-QE matches oracle:     {s['qe_pct']:.1f}%  (n={s['qe_n']})")
    print(f"judge <-> QE agreement:      {s['agreement_pct']:.1f}%  (n={s['agreement_n']})")
    print(f"--- on DISAGREEMENTS (n={s['dis_n']}, oracle-ties={s['dis_oracle_ties']}, "
          f"decisive={s['dis_decisive_n']}) ---")
    print(f"   judge right: {s['dis_judge_pct']:.1f}%     "
          f"QE right: {s['dis_qe_pct']:.1f}%   <- judge > QE here means it ADDS VALUE")
    print(f"--- by ORACLE GAP SIZE (accuracy on decisions that actually matter) ---")
    for b in s["strat"]:
        hi = "inf" if b["hi"] == float("inf") else f"{b['hi']:.2f}"
        print(f"   gap [{b['lo']:.2f},{hi}):  judge {b['judge_pct']:.1f}% "
              f"(n={b['judge_n']})   QE {b['qe_pct']:.1f}% (n={b['qe_n']})")
    print(f"--- ACCEPTED moves ---")
    print(f"   improved oracle: {s['acc_better']}   worsened: {s['acc_worse']}   "
          f"net-improving: {s['acc_net_improving_pct']:.1f}%")


# ---------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Adjudicate judge vs COMET-QE using reference-based XCOMET as oracle.")
    ap.add_argument("--traces", nargs="+", required=True,
                    help="One or more judge-trace JSONL files (globs OK via shell).")
    ap.add_argument("--label", default="run")
    ap.add_argument("--comet_model", default="Unbabel/XCOMET-XL",
                    help="Reference-based oracle. Use the SAME model as your final eval.")
    ap.add_argument("--comet_batch_size", type=int, default=8)
    ap.add_argument("--comet_gpus", type=int, default=1)
    ap.add_argument("--eps", type=float, default=0.02,
                    help="Min XCOMET gap to call a winner. Default 0.02.")
    ap.add_argument("--also_chrf", action="store_true",
                    help="Also report the chrF-oracle numbers for comparison.")
    ap.add_argument("--chrf_eps", type=float, default=1.0)
    ap.add_argument("--cache", default=None,
                    help="JSON file caching XCOMET scores keyed by (src,mt,ref).")
    ap.add_argument("--export_bench", default=None,
                    help="Write decisive pairs + oracle labels as an offline judge benchmark.")
    ap.add_argument("--bench_min_gap", type=float, default=0.05,
                    help="Only export pairs with an XCOMET gap >= this. Default 0.05.")
    ap.add_argument("--dump_disagreements", type=int, default=0)
    args = ap.parse_args()

    decisions = build_decisions(args.traces)
    if not decisions:
        raise SystemExit("No usable decisions found in the traces.")

    # ---- oracle scores (with cache) ----
    cache: Dict[str, float] = {}
    if args.cache and Path(args.cache).exists():
        cache = json.loads(Path(args.cache).read_text(encoding="utf-8"))
        print(f"loaded {len(cache)} cached scores from {args.cache}")

    def ckey(src: str, mt: str, ref: str) -> str:
        return json.dumps([args.comet_model, src, mt, ref], ensure_ascii=False)

    need: List[Tuple[str, str, str]] = []
    for d in decisions:
        for side in ("current_text", "proposal_text"):
            k = ckey(d["source"], d[side], d["reference"])
            if k not in cache:
                need.append((d["source"], d[side], d["reference"]))
    need = list(dict.fromkeys(need))

    if need:
        scores = score_with_comet(need, args.comet_model, args.comet_batch_size,
                                  args.comet_gpus)
        for (s, m, r), sc in zip(need, scores):
            cache[ckey(s, m, r)] = sc
        if args.cache:
            Path(args.cache).parent.mkdir(parents=True, exist_ok=True)
            Path(args.cache).write_text(json.dumps(cache, ensure_ascii=False),
                                        encoding="utf-8")
            print(f"cached {len(cache)} scores -> {args.cache}")
    else:
        print("all scores served from cache; no GPU work needed.")

    for d in decisions:
        d["xcomet_cur"] = cache[ckey(d["source"], d["current_text"], d["reference"])]
        d["xcomet_prop"] = cache[ckey(d["source"], d["proposal_text"], d["reference"])]

    summary = adjudicate(decisions, "xcomet", args.eps)
    print_summary(f"{args.label}  [XCOMET oracle = your eval metric]", summary)

    if args.also_chrf:
        hyps = [(d["current_text"], d["reference"]) for d in decisions] + \
               [(d["proposal_text"], d["reference"]) for d in decisions]
        cs = chrf_scores(hyps)
        n = len(decisions)
        for i, d in enumerate(decisions):
            d["chrf_cur"] = cs[i]
            d["chrf_prop"] = cs[n + i]
        s2 = adjudicate(decisions, "chrf", args.chrf_eps)
        print_summary(f"{args.label}  [chrF oracle - for comparison only]", s2)
        print("\n(If the two oracles disagree about who wins, the oracle choice was "
              "driving your conclusion, not the judge.)")

    # ---- offline judge benchmark ----
    if args.export_bench:
        out = Path(args.export_bench)
        out.parent.mkdir(parents=True, exist_ok=True)
        kept = 0
        with out.open("w", encoding="utf-8") as f:
            for d in decisions:
                gap = d["xcomet_prop"] - d["xcomet_cur"]
                if abs(gap) < args.bench_min_gap:
                    continue
                f.write(json.dumps({
                    "dataset_index": d["dataset_index"], "t": d["t"],
                    "source": d["source"], "reference": d["reference"],
                    "current_text": d["current_text"], "proposal_text": d["proposal_text"],
                    "xcomet_cur": d["xcomet_cur"], "xcomet_prop": d["xcomet_prop"],
                    "xcomet_gap": gap,
                    "gold": "proposal" if gap > 0 else "current",
                    "comet_current": d["comet_current"],
                    "comet_proposal": d["comet_proposal"],
                    "qe_pred": _pref(d["comet_proposal"], d["comet_current"], 1e-6),
                }, ensure_ascii=False) + "\n")
                kept += 1
        print(f"\nexported offline judge benchmark: {out}  ({kept} labelled pairs, "
              f"|gap| >= {args.bench_min_gap})")
        print("Iterate judge prompts/models against THIS file -- no MCMC needed.")

    if args.dump_disagreements > 0:
        print(f"\n===== up to {args.dump_disagreements} judge-vs-QE disagreements "
              f"(XCOMET oracle) =====")
        shown = 0
        for d in decisions:
            K, N = d["K"], d["n_votes"]
            j = "proposal" if K > N - K else ("current" if K < N - K else "tie")
            c = _pref(d["comet_proposal"], d["comet_current"], 1e-6)
            o = _pref(d["xcomet_prop"], d["xcomet_cur"], args.eps)
            if j == "tie" or c == "tie" or j == c or o == "tie":
                continue
            who = "JUDGE right" if j == o else "QE right"
            print(f"\n t={d['t']} ex={d['dataset_index']}  [{who}]  judge->{j} "
                  f"(K={K}/{N})  QE->{c}  oracle->{o}")
            print(f"   xcomet cur={d['xcomet_cur']:.4f} prop={d['xcomet_prop']:.4f} | "
                  f"QE cur={d['comet_current']:.4f} prop={d['comet_proposal']:.4f}")
            print(f"   SRC : {d['source']}")
            print(f"   REF : {d['reference']}")
            print(f"   CUR : {d['current_text']}")
            print(f"   PROP: {d['proposal_text']}")
            shown += 1
            if shown >= args.dump_disagreements:
                break


if __name__ == "__main__":
    main()
