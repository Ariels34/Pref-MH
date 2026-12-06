"""
wmt_results_table.py
====================

The full results table for one language direction: Pref-MH as the anchor, and EVERY
baseline configuration (QUEST at each beta, Pointwise-MH at each beta) as a row, each with
its absolute score, the paired difference vs Pref-MH, a 95% bootstrap CI, and a verdict.

Why this layout
---------------
A single-beta comparison invites "you tuned the baseline badly". Showing every beta closes
that, and it also exposes the actual mechanism: on this data XCOMET flips sign with beta
(QUEST wins it when greedy, loses it when permissive) while the lexical metrics never do.
That is the metric-overfitting story, and the table makes it visible rather than asserted.

Beyond the table, two analyses are computed because they are the strongest claims and are
easy to miss by eye:

  DOMINANCE  -- is there ANY baseline configuration that beats Pref-MH on XCOMET *and* on
                at least one lexical metric? If not, no choice of beta rescues it.
  MATCHED    -- at the baseline configuration whose XCOMET is statistically TIED with
                Pref-MH, how large is the lexical gap? This is the "at equal quality by
                their own metric, we are N BLEU better" sentence.

Outputs markdown (paper-ready), LaTeX (booktabs), and a tidy CSV.

Usage:
    python wmt_results_table.py \
        --title "DE-EN" \
        --pref_dir outputs/PREF_tower_qwen32 \
        --baseline "QUEST=outputs/QUEST_tower_beta*" \
        --baseline "Pointwise=outputs/POINTWISE_tower_qwen32_deen_beta*" \
        --comet_model Unbabel/XCOMET-XL --comet_gpus 1 --comet_batch_size 8 \
        --cache bench/xcomet_cache.json \
        --protocol chain --burn_in 32 --chain_samples 16 \
        --out_prefix results_deen
"""

import argparse
import glob
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from wmt_beta_sweep_table import (  # noqa: E402
    METRICS,
    Scorer,
    clean,
    find_run_jsons,
    paired_bootstrap,
    per_example_scores,
    randomization_p,
    tqdm,
)

# metric -> (pretty name, decimals, arrow)
DISPLAY = {
    "bleu":   ("BLEU",   2, "up"),
    "chrf":   ("chrF",   2, "up"),
    "ter":    ("TER",    2, "down"),
    "xcomet": ("XCOMET", 4, "up"),
}
LEXICAL = ["bleu", "chrf", "ter"]


def load_run_full(d: str, burn_in: int, n_samples: int
                  ) -> Tuple[Dict[Any, Dict[str, Any]], Dict[str, Any], Dict[str, float]]:
    """Like wmt_beta_sweep_table.load_run but also returns chain diagnostics
    (acceptance rate, unique chain texts) which are important context for the table."""
    blobs = find_run_jsons(d)
    if not blobs:
        raise SystemExit(f"no run json found under {d}")
    examples: Dict[Any, Dict[str, Any]] = {}
    acc_rates: List[float] = []
    uniques: List[float] = []

    for blob in blobs:
        for inst in blob["instances"]:
            inp = inst.get("inputs", {})
            src = clean(inp.get("source_sentence") or inp.get("source"))
            ref = clean(inp.get("reference_sentence") or inp.get("reference"))
            key = inp.get("dataset_index")
            if key is None:
                key = src
            outs = inst.get("outputs", [])
            texts = [clean(o.get("text")) for o in outs]
            texts = [t for t in texts if t]
            if not src or not ref or not texts:
                continue

            flags = [bool(o.get("accepted", False)) for o in outs if isinstance(o, dict)]
            noops = [bool(o.get("is_noop", False)) for o in outs if isinstance(o, dict)]
            # Effective acceptance: exclude no-op proposals, which can never move the
            # chain and would otherwise deflate the rate for methods that short-circuit.
            denom = max(sum(1 for n in noops if not n) - 1, 1) if any(noops) else max(len(flags) - 1, 1)
            acc_rates.append(sum(flags[1:]) / float(denom))
            uniques.append(float(len(set(texts))))

            kept = texts[burn_in:] if len(texts) > burn_in else texts[-1:]
            if n_samples > 0 and len(kept) > n_samples:
                step = len(kept) / float(n_samples)
                kept = [kept[min(len(kept) - 1, int(i * step))] for i in range(n_samples)]
            examples[key] = {"src": src, "ref": ref, "final": texts[-1], "chain": kept}

    diag = {
        "accept_rate": float(np.mean(acc_rates)) if acc_rates else float("nan"),
        "unique_texts": float(np.mean(uniques)) if uniques else float("nan"),
    }
    return examples, blobs[0]["meta"], diag


def beta_of(meta: Dict[str, Any], d: str) -> Optional[float]:
    for k in ("beta", "judge_beta"):
        if meta.get(k) is not None:
            return float(meta[k])
    m = re.search(r"beta([0-9.]+)", d)
    return float(m.group(1).rstrip(".")) if m else None


def alloc_markers(labels: List[str]) -> Dict[str, str]:
    """One unique letter per baseline family, never colliding with 'P' (Pref) or '-'.
    Without this, a family called 'Pointwise' would also render as 'P' and the verdict
    column would be ambiguous."""
    used = {"P", "-"}
    out: Dict[str, str] = {}
    for lab in labels:
        pick = next((c for c in lab.upper() if c.isalpha() and c not in used), None)
        if pick is None:
            pick = next(c for c in "XYZ0123456789" if c not in used)
        used.add(pick)
        out[lab] = pick
    return out


def fmt_val(metric: str, v: float) -> str:
    dec = DISPLAY[metric][1]
    if metric == "xcomet":
        return f"{v:.4f}".lstrip("0") if v < 1 else f"{v:.4f}"
    return f"{v:.{dec}f}"


def fmt_ci(metric: str, lo: float, hi: float) -> str:
    if metric == "xcomet":
        f = lambda x: f"{x:+.3f}".replace("+0.", "+.").replace("-0.", "-.")
    else:
        f = lambda x: f"{x:+.2f}"
    return f"[{f(lo)}, {f(hi)}]"


def verdict(metric: str, lo: float, hi: float, baseline_initial: str) -> str:
    """P = Pref better, <initial> = baseline better, - = CI contains 0."""
    if lo <= 0.0 <= hi:
        return "-"
    higher_better = METRICS[metric]
    pref_better = (lo > 0) if higher_better else (hi < 0)
    return "P" if pref_better else baseline_initial


def main() -> None:
    ap = argparse.ArgumentParser(description="Full results table for one direction.")
    ap.add_argument("--title", default="results")
    ap.add_argument("--pref_dir", required=True)
    ap.add_argument("--pref_label", default="Pref-MH")
    ap.add_argument("--baseline", action="append", required=True,
                    help="LABEL=GLOB, repeatable. e.g. --baseline 'QUEST=outputs/QUEST_*beta*' "
                         "--baseline 'Pointwise=outputs/POINTWISE_*beta*'")
    ap.add_argument("--metrics", default="bleu,chrf,ter,xcomet")
    ap.add_argument("--protocol", choices=["chain", "final"], default="chain")
    ap.add_argument("--burn_in", type=int, default=32)
    ap.add_argument("--chain_samples", type=int, default=16)
    ap.add_argument("--comet_model", default="Unbabel/XCOMET-XL")
    ap.add_argument("--comet_batch_size", type=int, default=8)
    ap.add_argument("--comet_gpus", type=int, default=1)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--n_perm", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_prefix", default=None,
                    help="Writes <prefix>.md, <prefix>.tex and <prefix>.csv")
    args = ap.parse_args()

    metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]
    bad = [m for m in metrics if m not in METRICS]
    if bad:
        raise SystemExit(f"unknown metric(s): {bad}")

    # ---- collect baseline dirs, grouped by family ------------------------------------
    families: List[Tuple[str, List[str]]] = []
    for spec in args.baseline:
        if "=" not in spec:
            raise SystemExit(f"--baseline must be LABEL=GLOB, got: {spec}")
        label, pattern = spec.split("=", 1)
        dirs = sorted(glob.glob(pattern))
        if not dirs:
            print(f"[warn] no dirs matched {pattern} for family {label}")
            continue
        families.append((label.strip(), dirs))
    if not families:
        raise SystemExit("no baseline dirs found")
    markers = alloc_markers([lab for lab, _ in families])

    pref, pref_meta, pref_diag = load_run_full(args.pref_dir, args.burn_in, args.chain_samples)
    print(f"{args.pref_label}: {args.pref_dir}  ({len(pref)} examples)")

    scorer = Scorer(metrics, args.comet_model, args.comet_batch_size,
                    args.comet_gpus, args.cache)

    rows: List[Dict[str, Any]] = []
    pref_cache: Dict[Tuple, np.ndarray] = {}
    pref_abs: Dict[str, float] = {}

    total = sum(len(d) for _, d in families) * len(metrics)
    bar = tqdm(total=total, desc="baseline x metric", unit="cell", dynamic_ncols=True)

    for label, dirs in families:
        initial = markers[label]
        for d in dirs:
            base, bmeta, bdiag = load_run_full(d, args.burn_in, args.chain_samples)
            beta = beta_of(bmeta, d)
            keys = sorted([k for k in pref if k in base],
                          key=lambda x: (str(type(x)), x))
            if not keys:
                print(f"[skip] {d}: no overlapping examples")
                bar.update(len(metrics))
                continue

            row: Dict[str, Any] = {
                "family": label, "initial": initial, "beta": beta, "dir": d,
                "n": len(keys),
                "accept_rate": bdiag["accept_rate"], "unique_texts": bdiag["unique_texts"],
            }
            for metric in metrics:
                bar.set_postfix_str(f"{label} b={beta} {metric}")
                pk = (metric, tuple(keys))
                if pk not in pref_cache:
                    pref_cache[pk] = per_example_scores(
                        pref, keys, metric, args.protocol, scorer,
                        desc=f"Pref {metric}")
                p = pref_cache[pk]
                q = per_example_scores(base, keys, metric, args.protocol, scorer,
                                       desc=f"{label} b={beta} {metric}")
                diff = p - q
                lo, hi = paired_bootstrap(diff, args.n_boot, args.seed,
                                          desc=f"{label} b={beta} {metric} boot")
                pv = randomization_p(diff, args.n_perm, args.seed,
                                     desc=f"{label} b={beta} {metric} rand")
                row[f"{metric}_base"] = float(q.mean())
                row[f"{metric}_pref"] = float(p.mean())
                row[f"{metric}_diff"] = float(diff.mean())
                row[f"{metric}_lo"] = lo
                row[f"{metric}_hi"] = hi
                row[f"{metric}_p"] = pv
                row[f"{metric}_verdict"] = verdict(metric, lo, hi, initial)
                pref_abs[metric] = float(p.mean())
                bar.update(1)
            rows.append(row)
    bar.close()

    if not rows:
        raise SystemExit("nothing computed")
    rows.sort(key=lambda r: (r["family"], r["beta"] if r["beta"] is not None else 0.0))

    # ---------------------------------------------------------------- markdown table
    L: List[str] = []
    proto = (f"chain mean (burn-in {args.burn_in}, {args.chain_samples} samples)"
             if args.protocol == "chain" else "final chain state")
    L.append(f"## {args.title}")
    L.append("")
    L.append(f"Protocol: {proto} · n = {rows[0]['n']} paired examples · "
             f"oracle: {args.comet_model}")
    L.append("")
    anchor = " · ".join(f"{DISPLAY[m][0]} {fmt_val(m, pref_abs[m])}" for m in metrics)
    L.append(f"**{args.pref_label}** (anchor): {anchor} · "
             f"accept {pref_diag['accept_rate']:.3f} · "
             f"unique {pref_diag['unique_texts']:.1f}")
    L.append("")
    hdr = ["Baseline"] + [
        f"{DISPLAY[m][0]} {'↑' if METRICS[m] else '↓'} (Pref {fmt_val(m, pref_abs[m])})"
        for m in metrics] + ["accept", "unique"]
    L.append("| " + " | ".join(hdr) + " |")
    L.append("|" + "|".join(["---"] * len(hdr)) + "|")
    for r in rows:
        name = f"{r['family']} β={r['beta']:g}" if r["beta"] is not None else r["family"]
        cells = [name]
        for m in metrics:
            cells.append(f"{fmt_val(m, r[f'{m}_base'])} "
                         f"{fmt_ci(m, r[f'{m}_lo'], r[f'{m}_hi'])} "
                         f"{r[f'{m}_verdict']}")
        cells += [f"{r['accept_rate']:.3f}", f"{r['unique_texts']:.1f}"]
        L.append("| " + " | ".join(cells) + " |")
    L.append("")
    L.append(f"CI = 95% paired bootstrap on (Pref − baseline). "
             f"**P** = {args.pref_label} better · "
             + " · ".join(f"**{markers[lab]}** = {lab} better" for lab, _ in families)
             + " · **-** = CI contains 0.")
    L.append("")

    # ---------------------------------------------------------------- dominance
    if "xcomet" not in metrics:
        L.append("### Does any configuration dominate?")
        L.append("")
        L.append("_Skipped: needs XCOMET. Re-run with `--metrics bleu,chrf,ter,xcomet`._")
        L.append("")
        beats_xcomet, dominating = [], []
    else:
        L.append("### Does any configuration dominate?")
        L.append("")
        beats_xcomet = [r for r in rows
                        if "xcomet" in metrics and r["xcomet_verdict"] == r["initial"]]
        dominating = []
        for r in beats_xcomet:
            lex_wins = [m for m in LEXICAL if m in metrics
                        and r[f"{m}_verdict"] == r["initial"]]
            if lex_wins:
                dominating.append((r, lex_wins))
        if beats_xcomet:
            names = ", ".join(f"{r['family']} β={r['beta']:g}" for r in beats_xcomet)
            L.append(f"- Beat {args.pref_label} on XCOMET: {names}")
        else:
            L.append(f"- No configuration beats {args.pref_label} on XCOMET.")
        if dominating:
            for r, lw in dominating:
                L.append(f"- **{r['family']} β={r['beta']:g} also wins on "
                         f"{', '.join(DISPLAY[m][0] for m in lw)}** — this one is not a "
                         f"trade-off and needs addressing.")
        else:
            L.append(f"- **None of them wins any lexical metric.** No choice of β lets a "
                     f"baseline beat {args.pref_label} on both quality axes; every "
                     f"configuration is either dominated or a strict trade-off.")
        L.append("")

        # ---------------------------------------------------------------- matched quality
    if "xcomet" in metrics:
        ties = [r for r in rows if r["xcomet_verdict"] == "-"]
        L.append("### Matched-quality comparison")
        L.append("")
        if ties:
            r = min(ties, key=lambda x: abs(x["xcomet_diff"]))
            L.append(f"At **{r['family']} β={r['beta']:g}**, XCOMET is statistically "
                     f"tied ({fmt_val('xcomet', r['xcomet_base'])} vs "
                     f"{fmt_val('xcomet', pref_abs['xcomet'])}, CI "
                     f"{fmt_ci('xcomet', r['xcomet_lo'], r['xcomet_hi'])}). "
                     f"At that operating point {args.pref_label} wins:")
            L.append("")
            for m in LEXICAL:
                if m in metrics:
                    L.append(f"- {DISPLAY[m][0]}: {r[f'{m}_diff']:+.2f} "
                             f"{fmt_ci(m, r[f'{m}_lo'], r[f'{m}_hi'])} "
                             f"({r[f'{m}_verdict']})")
        else:
            L.append("No baseline configuration ties Pref-MH on XCOMET, so there is no "
                     "matched-quality operating point to report. Compare the closest "
                     "rows by hand.")
        L.append("")

    md = "\n".join(L)
    print("\n" + md)

    # ---------------------------------------------------------------- LaTeX + CSV
    if args.out_prefix:
        Path(args.out_prefix).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_prefix + ".md").write_text(md, encoding="utf-8")

        tex = ["\\begin{tabular}{l" + "c" * len(metrics) + "}", "\\toprule"]
        tex.append("Baseline & " + " & ".join(
            f"{DISPLAY[m][0]} $\\{'up' if METRICS[m] else 'down'}arrow$" for m in metrics)
            + " \\\\")
        tex.append("\\midrule")
        tex.append(f"\\textit{{{args.pref_label}}} & " + " & ".join(
            fmt_val(m, pref_abs[m]) for m in metrics) + " \\\\")
        tex.append("\\midrule")
        for r in rows:
            name = (f"{r['family']} $\\beta$={r['beta']:g}"
                    if r["beta"] is not None else r["family"])
            cells = []
            for m in metrics:
                s = (f"{fmt_val(m, r[f'{m}_base'])} "
                     f"\\tiny{{{fmt_ci(m, r[f'{m}_lo'], r[f'{m}_hi'])}}}")
                if r[f"{m}_verdict"] == "P":
                    s = "\\textbf{" + s + "}"
                cells.append(s)
            tex.append(name + " & " + " & ".join(cells) + " \\\\")
        tex += ["\\bottomrule", "\\end{tabular}"]
        Path(args.out_prefix + ".tex").write_text("\n".join(tex), encoding="utf-8")

        import csv as _csv
        with open(args.out_prefix + ".csv", "w", newline="", encoding="utf-8") as f:
            w = _csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {args.out_prefix}.md / .tex / .csv")


if __name__ == "__main__":
    main()
