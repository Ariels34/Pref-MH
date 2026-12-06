"""
wmt_pick_beta.py
================

Score a set of QUEST runs (one per beta) and pick the beta that gives the baseline its
BEST result, so the comparison against QUEST-Pref is against a tuned baseline rather than
a repo-default one.

Which metric to select on
-------------------------
Select on **reference-based XCOMET** -- the metric the paper reports and the one you
report. Do NOT select on CometKiwi (the QUEST reward): tuning the baseline on its own
reward would pick the beta that overfits the QE metric hardest, which is precisely the
failure mode you are trying to give it a fair chance to avoid.

Both QUEST evaluation protocols are printed:
  * chain_mean -- mean XCOMET over the SET of chain hypotheses after burn-in. This is what
    the QUEST paper reports (Faria et al. 2024, sec. 4: mean quality over the hypothesis
    set), and it is the number you should select on.
  * final -- XCOMET of the last chain state only. Reported alongside for reference.

Lexical diversity (1 - mean pairwise BLEU over chain samples) is optional (--diversity);
the paper's headline is a quality/diversity trade-off, so a beta that wins on quality
while collapsing diversity is worth knowing about.

Avoiding test-set tuning
------------------------
Sweep beta on ONE shard and report on the others. Selecting beta on the same data you
report on is tuning on test -- it inflates the baseline, which is conservative for you,
but a reviewer will still flag it. Use --held_out_note to remind yourself which shard the
sweep used.

Usage:
    python wmt_pick_beta.py --dirs "outputs/QUEST_tower_beta*_b3" \
        --comet_model Unbabel/XCOMET-XL --comet_gpus 1 --comet_batch_size 8 \
        --cache bench/xcomet_cache.json --burn_in 32 --chain_samples 16
"""

import argparse
import glob
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

_MARKERS = ["<|im_end|>", "<|im_start|>", "</s>", "<s>"]


def clean(t: Any) -> str:
    if t is None:
        return ""
    s = str(t)
    for m in _MARKERS:
        s = s.replace(m, "")
    return s.strip()


def find_run_json(d: str) -> Optional[Dict[str, Any]]:
    for c in sorted(Path(d).glob("*.json")):
        try:
            blob = json.loads(c.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(blob, dict) and "instances" in blob and "meta" in blob:
            return blob
    return None


def extract(blob: Dict[str, Any], burn_in: int, n_samples: int
            ) -> Tuple[List[Tuple[str, str, str]], List[Tuple[str, str, str]], List[List[str]]]:
    """-> (final triples, chain triples, per-instance chain texts) as (src, mt, ref)."""
    final: List[Tuple[str, str, str]] = []
    chain: List[Tuple[str, str, str]] = []
    per_inst: List[List[str]] = []

    for inst in blob["instances"]:
        inp = inst.get("inputs", {})
        src = clean(inp.get("source_sentence") or inp.get("source"))
        ref = clean(inp.get("reference_sentence") or inp.get("reference"))
        outs = inst.get("outputs", [])
        if not src or not ref or not outs:
            continue

        texts = [clean(o.get("text")) for o in outs]
        texts = [t for t in texts if t]
        if not texts:
            continue
        final.append((src, texts[-1], ref))

        kept = texts[burn_in:] if len(texts) > burn_in else texts[-1:]
        if n_samples > 0 and len(kept) > n_samples:
            step = len(kept) / float(n_samples)
            kept = [kept[min(len(kept) - 1, int(i * step))] for i in range(n_samples)]
        per_inst.append(kept)
        for t in kept:
            chain.append((src, t, ref))
    return final, chain, per_inst


def score(triples: List[Tuple[str, str, str]], model, cache: Dict[str, float],
          model_name: str, batch_size: int, gpus: int) -> List[float]:
    def key(s, m, r):
        return json.dumps([model_name, s, m, r], ensure_ascii=False)

    need = [t for t in dict.fromkeys(triples) if key(*t) not in cache]
    if need:
        data = [{"src": s, "mt": m, "ref": r} for s, m, r in need]
        pred = model.predict(data, batch_size=batch_size, gpus=gpus, progress_bar=True)
        scores = pred.scores if hasattr(pred, "scores") else pred["scores"]
        for t, sc in zip(need, scores):
            cache[key(*t)] = float(sc)
    return [cache[key(*t)] for t in triples]


def diversity(per_inst: List[List[str]]) -> float:
    """1 - mean pairwise BLEU across chain samples (higher = more diverse)."""
    from sacrebleu.metrics import BLEU

    bleu = BLEU(effective_order=True)
    vals = []
    for texts in per_inst:
        uniq = texts
        if len(uniq) < 2:
            continue
        tot = n = 0.0
        for i in range(len(uniq)):
            for j in range(len(uniq)):
                if i != j:
                    tot += bleu.sentence_score(uniq[i], [uniq[j]]).score
                    n += 1
        if n:
            vals.append(tot / n)
    if not vals:
        return float("nan")
    return 100.0 - (sum(vals) / len(vals))


def main() -> None:
    ap = argparse.ArgumentParser(description="Pick the best beta for the QUEST baseline.")
    ap.add_argument("--dirs", required=True,
                    help="Glob of QUEST run dirs, e.g. 'outputs/QUEST_tower_beta*_b3'")
    ap.add_argument("--comet_model", default="Unbabel/XCOMET-XL")
    ap.add_argument("--comet_batch_size", type=int, default=8)
    ap.add_argument("--comet_gpus", type=int, default=1)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--burn_in", type=int, default=32,
                    help="Drop the first N chain states (Algorithm 1's t_burning).")
    ap.add_argument("--chain_samples", type=int, default=16,
                    help="Evenly-spaced chain states to score per instance after burn-in. "
                         "0 = all (much slower).")
    ap.add_argument("--diversity", action="store_true",
                    help="Also compute 1 - mean pairwise BLEU (slow).")
    ap.add_argument("--held_out_note", default=None)
    args = ap.parse_args()

    dirs = sorted(glob.glob(args.dirs))
    if not dirs:
        raise SystemExit(f"no dirs matched {args.dirs}")

    cache: Dict[str, float] = {}
    if args.cache and Path(args.cache).exists():
        cache = json.loads(Path(args.cache).read_text(encoding="utf-8"))
        print(f"loaded {len(cache)} cached scores")

    from comet import download_model, load_from_checkpoint
    print(f"loading {args.comet_model} ...")
    model = load_from_checkpoint(download_model(args.comet_model))

    rows = []
    for d in dirs:
        blob = find_run_json(d)
        if blob is None:
            print(f"[skip] {d}: no run json")
            continue
        meta = blob["meta"]
        beta = meta.get("beta")
        if beta is None:
            m = re.search(r"beta([0-9.]+)", d)
            beta = float(m.group(1)) if m else float("nan")

        final, chain, per_inst = extract(blob, args.burn_in, args.chain_samples)
        if not final:
            print(f"[skip] {d}: no usable instances")
            continue
        print(f"\n=== {d}  (beta={beta}, {len(final)} instances, "
              f"{len(chain)} chain samples) ===")
        f_scores = score(final, model, cache, args.comet_model,
                         args.comet_batch_size, args.comet_gpus)
        c_scores = score(chain, model, cache, args.comet_model,
                         args.comet_batch_size, args.comet_gpus)
        row = {
            "dir": d, "beta": beta, "n": len(final),
            "final": sum(f_scores) / len(f_scores),
            "chain_mean": sum(c_scores) / len(c_scores),
            "steps": meta.get("steps"),
            "batch_idx": meta.get("batch_idx"),
        }
        if args.diversity:
            row["diversity"] = diversity(per_inst)
        rows.append(row)

        if args.cache:
            Path(args.cache).parent.mkdir(parents=True, exist_ok=True)
            Path(args.cache).write_text(json.dumps(cache, ensure_ascii=False),
                                        encoding="utf-8")

    if not rows:
        raise SystemExit("nothing scored")

    rows.sort(key=lambda r: r["chain_mean"], reverse=True)
    hdr = f"\n{'beta':>8} {'chain_mean':>12} {'final':>10} {'n':>5} {'shard':>6}"
    if args.diversity:
        hdr += f" {'diversity':>10}"
    print("\n" + "=" * 64)
    print(f"XCOMET oracle: {args.comet_model} | burn_in={args.burn_in} "
          f"| chain_samples={args.chain_samples}")
    print(hdr)
    for r in rows:
        line = (f"{r['beta']:>8} {r['chain_mean']:>12.4f} {r['final']:>10.4f} "
                f"{r['n']:>5} {str(r['batch_idx']):>6}")
        if args.diversity:
            line += f" {r['diversity']:>10.2f}"
        print(line)

    best = rows[0]
    print(f"\nBEST beta = {best['beta']}  (chain_mean XCOMET {best['chain_mean']:.4f})")
    print(f"  -> run this beta on ALL shards, then compare against QUEST-Pref.")
    if args.held_out_note:
        print(f"  -> {args.held_out_note}")
    print("  -> beta was selected on THIS shard; report the head-to-head on the OTHER "
          "shards, or state plainly that the baseline was tuned on the eval data.")
    spread = rows[0]["chain_mean"] - rows[-1]["chain_mean"]
    print(f"  -> spread across beta: {spread:.4f} XCOMET. If that is tiny, QUEST is "
          f"insensitive to beta here and the sweep is not what decides your result.")


if __name__ == "__main__":
    main()
