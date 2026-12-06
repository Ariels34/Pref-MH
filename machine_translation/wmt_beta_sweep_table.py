"""
wmt_beta_sweep_table.py
=======================

Per-beta head-to-head table: for EVERY beta in the QUEST sweep, report QUEST's score,
Pref-MH's score, and the paired difference with a bootstrap CI -- on all four metrics.

The point is to answer the reviewer question "is your result an artefact of a badly
tuned baseline?" with a single figure: if Pref-MH's margin holds across the whole beta
range, no choice of beta rescues QUEST, and the tuning objection is closed. If it holds
only at some betas, you learn that too -- and it is much better to find out yourself.

Pref-MH is one run, so its scores are computed ONCE and reused on every row; only QUEST
changes across rows. Differences are paired per example (matched on dataset_index, with a
fallback to the source sentence, exactly like evaluate_independent_mt_mh.py).

Two protocols, same as wmt_pick_beta.py:
  * chain  -- per-example mean over chain states after burn-in (the QUEST paper's protocol)
  * final  -- last chain state only (what evaluate_independent_mt_mh.py reports)

Statistics per row: mean difference, 95% paired bootstrap CI, per-example win counts, and
a sign-flip randomization p-value. All numpy; no scipy needed.

Cost note: XCOMET reuses the same --cache as wmt_pick_beta.py / wmt_xcomet_adjudicate.py,
so if you already ran those the neural scoring is nearly free. Sentence-level TER is the
slow part on CPU; drop it with --metrics bleu,chrf,xcomet if you are impatient.

Usage:
    python wmt_beta_sweep_table.py \
        --pref_dir outputs/PREF_tower_qwen32 \
        --quest_dirs "outputs/QUEST_tower_beta*_b0" \
        --comet_model Unbabel/XCOMET-XL --comet_gpus 1 --comet_batch_size 8 \
        --cache bench/xcomet_cache.json \
        --protocol chain --burn_in 32 --chain_samples 16 \
        --csv beta_sweep.csv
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

try:
    from tqdm.auto import tqdm
except ImportError:  # tqdm ships with vllm, but never fail over a progress bar
    def tqdm(it=None, **kw):
        return it if it is not None else _NullBar()

    class _NullBar:
        def update(self, *a, **k): pass
        def set_postfix_str(self, *a, **k): pass
        def close(self): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False

_MARKERS = ["<|im_end|>", "<|im_start|>", "</s>", "<s>"]

# name -> higher_is_better
METRICS = {"bleu": True, "chrf": True, "ter": False, "xcomet": True}


def clean(t: Any) -> str:
    if t is None:
        return ""
    s = str(t)
    for m in _MARKERS:
        s = s.replace(m, "")
    return s.strip()


def find_run_jsons(d: str) -> List[Dict[str, Any]]:
    """All run payloads in a dir (one per shard, since shards share a --save_path)."""
    out = []
    for c in sorted(Path(d).glob("*.json")):
        try:
            blob = json.loads(c.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(blob, dict) and "instances" in blob and "meta" in blob:
            out.append(blob)
    return out


def load_run(d: str, burn_in: int, n_samples: int) -> Tuple[Dict[Any, Dict[str, Any]], Dict[str, Any]]:
    """-> {example_key: {src, ref, final, chain[]}}, meta"""
    blobs = find_run_jsons(d)
    if not blobs:
        raise SystemExit(f"no run json found under {d}")
    examples: Dict[Any, Dict[str, Any]] = {}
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
            kept = texts[burn_in:] if len(texts) > burn_in else texts[-1:]
            if n_samples > 0 and len(kept) > n_samples:
                step = len(kept) / float(n_samples)
                kept = [kept[min(len(kept) - 1, int(i * step))] for i in range(n_samples)]
            examples[key] = {"src": src, "ref": ref, "final": texts[-1], "chain": kept}
    return examples, blobs[0]["meta"]


# ------------------------------------------------------------------ scoring

class Scorer:
    def __init__(self, metrics: List[str], comet_model: Optional[str],
                 comet_batch_size: int, comet_gpus: int, cache_path: Optional[str]):
        self.metrics = metrics
        self.comet_model = comet_model
        self.comet_batch_size = comet_batch_size
        self.comet_gpus = comet_gpus
        self.cache_path = cache_path
        self.cache: Dict[str, float] = {}
        if cache_path and Path(cache_path).exists():
            self.cache = json.loads(Path(cache_path).read_text(encoding="utf-8"))
            print(f"loaded {len(self.cache)} cached COMET scores")
        self._comet = None
        self._lex = {}
        if {"bleu", "chrf", "ter"} & set(metrics):
            from sacrebleu.metrics import BLEU, CHRF, TER
            if "bleu" in metrics:
                self._lex["bleu"] = BLEU(effective_order=True)
            if "chrf" in metrics:
                self._lex["chrf"] = CHRF()
            if "ter" in metrics:
                self._lex["ter"] = TER()

    def _ckey(self, s, m, r):
        return json.dumps([self.comet_model, s, m, r], ensure_ascii=False)

    def comet(self, triples: List[Tuple[str, str, str]]) -> List[float]:
        need = [t for t in dict.fromkeys(triples) if self._ckey(*t) not in self.cache]
        if need:
            if self._comet is None:
                from comet import download_model, load_from_checkpoint
                print(f"loading {self.comet_model} ...")
                self._comet = load_from_checkpoint(download_model(self.comet_model))
            data = [{"src": s, "mt": m, "ref": r} for s, m, r in need]
            print(f"  scoring {len(need)} new segments with COMET ...")
            pred = self._comet.predict(data, batch_size=self.comet_batch_size,
                                       gpus=self.comet_gpus, progress_bar=True)
            scores = pred.scores if hasattr(pred, "scores") else pred["scores"]
            for t, sc in zip(need, scores):
                self.cache[self._ckey(*t)] = float(sc)
            if self.cache_path:
                Path(self.cache_path).parent.mkdir(parents=True, exist_ok=True)
                Path(self.cache_path).write_text(
                    json.dumps(self.cache, ensure_ascii=False), encoding="utf-8")
        return [self.cache[self._ckey(*t)] for t in triples]

    def lexical(self, name: str, pairs: List[Tuple[str, str]],
                desc: str = "") -> List[float]:
        # The slow one: sacrebleu scores sentence-by-sentence on CPU, and sentence TER
        # over (examples x chain_samples x betas) is the dominant cost of this script.
        m = self._lex[name]
        return [m.sentence_score(h, [r]).score
                for h, r in tqdm(pairs, desc=desc or name, unit="seg",
                                 leave=False, dynamic_ncols=True)]


def per_example_scores(examples: Dict[Any, Dict[str, Any]], keys: List[Any],
                       metric: str, protocol: str, scorer: Scorer,
                       desc: str = "") -> np.ndarray:
    """One score per example: the final state, or the mean over chain states."""
    flat_h: List[str] = []
    flat_r: List[str] = []
    flat_s: List[str] = []
    counts: List[int] = []
    for k in keys:
        e = examples[k]
        hyps = [e["final"]] if protocol == "final" else e["chain"]
        counts.append(len(hyps))
        for h in hyps:
            flat_h.append(h)
            flat_r.append(e["ref"])
            flat_s.append(e["src"])

    if metric == "xcomet":
        flat = scorer.comet(list(zip(flat_s, flat_h, flat_r)))
    else:
        flat = scorer.lexical(metric, list(zip(flat_h, flat_r)), desc=desc)

    out = np.empty(len(keys), dtype=np.float64)
    i = 0
    for j, c in enumerate(counts):
        out[j] = float(np.mean(flat[i:i + c]))
        i += c
    return out


# ------------------------------------------------------------------ stats

# Both resampling routines run in chunks rather than one big allocation: a single
# (n_resamples x n_examples) matrix is fine at 10k but grows linearly, so chunking bounds
# peak memory and gives us something to report progress against.
_RESAMPLE_CHUNK = 2000


def paired_bootstrap(diff: np.ndarray, n_boot: int, seed: int,
                     desc: str = "bootstrap") -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(diff)
    means = np.empty(n_boot, dtype=np.float64)
    done = 0
    bar = tqdm(total=n_boot, desc=desc, unit="resample", leave=False,
               dynamic_ncols=True)
    while done < n_boot:
        b = min(_RESAMPLE_CHUNK, n_boot - done)
        idx = rng.integers(0, n, size=(b, n))
        means[done:done + b] = diff[idx].mean(axis=1)
        done += b
        bar.update(b)
    bar.close()
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def randomization_p(diff: np.ndarray, n_perm: int, seed: int,
                    desc: str = "randomization") -> float:
    rng = np.random.default_rng(seed + 1)
    n = len(diff)
    obs = abs(float(diff.mean()))
    hits = 0
    done = 0
    bar = tqdm(total=n_perm, desc=desc, unit="perm", leave=False,
               dynamic_ncols=True)
    while done < n_perm:
        b = min(_RESAMPLE_CHUNK, n_perm - done)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(b, n))
        null = (diff * signs).mean(axis=1)
        hits += int((np.abs(null) >= obs).sum())
        done += b
        bar.update(b)
    bar.close()
    return float(hits) / float(n_perm)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Per-beta QUEST vs Pref-MH table with paired bootstrap CIs.")
    ap.add_argument("--pref_dir", required=True)
    ap.add_argument("--quest_dirs", required=True,
                    help="Glob of QUEST beta run dirs, e.g. 'outputs/QUEST_tower_beta*_b0'")
    ap.add_argument("--metrics", default="bleu,chrf,ter,xcomet",
                    help="Comma list from bleu,chrf,ter,xcomet. Sentence TER is the slow one.")
    ap.add_argument("--protocol", choices=["chain", "final", "both"], default="chain")
    ap.add_argument("--burn_in", type=int, default=32)
    ap.add_argument("--chain_samples", type=int, default=16)
    ap.add_argument("--comet_model", default="Unbabel/XCOMET-XL")
    ap.add_argument("--comet_batch_size", type=int, default=8)
    ap.add_argument("--comet_gpus", type=int, default=1)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--n_perm", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--baseline_label", default="QUEST",
                    help="Name for the --quest_dirs side in the printed table. Use "
                         "e.g. POINTWISE when comparing Pref-MH against the pointwise "
                         "ablation rather than against QUEST.")
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]
    bad = [m for m in metrics if m not in METRICS]
    if bad:
        raise SystemExit(f"unknown metric(s): {bad}. choose from {sorted(METRICS)}")
    protocols = ["chain", "final"] if args.protocol == "both" else [args.protocol]

    qdirs = sorted(glob.glob(args.quest_dirs))
    if not qdirs:
        raise SystemExit(f"no dirs matched {args.quest_dirs}")

    pref, pref_meta = load_run(args.pref_dir, args.burn_in, args.chain_samples)
    print(f"Pref-MH: {args.pref_dir}  ({len(pref)} examples)")

    scorer = Scorer(metrics, args.comet_model, args.comet_batch_size,
                    args.comet_gpus, args.cache)

    rows: List[Dict[str, Any]] = []
    pref_cache: Dict[Tuple[str, str, Tuple], np.ndarray] = {}

    total_units = len(qdirs) * len(protocols) * len(metrics)
    bar = tqdm(total=total_units, desc="beta x protocol x metric",
               unit="cell", dynamic_ncols=True)

    for qd in qdirs:
        quest, qmeta = load_run(qd, args.burn_in, args.chain_samples)
        beta = qmeta.get("beta")
        if beta is None:
            m = re.search(r"beta([0-9.]+)", qd)
            beta = float(m.group(1)) if m else float("nan")

        keys = [k for k in pref if k in quest]
        if not keys:
            print(f"[skip] {qd}: no overlapping examples with the Pref run")
            bar.update(len(protocols) * len(metrics))
            continue
        keys.sort(key=lambda x: (str(type(x)), x))

        for proto in protocols:
            for metric in metrics:
                bar.set_postfix_str(f"beta={beta} {proto}/{metric}")
                pk = (metric, proto, tuple(keys))
                if pk not in pref_cache:
                    pref_cache[pk] = per_example_scores(
                        pref, keys, metric, proto, scorer,
                        desc=f"Pref {proto}/{metric}")
                p_scores = pref_cache[pk]
                q_scores = per_example_scores(
                    quest, keys, metric, proto, scorer,
                    desc=f"b={beta} {proto}/{metric}")
                diff = p_scores - q_scores
                lo, hi = paired_bootstrap(diff, args.n_boot, args.seed,
                                          desc=f"b={beta} {metric} bootstrap")
                pval = randomization_p(diff, args.n_perm, args.seed,
                                       desc=f"b={beta} {metric} randomization")
                hib = METRICS[metric]
                better = diff > 0 if hib else diff < 0
                worse = diff < 0 if hib else diff > 0
                rows.append({
                    "protocol": proto, "metric": metric, "beta": beta, "dir": qd,
                    "n": len(keys),
                    "pref": float(p_scores.mean()), "quest": float(q_scores.mean()),
                    "diff": float(diff.mean()), "ci_lo": lo, "ci_hi": hi,
                    "pref_wins": int(better.sum()), "quest_wins": int(worse.sum()),
                    "p_rand": pval,
                    "sig": (lo > 0 or hi < 0),
                })
                bar.update(1)

    bar.close()

    if not rows:
        raise SystemExit("nothing computed")

    for proto in protocols:
        for metric in metrics:
            sub = [r for r in rows if r["protocol"] == proto and r["metric"] == metric]
            if not sub:
                continue
            sub.sort(key=lambda r: r["beta"])
            hib = METRICS[metric]
            arrow = "higher is better" if hib else "LOWER is better"
            print(f"\n{'=' * 78}")
            print(f"{metric.upper()}   protocol={proto}   ({arrow})   "
                  f"n={sub[0]['n']} paired examples")
            print(f"Pref-MH mean: {sub[0]['pref']:.4f}   (identical on every row -- one run)")
            bl = args.baseline_label
            print(f"\n{'beta':>7} {bl:>10} {'diff':>10} {'95% CI':>22} "
                  f"{'wins P/B':>12} {'p':>8}  ")
            for r in sub:
                mark = "*" if r["sig"] else " "
                favours = ""
                if r["sig"]:
                    good = (r["diff"] > 0) if hib else (r["diff"] < 0)
                    favours = "Pref" if good else args.baseline_label
                print(f"{r['beta']:>7} {r['quest']:>10.4f} {r['diff']:>+10.4f} "
                      f"[{r['ci_lo']:>+9.4f},{r['ci_hi']:>+9.4f}] "
                      f"{r['pref_wins']:>5}/{r['quest_wins']:<5} {r['p_rand']:>8.4f} "
                      f"{mark}{favours}")
            print("  * = 95% CI excludes 0")
            best = min(sub, key=lambda r: r["quest"] if not hib else -r["quest"])
            print(f"  {args.baseline_label}'s best beta on this metric: {best['beta']} "
                  f"({best['quest']:.4f}) -> diff there {best['diff']:+.4f} "
                  f"CI [{best['ci_lo']:+.4f},{best['ci_hi']:+.4f}]")

    if args.csv:
        import csv as _csv
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = _csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {len(rows)} rows -> {args.csv}")

    print(f"\nRead this as: if the diff stays in Pref's favour across the whole beta "
          f"range, no choice of beta rescues {args.baseline_label} and the "
          f"'untuned baseline' objection is closed.")


if __name__ == "__main__":
    main()
