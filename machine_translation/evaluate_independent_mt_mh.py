import argparse
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Set

import numpy as np
import pandas as pd
from tqdm import tqdm
from sacrebleu.metrics import BLEU, CHRF, TER

from typing import Union


# ---------------------------------------------------------------------
# Loading / normalization
# ---------------------------------------------------------------------

def find_json_files(root: str) -> List[Path]:
    root_path = Path(root)
    if not root_path.exists():
        raise FileNotFoundError(f"Directory not found: {root}")
    files = sorted(p for p in root_path.rglob("*.json") if p.is_file())
    if not files:
        raise FileNotFoundError(f"No .json files found under: {root}")
    return files


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def get_instance_input(inst: Dict[str, Any]) -> Dict[str, Any]:
    if "inputs" in inst:
        return inst["inputs"]
    if "input" in inst:
        return inst["input"]
    raise KeyError(f"Instance has neither 'inputs' nor 'input': keys={list(inst.keys())}")


def get_instance_outputs(inst: Dict[str, Any]) -> List[Dict[str, Any]]:
    outputs = inst.get("outputs", [])
    if outputs is None:
        outputs = []
    if not isinstance(outputs, list):
        raise TypeError(f"Instance outputs must be a list, got {type(outputs)}")
    return outputs


def clean_text(text: Any) -> str:
    if text is None:
        return ""
    text = str(text)
    for tok in ["<|im_end|>", "<|im_start|>", "</s>", "<s>"]:
        text = text.replace(tok, "")
    return text.strip()


def nonempty_outputs(outputs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [o for o in outputs if isinstance(o, dict) and clean_text(o.get("text", ""))]


def select_outputs_for_eval(
    outputs: List[Dict[str, Any]],
    eval_mode: str,
    tail_k: int,
) -> List[Tuple[int, Dict[str, Any]]]:
    """
    Returns list of (chain_position, output_dict).

    chain_position is the index in the original outputs list. This lets you
    identify which tail state was scored.
    """
    valid = []
    for pos, o in enumerate(outputs):
        if isinstance(o, dict) and clean_text(o.get("text", "")):
            valid.append((pos, o))

    if not valid:
        return []

    if eval_mode == "final":
        return [valid[-1]]

    if eval_mode == "tail":
        if tail_k <= 0:
            raise ValueError("tail_k must be positive when eval_mode='tail'.")
        return valid[-tail_k:]

    raise ValueError(f"Unsupported eval_mode: {eval_mode}")


def infer_method(meta: Dict[str, Any], forced_method: str) -> str:
    if forced_method:
        return forced_method
    for key in ["method", "variant"]:
        v = meta.get(key)
        if v:
            v = str(v)
            if "pointwise" in v.lower():
                return "pointwise_mh"
            if "pref" in v.lower() or "pairwise" in v.lower():
                return "pref_mh"
            return v
    return "unknown"


def parse_batch_idx_from_path(path: Path) -> Optional[int]:
    name = str(path)
    patterns = [
        r"batch_idx[_\-]?(\d+)",
        r"batch[_\-]?(\d+)",
        r"\bb[_\-]?(\d+)\b",
    ]
    for pat in patterns:
        m = re.search(pat, name, flags=re.IGNORECASE)
        if m:
            return int(m.group(1))
    return None


def get_batch_idx(meta: Dict[str, Any], path: Path) -> Optional[int]:
    for key in ["batch_idx", "batch_index", "shard_idx", "shard_index"]:
        if key in meta and meta[key] is not None:
            return int(meta[key])
    return parse_batch_idx_from_path(path)


def flatten_experiment_dir(
    root: str,
    forced_method: str,
    eval_mode: str,
    tail_k: int,
    allowed_batch_indices: Optional[Set[int]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Returns:
      rows: one row per evaluated chain state. In final mode, one per example.
            In tail mode, up to tail_k per example.
      chain_rows: one row per example with chain-level diagnostics.
    """
    rows: List[Dict[str, Any]] = []
    chain_rows: List[Dict[str, Any]] = []

    for path in find_json_files(root):
        payload = load_json(path)
        meta = payload.get("meta", {})
        batch_idx = get_batch_idx(meta, path)

        if allowed_batch_indices is not None:
            if batch_idx is None:
                print(f"[warning] Could not infer batch_idx for {path}; skipping because batch filtering is active.")
                continue
            if batch_idx not in allowed_batch_indices:
                continue

        method = infer_method(meta, forced_method)
        instances = payload.get("instances", [])

        for inst_idx, inst in enumerate(instances):
            inp = get_instance_input(inst)
            outputs = get_instance_outputs(inst)
            selected = select_outputs_for_eval(outputs, eval_mode=eval_mode, tail_k=tail_k)

            source = inp.get("source_sentence", inp.get("source", ""))
            reference = inp.get("reference_sentence", inp.get("reference", ""))
            src_lang = inp.get("source_language", "")
            tgt_lang = inp.get("target_language", "")

            example_id = (
                inp.get("id")
                or inp.get("idx")
                or inp.get("example_idx")
                or inp.get("source_sentence")
                or f"{path.stem}::{inst_idx}"
            )

            accepted_flags = [
                bool(o.get("accepted", o.get("accept", False)))
                for o in outputs
                if isinstance(o, dict)
            ]
            attempted_steps = len([o for o in outputs if isinstance(o, dict)])
            accepted_count = int(sum(accepted_flags))
            accept_rate = accepted_count / attempted_steps if attempted_steps > 0 else np.nan
            unique_texts = len(set(clean_text(o.get("text", "")) for o in outputs if isinstance(o, dict)))

            chain_rows.append({
                "method": method,
                "file": str(path),
                "batch_idx": batch_idx,
                "example_id": example_id,
                "instance_idx": inst_idx,
                "num_outputs": attempted_steps,
                "accepted_count": accepted_count,
                "accept_rate": accept_rate,
                "unique_chain_texts": unique_texts,
                "all_texts": [clean_text(o.get("text", "")) for o in outputs if isinstance(o, dict)],
            })

            for selected_idx, (chain_position, o) in enumerate(selected):
                text = clean_text(o.get("text", ""))
                t_val = o.get("t", o.get("step", chain_position))

                # In final mode this is 0. In tail mode this is 0..K-1 within the selected tail.
                eval_sample_idx = selected_idx
                # Negative index relative to the selected tail end: -1 final, -2 second-to-last, etc.
                reverse_tail_rank = len(selected) - selected_idx

                row = {
                    "method": method,
                    "file": str(path),
                    "batch_idx": batch_idx,
                    "example_id": example_id,
                    "instance_idx": inst_idx,
                    "eval_mode": eval_mode,
                    "tail_k_requested": tail_k if eval_mode == "tail" else 1,
                    "tail_k_available": len(selected),
                    "eval_sample_idx": eval_sample_idx,
                    "reverse_tail_rank": reverse_tail_rank,
                    "chain_position": chain_position,
                    "t": t_val,
                    "source_language": src_lang,
                    "target_language": tgt_lang,
                    "source": source,
                    "reference": reference,
                    "translation": text,
                    "num_outputs": attempted_steps,
                    "accepted_count": accepted_count,
                    "accept_rate": accept_rate,
                    "unique_chain_texts": unique_texts,
                }

                # Carry through useful diagnostics for the scored state.
                for k in [
                    "K",
                    "effective_votes",
                    "dropped_votes",
                    "pref_factor",
                    "pointwise_score",
                    "proposal_pointwise_score",
                    "score_delta",
                    "accept_prob",
                    "accepted",
                ]:
                    if k in o:
                        row[k] = o[k]

                rows.append(row)

    return rows, chain_rows


# ---------------------------------------------------------------------
# Text metrics
# ---------------------------------------------------------------------

def add_sacrebleu_metrics(df: pd.DataFrame) -> pd.DataFrame:
    bleu = BLEU(effective_order=True)
    chrf = CHRF()
    ter = TER()

    bleu_scores = []
    chrf_scores = []
    ter_scores = []

    for hyp, ref in tqdm(
        zip(df["translation"].tolist(), df["reference"].tolist()),
        total=len(df),
        desc="sentence BLEU/chrF/TER",
    ):
        hyp = clean_text(hyp)
        ref = clean_text(ref)
        bleu_scores.append(bleu.sentence_score(hyp, [ref]).score)
        chrf_scores.append(chrf.sentence_score(hyp, [ref]).score)
        ter_scores.append(ter.sentence_score(hyp, [ref]).score)

    df = df.copy()
    df["sent_bleu"] = bleu_scores
    df["sent_chrf"] = chrf_scores
    df["sent_ter"] = ter_scores
    return df


def compute_corpus_metrics(group: pd.DataFrame) -> Dict[str, float]:
    bleu = BLEU(effective_order=True)
    chrf = CHRF()
    ter = TER()

    hyps = [clean_text(x) for x in group["translation"].tolist()]
    refs = [clean_text(x) for x in group["reference"].tolist()]

    return {
        "corpus_bleu": bleu.corpus_score(hyps, [refs]).score,
        "corpus_chrf": chrf.corpus_score(hyps, [refs]).score,
        "corpus_ter": ter.corpus_score(hyps, [refs]).score,
    }


# ---------------------------------------------------------------------
# Optional COMET / XCOMET
# ---------------------------------------------------------------------

def try_add_comet_scores(
    df: pd.DataFrame,
    comet_model: Optional[str],
    comet_batch_size: int,
    gpus: int,
) -> pd.DataFrame:
    if not comet_model:
        return df

    try:
        from comet import download_model, load_from_checkpoint
    except Exception as e:
        raise RuntimeError(
            "COMET scoring requested, but `comet` could not be imported. "
            "Install with: pip install unbabel-comet"
        ) from e

    print(f"Loading COMET model: {comet_model}")
    model_path = download_model(comet_model)
    model = load_from_checkpoint(model_path)

    data = [
        {
            "src": clean_text(src),
            "mt": clean_text(mt),
            "ref": clean_text(ref),
        }
        for src, mt, ref in zip(
            df["source"].tolist(),
            df["translation"].tolist(),
            df["reference"].tolist(),
        )
    ]

    print(f"Running COMET/XCOMET on {len(data)} translations...")
    pred = model.predict(
        data,
        batch_size=comet_batch_size,
        gpus=gpus,
        progress_bar=True,
    )

    if hasattr(pred, "scores"):
        scores = pred.scores
    elif isinstance(pred, dict) and "scores" in pred:
        scores = pred["scores"]
    else:
        scores = pred[0] if isinstance(pred, (tuple, list)) else pred

    df = df.copy()
    df["comet"] = [float(x) for x in scores]
    return df


# ---------------------------------------------------------------------
# Diversity over chain states
# ---------------------------------------------------------------------

def pairwise_bleu_distance_matrix(texts: List[str], max_states: Optional[int] = None) -> List[List[float]]:
    texts = [clean_text(t) for t in texts if clean_text(t)]
    if max_states is not None and max_states > 0 and len(texts) > max_states:
        texts = texts[-max_states:]
    if not texts:
        return [[0.0]]

    bleu = BLEU(effective_order=True)
    n = len(texts)
    mat = np.zeros((n, n), dtype=np.float32)

    if n <= 1:
        return mat.tolist()

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            sim = bleu.sentence_score(texts[i], [texts[j]]).score / 100.0
            mat[i, j] = 1.0 - sim

    return mat.tolist()


def nondiag_mean(mat: List[List[float]]) -> float:
    arr = np.array(mat, dtype=np.float64)
    if arr.size == 0 or arr.shape[0] <= 1:
        return 0.0
    mask = ~np.eye(arr.shape[0], dtype=bool)
    return float(arr[mask].mean())


def compute_chain_diversity(chain_rows: List[Dict[str, Any]], diversity_last_k: Optional[int]) -> pd.DataFrame:
    rows = []
    for r in tqdm(chain_rows, desc="pairwise chain diversity"):
        mat = pairwise_bleu_distance_matrix(r["all_texts"], max_states=diversity_last_k)
        rows.append({
            "method": r["method"],
            "file": r["file"],
            "batch_idx": r.get("batch_idx"),
            "example_id": r["example_id"],
            "instance_idx": r["instance_idx"],
            "diversity_last_k": diversity_last_k,
            "pairwise_bleu_repr": json.dumps(mat),
            "pairwise_bleu_nondiagmean": nondiag_mean(mat),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# Summary / paired comparison
# ---------------------------------------------------------------------

def summarize_sample_level(df: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [
        "sent_bleu",
        "sent_chrf",
        "sent_ter",
        "comet",
        "accept_rate",
        "accepted_count",
        "unique_chain_texts",
    ]
    metric_cols = [c for c in metric_cols if c in df.columns]

    rows = []
    for method, g in df.groupby("method"):
        row = {
            "method": method,
            "n_scored_translations": len(g),
            "n_unique_examples": g["example_id"].nunique(),
        }
        row.update(compute_corpus_metrics(g))

        for c in metric_cols:
            vals = pd.to_numeric(g[c], errors="coerce")
            n = int(vals.notna().sum())
            row[f"{c}_mean"] = float(vals.mean())
            row[f"{c}_std"] = float(vals.std(ddof=1)) if n > 1 else 0.0
            row[f"{c}_se_naive"] = float(vals.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0

        rows.append(row)

    return pd.DataFrame(rows).sort_values("method")


def per_example_mean(df: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [
        "sent_bleu",
        "sent_chrf",
        "sent_ter",
        "comet",
        "accept_rate",
        "accepted_count",
        "unique_chain_texts",
    ]
    metric_cols = [c for c in metric_cols if c in df.columns]

    keep_first_cols = [
        "source",
        "reference",
        "source_language",
        "target_language",
        "file",
        "batch_idx",
        "eval_mode",
        "tail_k_requested",
        "tail_k_available",
    ]
    keep_first_cols = [c for c in keep_first_cols if c in df.columns]

    agg = {c: "mean" for c in metric_cols}
    for c in keep_first_cols:
        agg[c] = "first"
    agg["translation"] = "count"

    out = (
        df.groupby(["method", "example_id"], as_index=False)
        .agg(agg)
        .rename(columns={"translation": "n_scored_states"})
    )
    return out


def summarize_example_level(example_df: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [
        "sent_bleu",
        "sent_chrf",
        "sent_ter",
        "comet",
        "accept_rate",
        "accepted_count",
        "unique_chain_texts",
    ]
    metric_cols = [c for c in metric_cols if c in example_df.columns]

    rows = []
    for method, g in example_df.groupby("method"):
        row = {
            "method": method,
            "n_examples": len(g),
            "n_scored_states_total": int(g["n_scored_states"].sum()) if "n_scored_states" in g else len(g),
        }
        for c in metric_cols:
            vals = pd.to_numeric(g[c], errors="coerce")
            n = int(vals.notna().sum())
            row[f"example_mean_{c}_mean"] = float(vals.mean())
            row[f"example_mean_{c}_std"] = float(vals.std(ddof=1)) if n > 1 else 0.0
            row[f"example_mean_{c}_se"] = float(vals.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
        rows.append(row)

    return pd.DataFrame(rows).sort_values("method")


def paired_method_test(
    example_df: pd.DataFrame,
    metric: str,
    n_resamples: int = 10000,
    seed: int = 0,
) -> Optional[Tuple[Dict[str, Any], pd.DataFrame]]:
    """
    Paired comparison between Pref-MH and pointwise-MH on a per-example metric.

    IMPORTANT:
      diff = pref_mh - pointwise_mh

    Therefore:
      positive diff  => Pref-MH better
      negative diff  => pointwise-MH better
    """
    if metric not in example_df.columns:
        return None

    pivot = example_df.pivot_table(
        index="example_id",
        columns="method",
        values=metric,
        aggfunc="mean",
    )

    pref_cols = [
        c for c in pivot.columns
        if "pref" in str(c).lower() or "pairwise" in str(c).lower()
    ]
    point_cols = [
        c for c in pivot.columns
        if "pointwise" in str(c).lower()
    ]

    if not pref_cols or not point_cols:
        return None

    pref_col = pref_cols[0]
    point_col = point_cols[0]

    paired = pivot[[pref_col, point_col]].dropna().copy()
    if len(paired) == 0:
        return None

    paired = paired.rename(
        columns={
            pref_col: "pref_mh",
            point_col: "pointwise_mh",
        }
    )

    paired["diff_pref_minus_pointwise"] = paired["pref_mh"] - paired["pointwise_mh"]

    diff = paired["diff_pref_minus_pointwise"].to_numpy(dtype=float)
    pref_vals = paired["pref_mh"].to_numpy(dtype=float)
    point_vals = paired["pointwise_mh"].to_numpy(dtype=float)

    n = len(diff)
    mean_diff = float(np.mean(diff))
    median_diff = float(np.median(diff))
    std_diff = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    se_diff = float(std_diff / math.sqrt(n)) if n > 1 else 0.0

    n_pref_better = int(np.sum(diff > 0))
    n_pointwise_better = int(np.sum(diff < 0))
    n_ties = int(np.sum(diff == 0))
    n_nonzero = n_pref_better + n_pointwise_better

    win_rate_pref = float(n_pref_better / n) if n > 0 else np.nan
    win_rate_pointwise = float(n_pointwise_better / n) if n > 0 else np.nan
    tie_rate = float(n_ties / n) if n > 0 else np.nan

    # Paired bootstrap CI for mean(diff)
    rng = np.random.default_rng(seed)
    if n > 1 and n_resamples > 0:
        boot_means = np.empty(n_resamples, dtype=float)
        for b in range(n_resamples):
            idx = rng.integers(0, n, size=n)
            boot_means[b] = float(np.mean(diff[idx]))

        boot_ci_low = float(np.quantile(boot_means, 0.025))
        boot_ci_high = float(np.quantile(boot_means, 0.975))
    else:
        boot_ci_low = np.nan
        boot_ci_high = np.nan

    # Paired randomization/sign-flip test.
    # Null hypothesis: method labels are exchangeable within each example.
    if n > 1 and n_resamples > 0:
        abs_obs = abs(mean_diff)
        rand_means = np.empty(n_resamples, dtype=float)
        for b in range(n_resamples):
            signs = rng.choice([-1.0, 1.0], size=n)
            rand_means[b] = float(np.mean(signs * diff))

        randomization_p_two_sided = float(
            (1.0 + np.sum(np.abs(rand_means) >= abs_obs)) / (n_resamples + 1.0)
        )
    else:
        randomization_p_two_sided = np.nan

    # Optional scipy tests.
    # If scipy is unavailable, the bootstrap/randomization tests above still work.
    paired_t_stat = np.nan
    paired_t_p_two_sided = np.nan
    wilcoxon_stat = np.nan
    wilcoxon_p_two_sided = np.nan
    sign_test_p_two_sided = np.nan

    try:
        from scipy import stats

        if n > 1:
            t_res = stats.ttest_rel(pref_vals, point_vals, nan_policy="omit")
            paired_t_stat = float(t_res.statistic)
            paired_t_p_two_sided = float(t_res.pvalue)

        if n_nonzero > 0:
            # Wilcoxon ignores zero differences under zero_method="wilcox".
            try:
                w_res = stats.wilcoxon(
                    diff,
                    zero_method="wilcox",
                    alternative="two-sided",
                )
                wilcoxon_stat = float(w_res.statistic)
                wilcoxon_p_two_sided = float(w_res.pvalue)
            except ValueError:
                pass

            # Exact two-sided sign test.
            sign_res = stats.binomtest(
                k=n_pref_better,
                n=n_nonzero,
                p=0.5,
                alternative="two-sided",
            )
            sign_test_p_two_sided = float(sign_res.pvalue)

    except Exception:
        pass

    cohens_dz = float(mean_diff / std_diff) if std_diff > 0 else np.nan

    stats_row = {
        "metric": metric,
        "n_paired_examples": n,

        "pref_mean": float(np.mean(pref_vals)),
        "pointwise_mean": float(np.mean(point_vals)),

        "diff_direction": "pref_mh_minus_pointwise_mh",
        "mean_diff_pref_minus_pointwise": mean_diff,
        "median_diff_pref_minus_pointwise": median_diff,
        "std_diff": std_diff,
        "se_diff": se_diff,
        "cohens_dz_paired": cohens_dz,

        "bootstrap_ci95_low": boot_ci_low,
        "bootstrap_ci95_high": boot_ci_high,

        "paired_t_stat": paired_t_stat,
        "paired_t_p_two_sided": paired_t_p_two_sided,

        "wilcoxon_stat": wilcoxon_stat,
        "wilcoxon_p_two_sided": wilcoxon_p_two_sided,

        "sign_test_p_two_sided": sign_test_p_two_sided,
        "randomization_p_two_sided": randomization_p_two_sided,

        "n_pref_better": n_pref_better,
        "n_pointwise_better": n_pointwise_better,
        "n_ties": n_ties,
        "win_rate_pref": win_rate_pref,
        "win_rate_pointwise": win_rate_pointwise,
        "tie_rate": tie_rate,

        "pref_column": str(pref_col),
        "pointwise_column": str(point_col),

        "interpretation": (
            "Positive mean_diff_pref_minus_pointwise means Pref-MH is better. "
            "Negative means pointwise-MH is better."
        ),
    }

    paired = paired.reset_index()

    return stats_row, paired


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def parse_allowed_batches(args) -> Optional[Set[int]]:
    if args.batch_indices is not None:
        return {
            int(x.strip())
            for x in args.batch_indices.split(",")
            if x.strip() != ""
        }
    if args.max_batch_idx is not None:
        return set(range(args.max_batch_idx + 1))
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pref_dir", type=str, required=True)
    parser.add_argument("--pointwise_dir", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)

    parser.add_argument(
        "--eval_mode",
        type=str,
        choices=["final", "tail"],
        default="final",
        help="final = score only final state",
    )
    parser.add_argument("--tail_k", type=int, default=100)

    parser.add_argument("--num_batches", type=int, default=None, help="Kept for CLI readability; filtering uses --max_batch_idx or --batch_indices.")
    parser.add_argument("--max_batch_idx", type=int, default=None, help="Evaluate batches 0..max_batch_idx inclusive.")
    parser.add_argument("--batch_indices", type=str, default=None, help="Comma-separated batch indices, e.g. 0,1,2,3")

    parser.add_argument(
        "--comet_model",
        type=str,
        default=None,
        help=(
            "Optional COMET/XCOMET model name, e.g. Unbabel/wmt22-comet-da or "
            "Unbabel/XCOMET-XL. If omitted, COMET is skipped."
        ),
    )
    parser.add_argument("--comet_batch_size", type=int, default=8)
    parser.add_argument("--comet_gpus", type=int, default=1)
    parser.add_argument(
        "--comet_only",
        action="store_true",
        help="Run only COMET/XCOMET scoring and skip BLEU, chrF, TER, diversity, and non-COMET paired metrics.",
    )

    parser.add_argument(
        "--diversity_last_k",
        type=int,
        default=None,
        help="If computing diversity, restrict to last K chain states per example. Default: all states.",
    )
    parser.add_argument(
        "--paired_bootstrap_iters",
        type=int,
        default=10000,
        help="Number of paired bootstrap / paired randomization resamples.",
    )
    parser.add_argument(
        "--paired_seed",
        type=int,
        default=0,
        help="Random seed for paired bootstrap / paired randomization tests.",
    )

    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    allowed_batch_indices = parse_allowed_batches(args)
    if allowed_batch_indices is not None:
        print(f"Filtering to batch indices: {sorted(allowed_batch_indices)}")

    print(f"Evaluation mode: {args.eval_mode}")
    if args.eval_mode == "tail":
        print(f"Scoring the last {args.tail_k} non-empty states per chain.")

    print("Loading Pref-MH results...")
    pref_rows, pref_chain_rows = flatten_experiment_dir(
        args.pref_dir,
        forced_method="pref_mh",
        eval_mode=args.eval_mode,
        tail_k=args.tail_k,
        allowed_batch_indices=allowed_batch_indices,
    )

    print("Loading pointwise-MH results...")
    point_rows, point_chain_rows = flatten_experiment_dir(
        args.pointwise_dir,
        forced_method="pointwise_mh",
        eval_mode=args.eval_mode,
        tail_k=args.tail_k,
        allowed_batch_indices=allowed_batch_indices,
    )

    rows = pref_rows + point_rows
    chain_rows = pref_chain_rows + point_chain_rows

    if not rows:
        raise RuntimeError("No result rows loaded.")

    df = pd.DataFrame(rows)
    print(
        "Loaded scored rows by method:\n"
        + df.groupby("method").size().to_string()
    )
    print(
        "Loaded unique examples by method:\n"
        + df.groupby("method")["example_id"].nunique().to_string()
    )

   

    if args.comet_only and not args.comet_model:
        raise RuntimeError("--comet_only requires --comet_model.")

    if not args.comet_only:
        df = add_sacrebleu_metrics(df)

    df = try_add_comet_scores(
        df,
        comet_model=args.comet_model,
        comet_batch_size=args.comet_batch_size,
        gpus=args.comet_gpus,
    )

    if args.comet_only and "comet" not in df.columns:
        raise RuntimeError("COMET-only evaluation requested, but no COMET scores were produced.")

    per_sample_path = out_dir / "per_sample_metrics.csv"
    df.to_csv(per_sample_path, index=False)
    print(f"Saved per-sample metrics: {per_sample_path}")

    if args.comet_only:
        ex_df = per_example_comet_mean(df)

        per_example_path = out_dir / "per_example_mean_metrics.csv"
        ex_df.to_csv(per_example_path, index=False)
        print(f"Saved per-example COMET metrics: {per_example_path}")

        sample_summary = summarize_comet_sample_level(df)
        sample_summary_path = out_dir / "summary_by_method_sample_level.csv"
        sample_summary.to_csv(sample_summary_path, index=False)
        print(f"Saved sample-level COMET summary: {sample_summary_path}")

        example_summary = summarize_comet_example_level(ex_df)
        summary_path = out_dir / "summary_by_method.csv"
        example_summary.to_csv(summary_path, index=False)
        print(f"Saved example-level COMET summary: {summary_path}")

        paired_result = paired_method_test(
            ex_df,
            "comet",
            n_resamples=args.paired_bootstrap_iters,
            seed=args.paired_seed,
        )

        if paired_result is not None:
            paired_stats, paired_examples = paired_result

            paired_stats_df = pd.DataFrame([paired_stats])
            paired_stats_path = out_dir / "paired_comet_test.csv"
            paired_stats_df.to_csv(paired_stats_path, index=False)
            print(f"Saved paired COMET test: {paired_stats_path}")

            paired_examples_path = out_dir / "paired_comet_by_example.csv"
            paired_examples.to_csv(paired_examples_path, index=False)
            print(f"Saved paired COMET per-example differences: {paired_examples_path}")

            print("\nPaired COMET test:")
            print(paired_stats_df.to_string(index=False))

        print("\nExample-level COMET summary:")
        print(example_summary.to_string(index=False))

        print("\nSample-level COMET summary:")
        print(sample_summary.to_string(index=False))

        return

    ex_df = per_example_mean(df)
    per_example_path = out_dir / "per_example_mean_metrics.csv"
    ex_df.to_csv(per_example_path, index=False)
    print(f"Saved per-example mean metrics: {per_example_path}")

    sample_summary = summarize_sample_level(df)
    sample_summary_path = out_dir / "summary_by_method_sample_level.csv"
    sample_summary.to_csv(sample_summary_path, index=False)
    print(f"Saved sample-level summary: {sample_summary_path}")

    example_summary = summarize_example_level(ex_df)
    summary_path = out_dir / "summary_by_method.csv"
    example_summary.to_csv(summary_path, index=False)
    print(f"Saved example-level summary: {summary_path}")

    paired_rows = []

    for metric in ["sent_bleu", "sent_chrf", "sent_ter", "comet"]:
        paired_result = paired_method_test(
            ex_df,
            metric,
            n_resamples=args.paired_bootstrap_iters,
            seed=args.paired_seed,
        )

        if paired_result is not None:
            paired_stats, paired_examples = paired_result
            paired_rows.append(paired_stats)

            if metric == "comet":
                paired_examples_path = out_dir / "paired_comet_by_example.csv"
                paired_examples.to_csv(paired_examples_path, index=False)
                print(f"Saved paired COMET per-example differences: {paired_examples_path}")

    if paired_rows:
        paired_df = pd.DataFrame(paired_rows)
        paired_path = out_dir / "paired_tests.csv"
        paired_df.to_csv(paired_path, index=False)
        print(f"Saved paired statistical tests: {paired_path}")

        print("\nPaired statistical tests:")
        print(paired_df.to_string(index=False))


    print("\nExample-level summary (recommended for tail evaluation):")
    print(example_summary.to_string(index=False))

    print("\nSample-level summary:")
    print(sample_summary.to_string(index=False))


def summarize_comet_sample_level(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for method, g in df.groupby("method"):
        vals = pd.to_numeric(g["comet"], errors="coerce")
        n = int(vals.notna().sum())

        rows.append({
            "method": method,
            "n_scored_translations": len(g),
            "n_unique_examples": g["example_id"].nunique(),
            "comet_mean": float(vals.mean()),
            "comet_std": float(vals.std(ddof=1)) if n > 1 else 0.0,
            "comet_se_naive": float(vals.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0,
        })

    return pd.DataFrame(rows).sort_values("method")


def per_example_comet_mean(df: pd.DataFrame) -> pd.DataFrame:
    keep_first_cols = [
        "source",
        "reference",
        "source_language",
        "target_language",
        "file",
        "batch_idx",
        "eval_mode",
        "tail_k_requested",
        "tail_k_available",
    ]
    keep_first_cols = [c for c in keep_first_cols if c in df.columns]

    agg = {"comet": "mean", "translation": "count"}
    for c in keep_first_cols:
        agg[c] = "first"

    out = (
        df.groupby(["method", "example_id"], as_index=False)
        .agg(agg)
        .rename(columns={"translation": "n_scored_states"})
    )
    return out


def summarize_comet_example_level(example_df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for method, g in example_df.groupby("method"):
        vals = pd.to_numeric(g["comet"], errors="coerce")
        n = int(vals.notna().sum())

        rows.append({
            "method": method,
            "n_examples": len(g),
            "n_scored_states_total": int(g["n_scored_states"].sum()) if "n_scored_states" in g else len(g),
            "example_mean_comet_mean": float(vals.mean()),
            "example_mean_comet_std": float(vals.std(ddof=1)) if n > 1 else 0.0,
            "example_mean_comet_se": float(vals.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0,
        })

    return pd.DataFrame(rows).sort_values("method")


if __name__ == "__main__":
    main()
