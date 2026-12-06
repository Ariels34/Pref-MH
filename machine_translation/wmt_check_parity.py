"""
wmt_check_parity.py
===================

Verify that a QUEST-Pref run and a QUEST baseline run differ ONLY in the acceptance rule.

The reviewer criticism you are answering is "no adequate baseline". The counter to that is
a baseline that is provably identical in every respect except the one thing under study.
That identity is NOT enforced by the code -- both scripts take the generator, COMET model,
shard, seed and decoding params from the command line, so a single mistyped flag silently
turns your comparison into a confound. (It already happened once: 549 vs 367 examples.)

This reads the meta block each run writes into its output JSON and diffs them, splitting
keys into:
  * MUST MATCH   -- a mismatch invalidates the comparison
  * EXPECTED DIFF-- the acceptance rule and its machinery (this is the thing you changed)
  * informational

Usage:
    python wmt_check_parity.py --pref_dir outputs/RUN_qwen32_shown_150 \
                               --quest_dir outputs/QUEST_beta0.1_b3
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

# A difference in any of these breaks the "only the acceptance rule changed" claim.
MUST_MATCH = [
    "generator_model_path", "llm", "prompt_style", "custom_prompt_template",
    "stop_tokens", "temperature", "top_p", "min_p", "max_new_tokens", "max_model_len",
    "steps", "seed", "language_pair", "year", "dataset_limit",
    "num_batches", "batch_idx", "start_idx", "end_idx", "batch_size",
    "sharding_mode", "global_dataset_size_after_limit",
    "comet_model", "comet_reference_free",
    "proposal",  # both must be quest_suffix_uniform_index -- no proposal confound
]

# These are the intervention itself, or its unavoidable consequences.
EXPECTED_DIFF = {
    "method", "acceptance", "target_note", "at", "save_path",
    "beta", "comet_clamp", "logratio_clamp",              # QUEST-only knobs
    "n_votes", "judge_backend", "judge_model_path", "judge_device",
    "judge_temperature", "judge_top_p", "judge_max_new_tokens", "judge_do_sample",
    "judge_show_comet", "judge_vote_mode", "judge_reasoning", "judge_mqm",
    "judge_task_brief", "judge_backtranslation", "judge_reasoning_max_new_tokens",
    "judge_stats",
}


def find_meta(path: str) -> Dict[str, Any]:
    p = Path(path)
    if p.is_file():
        candidates = [p]
    else:
        candidates = sorted(p.glob("*.json"))
    for c in candidates:
        try:
            blob = json.loads(c.read_text(encoding="utf-8"))
        except Exception:
            continue
        meta = blob.get("meta") if isinstance(blob, dict) else None
        if isinstance(meta, dict) and "method" in meta:
            print(f"  {c.name}  -> method={meta['method']}")
            return meta
    raise SystemExit(f"no run JSON with a meta.method found under {path}")


def show(v: Any) -> str:
    s = json.dumps(v, ensure_ascii=False, sort_keys=True)
    return s if len(s) <= 70 else s[:67] + "..."


def main() -> None:
    ap = argparse.ArgumentParser(description="Check QUEST-Pref vs QUEST run parity.")
    ap.add_argument("--pref_dir", required=True)
    ap.add_argument("--quest_dir", required=True)
    args = ap.parse_args()

    print("loading:")
    a = find_meta(args.pref_dir)
    b = find_meta(args.quest_dir)

    print("\n===== MUST MATCH =====")
    bad = 0
    for k in MUST_MATCH:
        va, vb = a.get(k, "<absent>"), b.get(k, "<absent>")
        if va == vb:
            print(f"  ok    {k:<34} {show(va)}")
        else:
            bad += 1
            print(f"  MISMATCH {k:<31} pref={show(va)}")
            print(f"           {'':<31} quest={show(vb)}")

    print("\n===== EXPECTED TO DIFFER (the intervention) =====")
    for k in sorted((set(a) | set(b)) & EXPECTED_DIFF):
        va, vb = a.get(k, "<absent>"), b.get(k, "<absent>")
        if va != vb:
            print(f"  pref={show(va)}\n      {k}\n      quest={show(vb)}\n")

    other = (set(a) | set(b)) - set(MUST_MATCH) - EXPECTED_DIFF
    unexpected = [k for k in sorted(other) if a.get(k, "<absent>") != b.get(k, "<absent>")]
    if unexpected:
        print("===== UNCLASSIFIED DIFFERENCES (check these yourself) =====")
        for k in unexpected:
            print(f"  {k}: pref={show(a.get(k, '<absent>'))} | "
                  f"quest={show(b.get(k, '<absent>'))}")

    print()
    if bad:
        print(f"FAIL: {bad} must-match key(s) differ. The comparison is confounded.")
        raise SystemExit(1)
    print("PASS: the two runs differ only in the acceptance rule and its machinery.")
    print("Still verify by hand: (1) QUEST's beta was SWEPT, not left at the default;")
    print("(2) both runs were evaluated with the same protocol (final chain state).")


if __name__ == "__main__":
    main()
