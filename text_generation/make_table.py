"""
Print Table 1 of the paper (Appendix C.2) from a saved experiment_results.json:

    python make_table.py --results results/experiment_results.json

Pointwise columns: evaluator scores (1-10, divided by 10), mean ± standard
deviation over all evaluated samples. BT columns: Bradley-Terry coefficients
fitted to the evaluator's pairwise comparisons for each property.
"""
import argparse
import json

# Row order and names as in the paper.
TABLE_ROWS = [
    ("base_p0", "Base LLM"),
    ("absolute_separate", "Pointwise-MH (sep.)"),
    ("absolute_joint", "Pointwise-MH (joint)"),
    ("pairwise_joint", "Pref-MH (joint)"),
    ("pairwise_separate", "Pref-MH (sep.)"),
]
CONDITIONS = ["elevated", "gothic", "dialogue"]


def format_table1(results: dict) -> str:
    metrics = results["metrics"]
    bt = results.get("pairwise_evaluation", {})

    header = (
        f"{'Method':<22}"
        + "".join(f"{'PW ' + c.title():>17}" for c in CONDITIONS)
        + "".join(f"{'BT ' + c.title():>13}" for c in CONDITIONS)
    )
    lines = [header, "-" * len(header)]
    for key, label in TABLE_ROWS:
        if key not in metrics:
            continue
        row = f"{label:<22}"
        for c in CONDITIONS:
            mean = metrics[key][f"{c}_mean"]
            std = metrics[key][f"{c}_std"]
            row += f"{mean:>10.3f} ± {std:.3f}"
        for c in CONDITIONS:
            score = bt.get(c, {}).get("bt_scores", {}).get(key)
            row += f"{score:>13.3f}" if score is not None else f"{'n/a':>13}"
        lines.append(row)
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--results", default="results/experiment_results.json")
    args = parser.parse_args()

    with open(args.results) as f:
        results = json.load(f)
    print(format_table1(results))


if __name__ == "__main__":
    main()
