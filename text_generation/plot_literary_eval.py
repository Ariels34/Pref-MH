"""
Figure 3 of the paper: radar plot of the pointwise scores and Bradley-Terry
coefficients, each min-max normalized across methods for visualization.

    python plot_literary_eval.py --results results/experiment_results.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# Config
# ============================================================

METHOD_ORDER = [
    "pairwise_separate",
    "absolute_separate",
    "pairwise_joint",
    "absolute_joint",
    "base_p0",
]

METHOD_LABELS = {
    "pairwise_separate": "Pref-MH (sep.)",
    "absolute_separate": "Pointwise-MH (sep.)",
    "pairwise_joint": "Pref-MH (joint)",
    "absolute_joint": "Pointwise-MH (joint)",
    "base_p0": "Base $p_0$",
}

# Vivid but still paper-friendly.
METHOD_COLORS = {
    "pairwise_separate": "#1f77b4",    # blue
    "absolute_separate": "#d62728",    # red
    "pairwise_joint": "#2ca02c",       # green
    "absolute_joint": "#9467bd",       # purple
    "base_p0": "#4d4d4d",              # dark gray
}

# Shared font size for metric labels and legend.
LABEL_FONT_SIZE = 21.0


# ============================================================
# Style
# ============================================================

def set_plot_style():
    plt.rcParams.update({
        "figure.dpi": 180,
        "savefig.dpi": 300,

        "font.size": 18,
        "axes.titlesize": 20,
        "axes.labelsize": 20,
        "xtick.labelsize": 15,
        "ytick.labelsize": 13,
        "legend.fontsize": LABEL_FONT_SIZE,

        "lines.linewidth": 2.7,
        "axes.linewidth": 1.15,
        "xtick.major.width": 1.0,
        "ytick.major.width": 1.0,

        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


# ============================================================
# Helpers
# ============================================================

def load_results(path):
    with open(path, "r") as f:
        return json.load(f)


def get_methods(data, include_base=True):
    methods = list(data.get("eval_results", {}).keys())
    ordered = [m for m in METHOD_ORDER if m in methods]
    remainder = [m for m in methods if m not in ordered]
    methods = ordered + remainder

    if not include_base:
        methods = [m for m in methods if m != "base_p0"]

    return methods


def mean_pointwise_scores(data, methods):
    """
    Use the stored per-example pointwise scores, then normalize each criterion
    across methods for visualization.

    The raw JSON fields are still named by criterion, e.g. elevated/gothic/dialogue.
    Only the displayed label changes from 'Absolute' to 'Pointwise'.
    """
    config_conditions = data.get("config", {}).get(
        "conditions", ["elevated", "gothic", "dialogue"]
    )

    pointwise_metrics = [
        m for m in ["elevated", "gothic", "dialogue"]
        if m in config_conditions
    ]

    out = {}

    for metric in pointwise_metrics:
        out[f"Pointwise: {metric.title()}"] = {}

        for method in methods:
            rows = data.get("eval_results", {}).get(method, [])
            vals = [row.get(metric, np.nan) for row in rows]
            vals = np.array(vals, dtype=float)
            vals = vals[np.isfinite(vals)]

            out[f"Pointwise: {metric.title()}"][method] = (
                float(np.mean(vals)) if len(vals) else np.nan
            )

    return out


def raw_bt_scores(data, methods):
    """
    Use BT scores for the three individual criteria only.

    We intentionally remove BT Overall so the radar has exactly six metrics:
        3 pointwise metrics + 3 BT metrics.
    """
    pw = data.get("pairwise_evaluation", {})
    out = {}

    if not pw:
        return out

    preferred_order = ["elevated", "gothic", "dialogue"]
    bt_criteria = [c for c in preferred_order if c in pw]

    for criterion in bt_criteria:
        scores = pw[criterion].get("bt_scores", {})

        out[f"BT: {criterion.title()}"] = {
            method: float(scores.get(method, np.nan))
            for method in methods
        }

    return out


def minmax_normalize_metric_dict(metric_dict, methods):
    normed = {}

    for metric_name, method_vals in metric_dict.items():
        arr = np.array(
            [method_vals.get(m, np.nan) for m in methods],
            dtype=float,
        )

        finite = np.isfinite(arr)
        norm_arr = np.full_like(arr, np.nan, dtype=float)

        if finite.any():
            lo = np.nanmin(arr)
            hi = np.nanmax(arr)

            if abs(hi - lo) < 1e-12:
                norm_arr[finite] = 0.5
            else:
                norm_arr[finite] = (arr[finite] - lo) / (hi - lo)

        normed[metric_name] = {
            m: float(norm_arr[i]) if np.isfinite(norm_arr[i]) else np.nan
            for i, m in enumerate(methods)
        }

    return normed


def build_metric_table(data, methods):
    pointwise_raw = mean_pointwise_scores(data, methods)
    bt_raw = raw_bt_scores(data, methods)

    pointwise_norm = minmax_normalize_metric_dict(pointwise_raw, methods)
    bt_norm = minmax_normalize_metric_dict(bt_raw, methods)

    metric_names = list(pointwise_norm.keys()) + list(bt_norm.keys())
    all_metrics = {**pointwise_norm, **bt_norm}

    mat = np.zeros((len(methods), len(metric_names)), dtype=float)

    for j, metric in enumerate(metric_names):
        for i, method in enumerate(methods):
            mat[i, j] = all_metrics[metric].get(method, np.nan)

    return metric_names, mat


def shorten_metric_label(label):
    mapping = {
        "Pointwise: Elevated": "Pointwise\nElevated",
        "Pointwise: Gothic": "Pointwise\nGothic",
        "Pointwise: Dialogue": "Pointwise\nDialogue",
        "BT: Elevated": "BT\nElevated",
        "BT: Gothic": "BT\nGothic",
        "BT: Dialogue": "BT\nDialogue",
    }
    return mapping.get(label, label.replace(": ", "\n"))


def add_clean_axis_labels(ax, angles, labels, radius=1.055):
    """
    Add manually positioned radar labels.

    Labels are outside the data region, but not too far from the radar.
    Keeping them closer helps avoid collision with the legend.
    """
    for angle, label in zip(angles, labels):
        display_angle = np.pi / 2 - angle
        x = np.cos(display_angle)
        y = np.sin(display_angle)

        if x > 0.25:
            ha = "left"
        elif x < -0.25:
            ha = "right"
        else:
            ha = "center"

        if y > 0.35:
            va = "bottom"
        elif y < -0.35:
            va = "top"
        else:
            va = "center"

        ax.text(
            angle,
            radius,
            label,
            ha=ha,
            va=va,
            fontsize=LABEL_FONT_SIZE,
            linespacing=0.92,
            clip_on=False,
            zorder=30,
            bbox=dict(
                facecolor="white",
                edgecolor="none",
                alpha=0.92,
                boxstyle="round,pad=0.16",
            ),
        )


# ============================================================
# Plot
# ============================================================

def plot_single_radar(data, output_path, include_base=True):
    set_plot_style()

    methods = get_methods(data, include_base=include_base)
    metric_names, values = build_metric_table(data, methods)

    if len(metric_names) == 0:
        raise ValueError("No metrics found. Need eval_results and pairwise_evaluation.")

    num_metrics = len(metric_names)

    if num_metrics != 6:
        print(
            f"Warning: expected 6 metrics after removing BT Overall, "
            f"but found {num_metrics}: {metric_names}"
        )

    angles = np.linspace(0, 2 * np.pi, num_metrics, endpoint=False)
    angles_closed = np.concatenate([angles, angles[:1]])

    # Taller canvas gives the legend its own space without reducing font size.
    fig = plt.figure(figsize=(6.8, 7.05), dpi=180)

    # Main radar axis.
    # The radar is placed higher, leaving a clean bottom band for the legend.
    ax = fig.add_axes([0.10, 0.40, 0.80, 0.56], polar=True)

    fig = plt.figure(figsize=(6.8, 6.25), dpi=180)

    ax = fig.add_axes([0.10, 0.31, 0.80, 0.62], polar=True)


    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    # Keep spokes but hide default polar tick labels.
    ax.set_xticks(angles)
    ax.set_xticklabels([])

    # --------------------------------------------------------
    # Radial axis
    # --------------------------------------------------------
    ax.set_ylim(0, 1.0)

    ax.set_yticks([0.25, 0.50, 0.75, 1.00])
    ax.set_yticklabels(["", "0.5", "", "1.0"], fontsize=12)
    ax.set_rlabel_position(78)

    ax.yaxis.grid(True, alpha=0.20, linewidth=0.85)
    ax.xaxis.grid(True, alpha=0.20, linewidth=0.85)
    ax.spines["polar"].set_alpha(0.25)

    # --------------------------------------------------------
    # Method curves
    # --------------------------------------------------------
    handles = []
    legend_labels = []

    for i, method in enumerate(methods):
        vals = values[i].astype(float)
        vals_closed = np.concatenate([vals, vals[:1]])

        color = METHOD_COLORS.get(method, None)
        label = METHOD_LABELS.get(method, method)

        line, = ax.plot(
            angles_closed,
            vals_closed,
            linewidth=2.65,
            color=color,
            label=label,
            zorder=3,
        )

        ax.fill(
            angles_closed,
            vals_closed,
            color=color,
            alpha=0.055,
            zorder=2,
        )

        handles.append(line)
        legend_labels.append(label)

    # --------------------------------------------------------
    # Metric labels
    # --------------------------------------------------------
    add_clean_axis_labels(
        ax=ax,
        angles=angles,
        labels=[shorten_metric_label(m) for m in metric_names],
        radius=1.055,
    )

    # --------------------------------------------------------
    # Dedicated legend area below the radar
    # --------------------------------------------------------
    legend_ax = fig.add_axes([0.05, 0.035, 0.90, 0.18])
    legend_ax.axis("off")

    leg = legend_ax.legend(
        handles,
        legend_labels,
        loc="center",
        frameon=True,
        fancybox=False,
        framealpha=0.94,
        borderpad=0.38,
        labelspacing=0.36,
        handlelength=1.85,
        handletextpad=0.50,
        columnspacing=0.95,
        ncol=3,
        fontsize=LABEL_FONT_SIZE,
    )
    leg.get_frame().set_linewidth(0.7)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.025)

    if output_path.suffix.lower() == ".pdf":
        fig.savefig(
            output_path.with_suffix(".png"),
            bbox_inches="tight",
            pad_inches=0.025,
        )

    plt.close(fig)

    print(f"Saved radar plot to: {output_path}")


# ============================================================
# CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--results",
        type=str,
        default="results/experiment_results.json",
        help="Path to experiment_results.json",
    )

    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Output path",
    )

    parser.add_argument(
        "--exclude-base",
        action="store_true",
        help="Exclude base_p0",
    )

    args = parser.parse_args()

    data = load_results(args.results)

    if args.out is None:
        args.out = str(
            Path(args.results).parent / "fig3_radar.pdf"
        )

    plot_single_radar(
        data=data,
        output_path=args.out,
        include_base=not args.exclude_base,
    )


if __name__ == "__main__":
    main()