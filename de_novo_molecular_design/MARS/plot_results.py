import re
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import matplotlib.patheffects as pe


# -----------------------------
# Paths: change these if needed
# -----------------------------
POINT_PREF_AGG = Path("/home/ariel.smogor/molecular/MARS/runs/final_results_real/aggregate.md")
MARS_AGG = Path("/home/ariel.smogor/molecular/MARS/runs/final_results_real/aggregate.md")

OUTPUT_PNG = "molskill_mean_barplot.png"
OUTPUT_PDF = "molskill_mean_barplot.pdf"


def parse_value_pm(text):
    """
    Parse strings like:
        '1.3099 +/- 0.6314'
        '1.3099 ± 0.6314'
    Returns (mean, std).
    """
    text = text.strip()
    pattern = r"([-+]?\d*\.?\d+)\s*(?:\+/-|±)\s*([-+]?\d*\.?\d+)"
    match = re.search(pattern, text)

    if match is None:
        raise ValueError(f"Could not parse value +/- error from: {text}")

    return float(match.group(1)), float(match.group(2))


def read_markdown_table(md_path):
    """
    Reads a simple markdown table from aggregate.md and returns:
        rows[metric][method] = raw string value
    """
    text = md_path.read_text(encoding="utf-8")

    table_lines = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("|") and line.endswith("|"):
            table_lines.append(line)

    if len(table_lines) < 3:
        raise ValueError(f"No markdown table found in {md_path}")

    header = [x.strip() for x in table_lines[0].strip("|").split("|")]

    rows = {}
    for line in table_lines[2:]:
        parts = [x.strip() for x in line.strip("|").split("|")]

        if len(parts) != len(header):
            continue

        metric = parts[0]
        values = dict(zip(header[1:], parts[1:]))
        rows[metric] = values

    return rows


def get_metric(md_path, metric_name):
    rows = read_markdown_table(md_path)

    if metric_name not in rows:
        raise KeyError(f"Metric '{metric_name}' not found in {md_path}")

    return rows[metric_name]


# -----------------------------
# Extract MolSkill mean
# -----------------------------
point_pref_vals = get_metric(POINT_PREF_AGG, "MolSkill mean")
mars_vals = get_metric(MARS_AGG, "MolSkill mean")

plot_data = {
    "MARS": parse_value_pm(mars_vals["mars_mh"]),
    "Pointwise-MH": parse_value_pm(point_pref_vals["pointwise_mh"]),
    "Pref-MH": parse_value_pm(point_pref_vals["pref_mh_joint"]),
}

labels = list(plot_data.keys())
means = np.array([plot_data[k][0] for k in labels])
errors = np.array([plot_data[k][1] for k in labels])


# -----------------------------
# Plot styling
# -----------------------------
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.linewidth": 1.2,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

fig = plt.figure(figsize=(3.55, 4.65), dpi=300)

# Outer rounded card
card = FancyBboxPatch(
    (0.02, 0.02), 0.96, 0.96,
    boxstyle="round,pad=0.012,rounding_size=0.035",
    transform=fig.transFigure,
    facecolor="#fbfbf8",
    edgecolor="#1f1f1f",
    linewidth=1.7,
    zorder=-10,
)
fig.patches.append(card)

# Header
header = Rectangle(
    (0.02, 0.86), 0.96, 0.12,
    transform=fig.transFigure,
    facecolor="#fde8a7",
    edgecolor="#1f1f1f",
    linewidth=1.4,
    zorder=-9,
)
fig.patches.append(header)

fig.text(
    0.5, 0.918,
    "MolSkill mean ↑",
    ha="center",
    va="center",
    fontsize=17,
    fontweight="medium",
)

# Main axes
ax = fig.add_axes([0.30, 0.16, 0.62, 0.64])

y = np.arange(len(labels))

colors = [
    "#d8d8d8",  # MARS
    "#cfe3f7",  # Pointwise-MH
    "#62cf82",  # Pref-MH
]

bars = ax.barh(
    y,
    means,
    height=0.44,
    color=colors,
    edgecolor="#222222",
    linewidth=1.25,
    zorder=3,
)

# Subtle shadow for bars
for bar in bars:
    bar.set_path_effects([
        pe.SimplePatchShadow(offset=(1.2, -1.2), alpha=0.18),
        pe.Normal()
    ])

# Error bars
ax.errorbar(
    means,
    y,
    xerr=errors,
    fmt="none",
    ecolor="#111111",
    elinewidth=1.8,
    capsize=5,
    capthick=1.8,
    zorder=4,
)

# Value labels
for yi, mean, err in zip(y, means, errors):
    if mean > 2.2:
        # Put Pref-MH label below the bar to avoid crowding the error bar
        ax.text(
            mean - 0.05,
            yi + 0.38,
            f"{mean:.3f} ± {err:.3f}",
            ha="center",
            va="center",
            fontsize=11.5,
        )
    else:
        ax.text(
            mean + err + 0.12,
            yi,
            f"{mean:.3f} ± {err:.3f}",
            ha="left",
            va="center",
            fontsize=11.5,
        )

# Axes formatting
ax.set_yticks(y)
ax.set_yticklabels(labels, fontsize=12)
ax.invert_yaxis()

ax.set_xlabel("MolSkill mean", fontsize=13, labelpad=8)
ax.set_xlim(0, max(4.0, np.max(means + errors) + 0.35))
ax.set_xticks(np.arange(0, 4.1, 1.0))

ax.grid(
    axis="x",
    linestyle="--",
    linewidth=1.0,
    alpha=0.35,
    color="#777777",
    zorder=0,
)

ax.axvline(0, color="#111111", linewidth=1.4, zorder=2)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_linewidth(1.2)
ax.spines["bottom"].set_linewidth(1.2)

ax.tick_params(axis="x", length=5, width=1.2)
ax.tick_params(axis="y", length=0)

# Save
fig.savefig(OUTPUT_PNG, dpi=400, bbox_inches="tight")
fig.savefig(OUTPUT_PDF, bbox_inches="tight")

# plt.show()