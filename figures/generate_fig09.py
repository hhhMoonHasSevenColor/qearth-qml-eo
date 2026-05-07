"""Fig 9 — SEN12-FLOOD v8 5-axis decomposition (§5.1.1 honest mechanism evidence).

v5 (2026-05-06):
  - All fonts scaled up so printed size ≈ NeurIPS 10pt body text
  - NeurIPS scaling: fig 7" / textwidth 5.5" → 0.79×, so 13pt → ~10pt at print
  - Figure 7.5×5 for slightly more vertical room

Run from quantum_earth/ root:
    python papers/position_paper_neurips_2026/figures/generate_fig09.py
"""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.transforms import blended_transform_factory

PAL = {
    "indigo":   "#2F2D54",
    "lavender": "#5B5D8A",
    "mauve":    "#8B5070",
    "beige":    "#C4A06A",
    "black":    "#1A1A1A",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 13,
    "axes.linewidth": 0.6, "savefig.dpi": 300, "savefig.bbox": "tight",
    "text.color": PAL["indigo"],
    "axes.labelcolor": PAL["indigo"],
    "xtick.color": PAL["indigo"],
    "ytick.color": PAL["indigo"],
})

OUTDIR = Path(__file__).resolve().parent

C_ROBUST = PAL["indigo"]
C_MIXED  = PAL["beige"]
C_INCONS = PAL["mauve"]

AXES = [
    {"label": "SAR modality",       "formula": "g4_concat−g4_s2only · 3/3↑",
     "vals": [+0.049, +0.030, +0.089], "color": C_ROBUST},
    {"label": "Butterfly Q.O.L.",   "formula": "g5−g5_linear · 3/3↑",
     "vals": [+0.010, +0.029, +0.021], "color": C_ROBUST},
    {"label": "Headline C1",        "formula": "g5_with_sar−vit · 2/3↑",
     "vals": [-0.006, +0.022, +0.019], "color": C_MIXED},
    {"label": "Spectral attention", "formula": "g5−g5_no_spectral · 3/3↑",
     "vals": [+0.018, +0.003, +0.015], "color": C_ROBUST},
    {"label": "5-token arch.",      "formula": "g5−g4_concat · 1/3↑ INCONS.",
     "vals": [-0.021, +0.026, -0.014], "color": C_INCONS},
]

SIZES = [50, 100, 200]


def fig9():
    fig, ax = plt.subplots(figsize=(8, 5.5))

    n_axes = len(AXES)
    bar_h = 0.22
    group_gap = 1.45

    y_centers = np.arange(n_axes)[::-1] * group_gap
    sub_offsets = np.array([+bar_h, 0.0, -bar_h])

    trans = blended_transform_factory(ax.transAxes, ax.transData)

    # --- Draw bars + value annotations ---
    for i, axis_data in enumerate(AXES):
        y = y_centers[i]
        for j, (val, off) in enumerate(zip(axis_data["vals"], sub_offsets)):
            y_pos = y + off
            base_color = axis_data["color"]
            if base_color == C_INCONS:
                bar_color = C_INCONS if val < 0 else PAL["lavender"]
            elif base_color == C_MIXED:
                bar_color = PAL["beige"] if val >= 0 else PAL["lavender"]
            else:
                bar_color = base_color

            ax.barh(y_pos, val, height=bar_h * 0.84,
                    color=bar_color, edgecolor=PAL["indigo"], linewidth=0.5,
                    alpha=0.90, zorder=3)

            # Value annotation
            if val >= 0:
                text_x = val + 0.002
            else:
                text_x = 0.002

            ax.text(text_x, y_pos, f"{val:+.3f}",
                    va="center", ha="left", fontsize=12,
                    color=PAL["indigo"], fontweight="bold", zorder=4,
                    clip_on=False)

    # --- Left-side axis labels ---
    for i, axis_data in enumerate(AXES):
        y = y_centers[i]
        ax.text(-0.05, y + 0.10, axis_data["label"],
                va="center", ha="right", fontsize=15,
                fontweight="bold", color=PAL["indigo"],
                transform=trans, clip_on=False)
        ax.text(-0.05, y - 0.14, axis_data["formula"],
                va="center", ha="right", fontsize=11,
                color=PAL["lavender"], style="italic",
                transform=trans, clip_on=False)

    # --- Light dividers ---
    for i in range(n_axes - 1):
        mid_y = (y_centers[i] + y_centers[i + 1]) / 2
        ax.axhline(mid_y, color=PAL["lavender"], linewidth=0.3,
                   linestyle=":", alpha=0.35, zorder=1)

    # --- Zero line ---
    ax.axvline(0, color=PAL["indigo"], linewidth=1.0, zorder=5)

    # --- Axes ---
    ax.set_xlim(-0.030, 0.10)
    ax.set_ylim(y_centers[-1] - 0.50, y_centers[0] + 0.50)
    ax.set_yticks([])
    ax.set_xlabel("Δ F1 (mean, 3 seeds)", fontsize=14)
    ax.set_xticks([-0.02, 0.0, 0.02, 0.04, 0.06, 0.08, 0.10])
    ax.set_xticklabels([f"{x:+.02f}" if x != 0 else "0"
                        for x in [-0.02, 0.0, 0.02, 0.04, 0.06, 0.08, 0.10]],
                       fontsize=12)

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(PAL["lavender"])
    ax.spines["left"].set_visible(False)

    # --- Title ---
    fig.suptitle("SEN12-FLOOD v8: per-axis Δ F1 decomposition  (n = 50 / 100 / 200)",
                 fontsize=15, fontweight="bold", color=PAL["indigo"], y=0.99)

    # --- Legend ---
    legend_elements = [
        plt.Rectangle((0, 0), 1, 1, facecolor=C_ROBUST, edgecolor=PAL["indigo"],
                       label="3/3 consistent ↑"),
        plt.Rectangle((0, 0), 1, 1, facecolor=C_MIXED, edgecolor=PAL["indigo"],
                       label="2/3 mixed"),
        plt.Rectangle((0, 0), 1, 1, facecolor=C_INCONS, edgecolor=PAL["indigo"],
                       label="Sign-inconsistent"),
    ]
    fig.legend(handles=legend_elements, loc="lower center",
               fontsize=12, frameon=True, framealpha=0.95,
               edgecolor=PAL["lavender"], bbox_to_anchor=(0.58, -0.02),
               ncol=3, handlelength=1.2, columnspacing=1.0)

    plt.subplots_adjust(left=0.38, right=0.97, top=0.92, bottom=0.18)

    try:
        plt.savefig(OUTDIR / "fig09_sen12flood_5axis.pdf")
    except PermissionError:
        print("  [WARN] PDF locked, skipping PDF save")
    plt.savefig(OUTDIR / "fig09_sen12flood_5axis.png", dpi=300)
    plt.close()
    print(f"  -> fig09_sen12flood_5axis.{{pdf,png}}")


if __name__ == "__main__":
    fig9()
    print("Fig 9 generated to:", OUTDIR)
