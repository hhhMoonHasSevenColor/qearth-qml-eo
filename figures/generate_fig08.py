"""Fig 8 — Structural-prior alignment principle (conceptual diagram for §3).

Two-panel conceptual diagram:
  Panel A (LEFT): the alignment principle as a matchmaking diagram —
                  small Hilbert space (NISQ qubits) <-> structured channel axes
                  contrasted with classical-vision spatial-patch axis (misaligned)
  Panel B (RIGHT): 17-method literature scoring summary —
                   4 alignment-satisfying (positive results) vs 13 misaligned

Run from quantum_earth/ root:
    python papers/position_paper_neurips_2026/figures/generate_fig08.py
"""
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.titlesize": 11, "axes.labelsize": 9,
    "axes.linewidth": 0.8, "savefig.dpi": 300, "savefig.bbox": "tight",
})

C = {
    "visible": "#4477AA", "red_edge": "#EE6677", "nir": "#228833", "swir": "#CCBB44",
    "sar": "#AA3377", "quantum": "#882255", "classical": "#332288",
    "positive": "#117733", "negative": "#CC3311", "neutral": "#888888",
    "aligned": "#117733", "misaligned": "#CC3311",
    "highlight": "#DDCC77",
}

OUTDIR = Path(__file__).resolve().parent


def draw_qubit_register(ax, x, y, n_qubits, label, color, scale=1.0):
    """Draw n stacked qubit lines as a small register icon."""
    box_w = 0.6 * scale
    box_h = 0.18 * n_qubits * scale + 0.08
    ax.add_patch(FancyBboxPatch((x, y), box_w, box_h, boxstyle="round,pad=0.02",
                                 facecolor=color, alpha=0.3, edgecolor=color, linewidth=1.2))
    for i in range(n_qubits):
        line_y = y + 0.04 + (i + 0.5) * 0.18 * scale
        ax.plot([x + 0.05, x + box_w - 0.05], [line_y, line_y],
                color=color, linewidth=1.2, alpha=0.7)
    ax.text(x + box_w / 2, y + box_h + 0.04, label, ha="center", va="bottom",
            fontsize=8, color=color, fontweight="bold")


def draw_data_axis(ax, x, y, n_dims, label, color, hatch=None, alpha=0.6, scale=1.0):
    """Draw a horizontal stack of n_dims small boxes representing data dimensions."""
    box_w = 0.20 * scale
    box_h = 0.10 * scale
    spacing = 0.02 * scale
    for i in range(n_dims):
        ax.add_patch(Rectangle((x + i * (box_w + spacing), y), box_w, box_h,
                               facecolor=color, alpha=alpha,
                               edgecolor=color, linewidth=0.6, hatch=hatch))
    total_w = n_dims * (box_w + spacing) - spacing
    ax.text(x + total_w / 2, y - 0.06, label, ha="center", va="top",
            fontsize=8, color=color, fontweight="bold")
    return total_w


def fig8():
    fig = plt.figure(figsize=(13, 6.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.3, 1], wspace=0.18)
    axL = fig.add_subplot(gs[0, 0])
    axR = fig.add_subplot(gs[0, 1])

    # ============================================================================
    # PANEL A (LEFT) — principle as matchmaking diagram
    # ============================================================================
    axL.set_xlim(0, 10)
    axL.set_ylim(0, 10)
    axL.set_aspect("equal")
    axL.axis("off")

    # --- Title for the panel (slightly lower to avoid suptitle overlap) ---
    axL.text(5, 9.3, "Quantum advantage requires the small Hilbert space\n"
                       "to match a small physically-structured input axis",
             ha="center", fontsize=9.5, style="italic", color="#444444")

    # --- LEFT: NISQ qubit register icon ---
    draw_qubit_register(axL, 0.6, 5.0, 4, "NISQ register\n(4-16 qubits)",
                         C["quantum"], scale=1.2)
    # ---  Arrow indicating "matches"
    axL.annotate("", xy=(2.6, 6.4), xytext=(1.4, 6.4),
                  arrowprops=dict(arrowstyle="->", color="black", lw=1.6))
    axL.text(2.0, 6.65, "must\nmatch", fontsize=8.5, ha="center",
             color="#444444", style="italic")

    # --- TWO data-axis options side by side, top half ---
    # Aligned: small structured channel axis
    axL.add_patch(FancyBboxPatch((2.7, 6.7), 7.0, 2.5, boxstyle="round,pad=0.05",
                                   facecolor=C["aligned"], alpha=0.08,
                                   edgecolor=C["aligned"], linewidth=1.4))
    axL.text(6.2, 8.85, "✓ ALIGNED — small structured channel axis",
             ha="center", fontsize=10, color=C["aligned"], fontweight="bold")

    # 4 colored boxes for spectral band-groups
    draw_data_axis(axL, 2.95, 7.85, 4, "Spectral band-groups (G=4)\nVis/Red-edge/NIR/SWIR",
                    C["visible"])
    # Repaint the 4 with band-physics colors
    for i, col in enumerate([C["visible"], C["red_edge"], C["nir"], C["swir"]]):
        axL.add_patch(Rectangle((2.95 + i * 0.22, 7.85), 0.20, 0.10,
                                 facecolor=col, alpha=0.85,
                                 edgecolor=col, linewidth=0.6))

    # other example aligned axes
    axL.text(6.5, 8.0, "Polarimetric SAR (G=2-4)\nTime steps (G=12-60)\nSubgrid features (G=10-30)\nVertical profiles (G=10-50)",
             ha="left", fontsize=8, color="#444444", linespacing=1.4)

    axL.text(6.2, 7.05, "small  ·  physically structured  ·  info-dense per dim",
             ha="center", fontsize=8.5, color=C["aligned"], style="italic")

    # --- BELOW: misaligned — large redundant spatial-patch axis ---
    axL.add_patch(FancyBboxPatch((2.7, 1.4), 7.0, 4.6, boxstyle="round,pad=0.05",
                                   facecolor=C["misaligned"], alpha=0.06,
                                   edgecolor=C["misaligned"], linewidth=1.4))
    axL.text(6.2, 5.65, "✗ MISALIGNED — large redundant spatial-patch axis",
             ha="center", fontsize=10, color=C["misaligned"], fontweight="bold")

    # 16 grey patches in a 4×4 grid representing spatial patches
    grid_x0, grid_y0 = 3.0, 2.6
    for i in range(4):
        for j in range(4):
            axL.add_patch(Rectangle((grid_x0 + j * 0.26, grid_y0 + i * 0.26),
                                     0.22, 0.22,
                                     facecolor="#999999", alpha=0.7,
                                     edgecolor="#666666", linewidth=0.5))
    axL.text(grid_x0 + 4 * 0.26 / 2 + 0.1, 2.4,
             "Spatial patches (T=64)\n4 × 4 = 16 example patches",
             ha="center", va="top", fontsize=8, color="#666666")

    # text on the right
    axL.text(6.0, 4.6,
             "Each Sentinel-2 chip:\n"
             "  • 4096 spatial pixels\n"
             "  • Highly redundant\n"
             "  • Bands collapsed in patch embed",
             ha="left", fontsize=8.5, color="#444444", linespacing=1.4)
    axL.text(6.0, 3.4,
             "Classical ViT attends here\n→ wastes the structural prior\n   that EO data actually has",
             ha="left", fontsize=8.5, color=C["misaligned"],
             style="italic", linespacing=1.4)

    # ============================================================================
    # PANEL B (RIGHT) — 17-method literature scoring summary
    # ============================================================================
    axR.set_xlim(0, 10)
    axR.set_ylim(0, 10)
    axR.axis("off")

    axR.text(5, 9.3,
             "Literature confirmation: 4 of ~35 published QML-EO methods\n"
             "satisfy alignment — exactly those reporting positive results",
             ha="center", fontsize=10.0, fontweight="bold")

    # --- TOP: 4 aligned methods (✅) ---
    aligned_methods = [
        ("QSKA-Hybrid (this paper)", "spectral band-groups G=4 of d=4",
         "+0.022/+0.020 F1 vs ViT (n=100/200)"),
        ("KLIM-QML (Pastori 2025)", "subgrid features (10-30 dim)",
         "lower MSE vs MLP, multiple climates"),
        ("QRC×ENSO (Heron R2 2025)", "time-step + low-d chaotic dynamics",
         "lower MAE vs ESN, all horizons"),
        ("QRC×SST (Tennie 2024)", "small-d time series",
         "improved forecast vs classical reservoir"),
    ]
    y_top = 8.2
    for i, (m, ax_, res) in enumerate(aligned_methods):
        y = y_top - i * 0.85
        # Green check mark
        axR.add_patch(Rectangle((0.2, y - 0.18), 0.5, 0.5,
                                 facecolor=C["aligned"], alpha=0.85,
                                 edgecolor=C["aligned"], linewidth=0.8))
        axR.text(0.45, y + 0.07, "✓", ha="center", va="center",
                 fontsize=14, color="white", fontweight="bold")
        # Method name
        axR.text(0.95, y + 0.18, m, ha="left", va="center",
                 fontsize=9.5, color="black", fontweight="bold")
        # Aligned axis
        axR.text(0.95, y - 0.03, "axis: " + ax_, ha="left", va="center",
                 fontsize=8, color=C["aligned"], style="italic")
        # Result
        axR.text(0.95, y - 0.22, "result: " + res, ha="left", va="center",
                 fontsize=7.5, color="#444444")

    # divider
    axR.plot([0.2, 9.8], [4.5, 4.5], color="#cccccc",
             linewidth=0.6, linestyle="--")

    # --- BOTTOM: 13 misaligned (❌/⚠️) — collapsed counts and a few examples ---
    axR.text(5, 4.15, "31 of ~35 published works do NOT satisfy alignment\n"
                       "(typical pattern: PCA-decorrelation, RGB-only, spatial-patch attention)",
             ha="center", fontsize=9.2, color=C["misaligned"], style="italic")

    misaligned_examples = [
        ("Cherrat 2024 OrthoTransformer", "spatial-patch attention only", "❌"),
        ("Papa 2024 HQNN-EO", "1-qubit head, RGB-only", "❌"),
        ("Sebastianelli QNN4EO 2022", "classical CNN + 4-qubit head", "❌"),
        ("PQK (Otgonbaatar 2022-23)", "PCA-12 destroys band-groups", "⚠️"),
        ("EQGC (Mernyei 2022)", "graph equivariance on spatial graph", "⚠️"),
        ("13 others (see App. C)", "no axis-novel architecture", "❌/⚠️"),
    ]
    y_top2 = 3.4
    for i, (m, why, mark) in enumerate(misaligned_examples):
        y = y_top2 - i * 0.5
        col = "#999933" if mark == "⚠️" else C["misaligned"]
        axR.add_patch(Rectangle((0.2, y - 0.12), 0.5, 0.32,
                                 facecolor=col, alpha=0.6,
                                 edgecolor=col, linewidth=0.6))
        axR.text(0.45, y + 0.04, mark.replace("⚠️", "?"), ha="center", va="center",
                 fontsize=10, color="white", fontweight="bold")
        axR.text(0.95, y + 0.05, m, ha="left", va="center",
                 fontsize=8.5, color="black", fontweight="bold")
        axR.text(0.95, y - 0.10, why, ha="left", va="center",
                 fontsize=7.5, color=col, style="italic")

    fig.suptitle("Structural-prior alignment principle (§3): small Hilbert space matches small structured channel axis",
                 fontsize=12, fontweight="bold", y=0.99)
    plt.savefig(OUTDIR / "fig08_alignment_principle.pdf")
    plt.savefig(OUTDIR / "fig08_alignment_principle.png", dpi=200)
    plt.close()
    print(f"  -> fig08_alignment_principle.{{pdf,png}}")


if __name__ == "__main__":
    fig8()
    print("Fig 8 generated to:", OUTDIR)
