"""Master Fig 1 — Concept (3-panel consolidation, replaces fig01 + fig02 + fig08).

3 panels side by side, sharing visual language with Fig 5 (5-axis decomp):
  Panel A: Alignment principle (small Hilbert ↔ small structured axis)
  Panel B: Token reframe (spatial-patch axis vs spectral-band-group axis)
  Panel C: QSKA-Hybrid architecture (boxes-and-arrows)

Run from quantum_earth/ root:
    python papers/position_paper_neurips_2026/figures/generate_master_fig1_concept.py
"""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch, Circle
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.titlesize": 11, "axes.labelsize": 9.5,
    "axes.linewidth": 0.8, "savefig.dpi": 300, "savefig.bbox": "tight",
})

OUTDIR = Path(__file__).resolve().parent

# Color palette (consistent with Fig 5)
C = {
    "visible": "#4477AA", "red_edge": "#EE6677", "nir": "#228833", "swir": "#CCBB44",
    "sar": "#AA3377",
    "quantum": "#882255", "classical": "#332288",
    "aligned": "#117733", "misaligned": "#CC3311", "neutral": "#888888",
    "highlight": "#DDCC77",
    "panel_bg": "#FAFAFA",
}


def draw_qubit_register(ax, x, y, n_qubits, label, color, scale=1.0):
    """Draw n stacked qubit lines as a small register icon."""
    box_w = 0.6 * scale
    box_h = 0.18 * n_qubits * scale + 0.08
    ax.add_patch(FancyBboxPatch((x, y), box_w, box_h, boxstyle="round,pad=0.02",
                                 facecolor=color, alpha=0.3, edgecolor=color, linewidth=1.4))
    for i in range(n_qubits):
        line_y = y + 0.04 + (i + 0.5) * 0.18 * scale
        ax.plot([x + 0.05, x + box_w - 0.05], [line_y, line_y],
                color=color, linewidth=1.5, alpha=0.85)
    ax.text(x + box_w / 2, y + box_h + 0.06, label, ha="center", va="bottom",
            fontsize=9, color=color, fontweight="bold")


def panel_a_alignment(ax):
    """Panel A: alignment principle — small Hilbert ↔ small structured channel axis."""
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_aspect("equal")
    ax.axis("off")

    # Panel title
    ax.text(5, 9.7, "(A) Alignment principle",
            ha="center", fontsize=12, fontweight="bold", color="#222")
    ax.text(5, 9.1, "small Hilbert space  ↔  small physically-structured input axis",
            ha="center", fontsize=9.5, style="italic", color="#444")

    # NISQ register icon (center-left)
    draw_qubit_register(ax, 1.0, 4.5, 4, "NISQ register\n(4-16 qubits)",
                         C["quantum"], scale=1.3)

    # Aligned axis box (top-right)
    aligned_box = FancyBboxPatch((3.5, 5.7), 6.0, 3.5,
                                  boxstyle="round,pad=0.10",
                                  facecolor=C["aligned"], alpha=0.10,
                                  edgecolor=C["aligned"], linewidth=1.6)
    ax.add_patch(aligned_box)
    ax.text(6.5, 8.85, "✓ ALIGNED axis",
            ha="center", fontsize=10.5, color=C["aligned"], fontweight="bold")
    ax.text(6.5, 8.3, "small + physically-structured + info-dense",
            ha="center", fontsize=8.5, style="italic", color=C["aligned"])

    # Aligned-axis examples
    aligned_examples = [
        "Spectral band-groups (G=4 Sentinel-2)",
        "Polarimetric SAR channels (G=2-4)",
        "Time steps (G=12-60)",
        "Vertical profiles (G=10-50)",
        "Subgrid features (G=10-30)",
    ]
    for i, ex in enumerate(aligned_examples):
        ax.text(3.85, 7.7 - i * 0.42, "•  " + ex,
                ha="left", fontsize=8.5, color="#222")

    # Misaligned axis box (bottom-right)
    mis_box = FancyBboxPatch((3.5, 1.0), 6.0, 3.5,
                              boxstyle="round,pad=0.10",
                              facecolor=C["misaligned"], alpha=0.08,
                              edgecolor=C["misaligned"], linewidth=1.6)
    ax.add_patch(mis_box)
    ax.text(6.5, 4.15, "✗ MISALIGNED axis",
            ha="center", fontsize=10.5, color=C["misaligned"], fontweight="bold")
    ax.text(6.5, 3.6, "large + redundant + info-dilute",
            ha="center", fontsize=8.5, style="italic", color=C["misaligned"])
    misaligned_examples = [
        "Spatial-patch axis (T=64-4096 redundant)",
        "PCA-decorrelated features (axis destroyed)",
        "RGB-truncated bands (10/13 dropped)",
        "Generic CNN features (band-collapsed)",
    ]
    for i, ex in enumerate(misaligned_examples):
        ax.text(3.85, 3.0 - i * 0.42, "•  " + ex,
                ha="left", fontsize=8.5, color="#222")

    # Arrow from qubit register
    ax.annotate("", xy=(3.4, 7.4), xytext=(2.0, 6.4),
                arrowprops=dict(arrowstyle="->", color=C["aligned"], lw=2.0,
                                connectionstyle="arc3,rad=0.2"))
    ax.text(2.4, 7.0, "match", fontsize=9, color=C["aligned"],
            fontweight="bold", style="italic")
    ax.annotate("", xy=(3.4, 2.6), xytext=(2.0, 4.6),
                arrowprops=dict(arrowstyle="->", color=C["misaligned"], lw=1.5,
                                connectionstyle="arc3,rad=-0.2", linestyle="--"))
    ax.text(2.4, 3.5, "wastes\nstructural\nprior", fontsize=8, color=C["misaligned"],
            style="italic", ha="center")

    # Bottom takeaway — boxed for visual emphasis
    ax.text(5, 0.4, "Of ~35 surveyed QML-EO methods, only 4 satisfy alignment — and they are exactly the ones reporting consistent advantage.",
            ha="center", fontsize=8.5, color="#222", style="italic", fontweight="bold",
            bbox=dict(facecolor="#FFFCEE", edgecolor="#998866",
                      boxstyle="round,pad=0.30", alpha=0.95))


def panel_b_tokenreframe(ax):
    """Panel B: token reframe — spatial-patch vs spectral-band-group token."""
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_aspect("equal")
    ax.axis("off")

    ax.text(5, 9.7, "(B) Token reframe",
            ha="center", fontsize=12, fontweight="bold", color="#222")
    ax.text(5, 9.1, "the right token for multispectral EO is the spectral-band-group",
            ha="center", fontsize=9.5, style="italic", color="#444")

    # Left side: classical ViT spatial-patch axis (misaligned)
    left_box = FancyBboxPatch((0.3, 0.7), 4.4, 7.5, boxstyle="round,pad=0.08",
                                facecolor=C["misaligned"], alpha=0.06,
                                edgecolor=C["misaligned"], linewidth=1.4)
    ax.add_patch(left_box)
    ax.text(2.5, 7.85, "✗ classical ViT", ha="center", fontsize=10.5,
            color=C["misaligned"], fontweight="bold")
    ax.text(2.5, 7.40, "spatial-patch axis", ha="center", fontsize=9.0,
            style="italic", color=C["misaligned"])

    # 4×4 spatial patch grid
    grid_x0, grid_y0 = 1.0, 3.7
    for i in range(4):
        for j in range(4):
            ax.add_patch(Rectangle((grid_x0 + j * 0.7, grid_y0 + i * 0.7),
                                    0.62, 0.62,
                                    facecolor="#999", alpha=0.6,
                                    edgecolor="#666", linewidth=0.5))
    ax.text(2.5, 3.30, "T = 64 spatial tokens",
            ha="center", fontsize=10, color="#222", fontweight="bold")
    ax.text(2.5, 2.85, "(4 × 4 grid example shown)",
            ha="center", fontsize=8, color="#555", style="italic")
    ax.text(2.5, 2.30, "~ 4096 spatial sample points\nhighly redundant",
            ha="center", fontsize=8.5, color=C["misaligned"], linespacing=1.4)
    ax.text(2.5, 1.20, "bands collapsed in patch embed",
            ha="center", fontsize=8, color="#333", style="italic")

    # Right side: QSKA spectral-band-group axis (aligned)
    right_box = FancyBboxPatch((5.3, 0.7), 4.4, 7.5, boxstyle="round,pad=0.08",
                                 facecolor=C["aligned"], alpha=0.08,
                                 edgecolor=C["aligned"], linewidth=1.6)
    ax.add_patch(right_box)
    ax.text(7.5, 7.85, "✓ QSKA-Hybrid", ha="center", fontsize=10.5,
            color=C["aligned"], fontweight="bold")
    ax.text(7.5, 7.40, "spectral-band-group axis", ha="center", fontsize=9.0,
            style="italic", color=C["aligned"])

    # 4 colored band-group boxes
    band_data = [
        ("Visible\nB2/B3/B4", C["visible"], "G0"),
        ("Red-edge\nB5/B6/B7", C["red_edge"], "G1"),
        ("NIR\nB8/B8A", C["nir"], "G2"),
        ("SWIR + res.\nB11/B12...", C["swir"], "G3"),
    ]
    box_w = 0.85
    box_h = 1.20
    base_x = 5.65
    for i, (label, color, gid) in enumerate(band_data):
        bx = base_x + i * (box_w + 0.10)
        by = 4.7
        ax.add_patch(Rectangle((bx, by), box_w, box_h,
                                facecolor=color, alpha=0.85,
                                edgecolor=color, linewidth=1.0))
        ax.text(bx + box_w / 2, by + box_h / 2, label,
                ha="center", va="center", fontsize=7.5, color="white",
                fontweight="bold", linespacing=1.1)
        ax.text(bx + box_w / 2, by - 0.25, gid,
                ha="center", fontsize=8, color="#222", fontweight="bold")

    ax.text(7.5, 3.85, "G = 4 band-group tokens",
            ha="center", fontsize=10, color="#222", fontweight="bold")
    ax.text(7.5, 3.40, "(Sentinel-2 sensor-design groups)",
            ha="center", fontsize=8, color="#555", style="italic")
    ax.text(7.5, 2.6, "small + physically structured\ninfo-dense per dimension",
            ha="center", fontsize=8.5, color=C["aligned"], linespacing=1.4)
    ax.text(7.5, 1.20, "fits 4-qubit Hilbert space (2⁴=16 ≥ 4)",
            ha="center", fontsize=8.5, color=C["aligned"], style="italic", fontweight="bold",
            bbox=dict(facecolor="white", edgecolor=C["aligned"],
                      boxstyle="round,pad=0.20", alpha=0.95))


def panel_c_architecture(ax):
    """Panel C: QSKA-Hybrid architecture (boxes-and-arrows pipeline)."""
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_aspect("equal")
    ax.axis("off")

    ax.text(5, 9.7, "(C) QSKA-Hybrid architecture",
            ha="center", fontsize=12, fontweight="bold", color="#222")
    ax.text(5, 9.1, "dual-axis: quantum spectral attention + classical spatial attention",
            ha="center", fontsize=9.5, style="italic", color="#444")

    # 7 stages, vertical pipeline
    stages = [
        # (label, color, y_pos)
        ("Input multispectral cube\n(B × H × W; e.g. 13 × 64 × 64)", "#888", 8.2),
        ("BandPreservingTokenizer\n(depthwise per-band conv)", "#666", 7.0),
        ("Per-band-group projection\nW_proj^(g): R^|G_g| → R^4", "#555", 5.8),
    ]

    # First 3 stages stacked
    for label, color, y in stages:
        box = FancyBboxPatch((1.5, y - 0.45), 7.0, 0.85,
                              boxstyle="round,pad=0.04",
                              facecolor=color, alpha=0.18,
                              edgecolor=color, linewidth=1.2)
        ax.add_patch(box)
        ax.text(5.0, y, label, ha="center", va="center",
                fontsize=8.5, color="#222", linespacing=1.2)
        # Arrow to next
        if y > 6.0:
            ax.annotate("", xy=(5.0, y - 0.55), xytext=(5.0, y - 0.45),
                        arrowprops=dict(arrowstyle="->", color="#666", lw=1.4))

    # Stage 4: dual-path L=4 transformer layers (parallel quantum + classical)
    ax.annotate("", xy=(5.0, 5.0), xytext=(5.0, 5.35),
                arrowprops=dict(arrowstyle="->", color="#666", lw=1.4))

    # Quantum spectral path (left)
    q_box = FancyBboxPatch((0.5, 2.7), 4.0, 2.05,
                            boxstyle="round,pad=0.05",
                            facecolor=C["quantum"], alpha=0.15,
                            edgecolor=C["quantum"], linewidth=1.5)
    ax.add_patch(q_box)
    ax.text(2.5, 4.45, "Quantum spectral attention",
            ha="center", fontsize=9.5, color=C["quantum"], fontweight="bold")
    ax.text(2.5, 4.05, "(over G=4 band-group tokens)",
            ha="center", fontsize=7.5, color=C["quantum"], style="italic")
    ax.text(2.5, 3.55,
            "Butterfly Q.O.L. V/W\n(4 RBS angles each)\n|φ^(g)^T W φ^(g')|² → softmax",
            ha="center", fontsize=7.5, color="#222", linespacing=1.4)

    # Classical spatial path (right)
    cl_box = FancyBboxPatch((5.5, 2.7), 4.0, 2.05,
                             boxstyle="round,pad=0.05",
                             facecolor=C["classical"], alpha=0.15,
                             edgecolor=C["classical"], linewidth=1.5)
    ax.add_patch(cl_box)
    ax.text(7.5, 4.45, "Classical spatial attention",
            ha="center", fontsize=9.5, color=C["classical"], fontweight="bold")
    ax.text(7.5, 4.05, "(over T=64 spatial tokens)",
            ha="center", fontsize=7.5, color=C["classical"], style="italic")
    ax.text(7.5, 3.55,
            "Multi-head MHA\nembed_dim=16, heads=2\n(parameter-matched ViT path)",
            ha="center", fontsize=7.5, color="#222", linespacing=1.4)

    # ⊕ combine
    ax.text(5.0, 3.7, "⊕", ha="center", va="center",
            fontsize=20, color="#222", fontweight="bold")
    ax.text(5.0, 2.95, "L=4 layers", ha="center", fontsize=7.5,
            color="#222", style="italic")

    # Arrows from each path down
    ax.annotate("", xy=(5.0, 2.4), xytext=(2.5, 2.65),
                arrowprops=dict(arrowstyle="->", color=C["quantum"], lw=1.2,
                                connectionstyle="arc3,rad=0.15"))
    ax.annotate("", xy=(5.0, 2.4), xytext=(7.5, 2.65),
                arrowprops=dict(arrowstyle="->", color=C["classical"], lw=1.2,
                                connectionstyle="arc3,rad=-0.15"))

    # Stage 5: per-band-group MLP
    box = FancyBboxPatch((1.5, 1.55), 7.0, 0.65,
                         boxstyle="round,pad=0.04",
                         facecolor="#666", alpha=0.18,
                         edgecolor="#666", linewidth=1.2)
    ax.add_patch(box)
    ax.text(5.0, 1.88, "Per-band-group MLP (preserves band identity)",
            ha="center", va="center", fontsize=8.5, color="#222")

    # Arrow
    ax.annotate("", xy=(5.0, 1.0), xytext=(5.0, 1.45),
                arrowprops=dict(arrowstyle="->", color="#666", lw=1.4))

    # Stage 6: mean-pool + classifier
    box = FancyBboxPatch((1.5, 0.40), 7.0, 0.55,
                         boxstyle="round,pad=0.04",
                         facecolor="#222", alpha=0.18,
                         edgecolor="#222", linewidth=1.2)
    ax.add_patch(box)
    ax.text(5.0, 0.68, "Mean-pool over T spatial tokens  →  Linear classifier",
            ha="center", va="center", fontsize=8.5, color="#222", fontweight="bold")


def master_fig1():
    fig = plt.figure(figsize=(15, 5.5))
    gs = fig.add_gridspec(1, 3, wspace=0.06, left=0.02, right=0.98,
                          top=0.93, bottom=0.04)
    ax_a = fig.add_subplot(gs[0])
    ax_b = fig.add_subplot(gs[1])
    ax_c = fig.add_subplot(gs[2])

    panel_a_alignment(ax_a)
    panel_b_tokenreframe(ax_b)
    panel_c_architecture(ax_c)

    fig.suptitle("Concept: alignment principle, token reframe, and QSKA-Hybrid architecture",
                 fontsize=13, fontweight="bold", y=0.995)

    plt.savefig(OUTDIR / "master_fig1_concept.pdf")
    plt.savefig(OUTDIR / "master_fig1_concept.png", dpi=200)
    plt.close()
    print(f"  -> master_fig1_concept.{{pdf,png}}")


if __name__ == "__main__":
    master_fig1()
    print("Master Fig 1 generated to:", OUTDIR)
