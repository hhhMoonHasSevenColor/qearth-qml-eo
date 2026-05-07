"""Figure 1 (HEADLINE) — Token Reframe.

Visual contrast of the C1 contribution: prior QViT work attends over spatial-patch
tokens (left); QSKA attends over spectral-band-group tokens (right). The headline
position paper claim is that for multispectral Earth observation, the
spectral-band-group is the right token, not the spatial patch.

Renders both PNG (preview) and PDF (NeurIPS submission). Run:

    python fig01_token_reframe.py
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np


# -----------------------------------------------------------------------------
# Style
# -----------------------------------------------------------------------------

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.linewidth": 0.8,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

# Color palette (colorblind-friendly)
C_VIS = "#4477AA"      # Visible
C_RED = "#EE6677"      # Red-edge
C_NIR = "#228833"      # NIR
C_SWIR = "#CCBB44"     # SWIR + residual
C_SAR = "#AA3377"      # SAR (G=5 extension)
C_PATCH = "#BBBBBB"    # spatial patch (grey, mixed bands)
C_QUANTUM = "#882255"  # quantum-attention emphasis
C_CLASSICAL = "#332288"  # classical-attention emphasis
C_FRAME = "#444444"

BAND_GROUP_COLORS = [C_VIS, C_RED, C_NIR, C_SWIR]
BAND_GROUP_NAMES = ["Visible\n(B2,B3,B4)", "Red-edge\n(B5,B6,B7)",
                    "NIR\n(B8,B8A)", "SWIR+res\n(B11,B12,B1,B9,B10)"]


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------


def draw_band_cube(ax, x0, y0, w, h, n_bands=13, title=None, label=None):
    """Draw a multispectral cube as a stack of horizontal band slices."""
    band_h = h / n_bands
    # Color the slices by Sentinel-2 band-group physics
    band_colors = (
        [C_VIS] * 3 + [C_RED] * 3 + [C_NIR] * 2 + [C_SWIR] * 2 + [C_SWIR] * 3
    )
    for b in range(n_bands):
        ax.add_patch(Rectangle((x0, y0 + b * band_h), w, band_h,
                               facecolor=band_colors[b], alpha=0.55,
                               edgecolor="white", linewidth=0.5))
    # Outline
    ax.add_patch(Rectangle((x0, y0), w, h, facecolor="none",
                           edgecolor=C_FRAME, linewidth=1.0))
    if title is not None:
        ax.text(x0 + w / 2, y0 + h + 0.04, title, ha="center", va="bottom",
                fontsize=10, fontweight="bold")
    if label is not None:
        ax.text(x0 + w / 2, y0 - 0.06, label, ha="center", va="top", fontsize=8.5,
                color=C_FRAME)


def draw_spatial_patches(ax, x0, y0, w, h, n_per_side=4, alpha=0.7):
    """Draw a 4×4 spatial-patch grid on top of a multispectral image (left side)."""
    pw = w / n_per_side
    ph = h / n_per_side
    # Each patch is grey because it's an aggregation of all bands at one spatial location
    for i in range(n_per_side):
        for j in range(n_per_side):
            ax.add_patch(Rectangle((x0 + j * pw, y0 + i * ph), pw, ph,
                                   facecolor=C_PATCH, alpha=alpha,
                                   edgecolor=C_FRAME, linewidth=0.5))


def draw_band_groups(ax, x0, y0, w, h, alpha=0.9):
    """Draw G=4 band-groups stacked vertically, colored by Sentinel-2 physics."""
    sizes = [3, 3, 2, 5]   # group cardinalities
    total = sum(sizes)
    cy = y0
    for g, (sz, c, name) in enumerate(zip(sizes, BAND_GROUP_COLORS, BAND_GROUP_NAMES)):
        gh = h * sz / total
        ax.add_patch(Rectangle((x0, cy), w, gh, facecolor=c, alpha=alpha,
                               edgecolor="white", linewidth=1.0))
        # Label inside
        ax.text(x0 + w / 2, cy + gh / 2, name, ha="center", va="center",
                fontsize=7.2, color="white", fontweight="bold")
        cy += gh


def draw_token(ax, cx, cy, r, color, label=None, label_color="white", fs=8):
    circ = mpatches.Circle((cx, cy), r, facecolor=color, edgecolor=C_FRAME,
                           linewidth=0.8)
    ax.add_patch(circ)
    if label is not None:
        ax.text(cx, cy, label, ha="center", va="center", fontsize=fs,
                color=label_color, fontweight="bold")


def draw_attention_lines(ax, src_pts, dst_pts, color, alpha=0.18, lw=0.6):
    """Draw all-to-all attention lines between two token sets."""
    for sp in src_pts:
        for dp in dst_pts:
            ax.plot([sp[0], dp[0]], [sp[1], dp[1]],
                    color=color, alpha=alpha, linewidth=lw, zorder=1)


def draw_arrow(ax, start, end, color=C_FRAME, lw=1.2, mutation_scale=14, ls="-"):
    arr = FancyArrowPatch(start, end, arrowstyle="->", color=color, lw=lw,
                          mutation_scale=mutation_scale, linestyle=ls)
    ax.add_patch(arr)


# -----------------------------------------------------------------------------
# Main figure
# -----------------------------------------------------------------------------


def main(out_dir: Path):
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(11.0, 4.6),
                                     gridspec_kw={"wspace": 0.05})

    for ax in (ax_l, ax_r):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 5.4)
        ax.set_aspect("equal")
        ax.axis("off")

    # =========================================================================
    # LEFT — Prior QViT: spatial-patch attention on multispectral
    # =========================================================================

    ax_l.set_title("Prior QViT (Cherrat 2024 / Papa 2024 / HQViT)\n"
                   "Spatial-patch tokens — bands collapsed",
                   fontsize=10.5, color=C_FRAME, pad=8)

    # 1. Multispectral cube on the left
    draw_band_cube(ax_l, 0.5, 1.4, 1.4, 2.6, n_bands=13,
                   label="13-band\nSentinel-2")

    # 2. Patch-tokenization arrow
    draw_arrow(ax_l, (2.05, 2.7), (3.0, 2.7), color=C_FRAME, lw=1.4)
    ax_l.text(2.55, 3.05, "patch\ntokenize", ha="center", va="bottom",
              fontsize=7.5, style="italic")

    # 3. Spatial patch grid (each grey because bands collapsed into d-dim embedding)
    draw_spatial_patches(ax_l, 3.2, 1.5, 2.0, 2.4, n_per_side=4)
    ax_l.text(4.2, 1.3, "T = 16 spatial patches\n(each = mixed-band embed)",
              ha="center", va="top", fontsize=8, color=C_FRAME)

    # 4. Token sequence (16 tokens)
    seq_y = 4.7
    seq_xs = np.linspace(3.2, 7.4, 16)
    for x in seq_xs:
        draw_token(ax_l, x, seq_y, 0.13, C_PATCH, label=None, fs=7)
    ax_l.text(5.3, 5.05, "token sequence  (T = 16, d = embed)",
              ha="center", va="bottom", fontsize=8.5, color=C_FRAME, style="italic")

    # 5. Attention block — all-to-all attention (16² = 256 attention pairs)
    src_pts = [(x, seq_y) for x in seq_xs]
    draw_attention_lines(ax_l, src_pts, src_pts, color=C_CLASSICAL, alpha=0.10, lw=0.4)

    # Attention block label
    ax_l.add_patch(FancyBboxPatch((6.0, 1.7), 3.5, 2.0,
                                   boxstyle="round,pad=0.05", facecolor="white",
                                   edgecolor=C_CLASSICAL, linewidth=1.5))
    ax_l.text(7.75, 3.15, "Spatial attention\nT × T = 256 pairs",
              ha="center", va="center", fontsize=10, color=C_CLASSICAL,
              fontweight="bold")
    ax_l.text(7.75, 2.35, "Quantum kernel\nover spatial tokens",
              ha="center", va="center", fontsize=8.5, color=C_FRAME)
    ax_l.text(7.75, 1.85, r"$A_{ij}=|\phi_i^\top W \phi_j|^2$",
              ha="center", va="center", fontsize=8.5, color=C_FRAME)

    # 6. Bottom critique
    ax_l.text(5.0, 0.55,
              "→ Bands are mixed in the patch embedding;\n"
              "spectral relationships among B2/B5/B8/B11 are flattened.",
              ha="center", va="center", fontsize=8.5, color=C_FRAME, style="italic")
    # Frame
    for spine in ["left", "right", "top", "bottom"]:
        ax_l.add_patch(Rectangle((0.05, 0.05), 9.9, 5.3, facecolor="none",
                                 edgecolor=C_CLASSICAL, linewidth=1.0, alpha=0.4))

    # =========================================================================
    # RIGHT — QSKA: spectral-band-group attention (this paper)
    # =========================================================================

    ax_r.set_title("QSKA (this paper)\n"
                   "Spectral-band-group tokens — physics-grouped",
                   fontsize=10.5, color=C_QUANTUM, pad=8)

    # 1. Same multispectral cube
    draw_band_cube(ax_r, 0.5, 1.4, 1.4, 2.6, n_bands=13,
                   label="13-band\nSentinel-2")

    # 2. Band-group partition arrow
    draw_arrow(ax_r, (2.05, 2.7), (3.0, 2.7), color=C_FRAME, lw=1.4)
    ax_r.text(2.55, 3.05, "band-group\npartition", ha="center", va="bottom",
              fontsize=7.5, style="italic")

    # 3. G=4 spectral band-groups (colored by physics)
    draw_band_groups(ax_r, 3.2, 1.45, 1.5, 2.5)
    ax_r.text(3.95, 1.25, "G = 4 band-groups\n(Sentinel-2 physics)",
              ha="center", va="top", fontsize=8, color=C_FRAME)

    # 4. Token sequence (4 tokens, large + colored)
    seq_y = 4.7
    seq_xs = np.linspace(5.2, 7.4, 4)
    short_names = ["VIS", "R-E", "NIR", "SWIR"]
    for x, c, name in zip(seq_xs, BAND_GROUP_COLORS, short_names):
        draw_token(ax_r, x, seq_y, 0.22, c, label=name, fs=7)
    ax_r.text(6.3, 5.1, "token sequence  (G = 4, d = 4 per group)",
              ha="center", va="bottom", fontsize=8.5, color=C_FRAME, style="italic")

    # 5. Attention block — all-to-all attention (4² = 16 attention pairs, much smaller)
    src_pts = [(x, seq_y) for x in seq_xs]
    draw_attention_lines(ax_r, src_pts, src_pts, color=C_QUANTUM, alpha=0.45, lw=1.2)

    # 6. Quantum attention block label
    ax_r.add_patch(FancyBboxPatch((6.0, 1.7), 3.5, 2.0,
                                   boxstyle="round,pad=0.05", facecolor="white",
                                   edgecolor=C_QUANTUM, linewidth=1.5))
    ax_r.text(7.75, 3.15, "Spectral attention\nG × G = 16 pairs",
              ha="center", va="center", fontsize=10, color=C_QUANTUM,
              fontweight="bold")
    ax_r.text(7.75, 2.35, "Quantum kernel\nover band-group tokens",
              ha="center", va="center", fontsize=8.5, color=C_FRAME)
    ax_r.text(7.75, 1.85, r"$A_{gg'}=|\phi^{(g)\top}\!\!\!W\phi^{(g')}|^2$",
              ha="center", va="center", fontsize=8.5, color=C_FRAME)

    # 7. Bottom critique
    ax_r.text(5.0, 0.55,
              "→ Band identity preserved end-to-end;\n"
              "spectral relationships are the attention substrate.",
              ha="center", va="center", fontsize=8.5, color=C_QUANTUM, style="italic",
              fontweight="bold")
    # Frame
    ax_r.add_patch(Rectangle((0.05, 0.05), 9.9, 5.3, facecolor="none",
                             edgecolor=C_QUANTUM, linewidth=1.0, alpha=0.6))

    # =========================================================================
    # Suptitle
    # =========================================================================
    fig.suptitle("The right token for QML × multispectral EO is the "
                 "spectral-band-group, not the spatial patch",
                 fontsize=11.5, fontweight="bold", y=1.02, color="#222222")

    # Save
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf = out_dir / "fig01_token_reframe.pdf"
    png = out_dir / "fig01_token_reframe.png"
    fig.savefig(pdf)
    fig.savefig(png, dpi=200)
    print(f"Saved: {pdf}")
    print(f"Saved: {png}")
    plt.close(fig)


if __name__ == "__main__":
    here = Path(__file__).parent
    main(here)
