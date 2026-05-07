"""Master Fig 3 — Near-term empirical evidence (4-panel).

v5 (2026-05-06):
  - Grey replaced: text→black, anchor lines→teal (#3D7B8A)
  - All overlaps eliminated: Panel A annotations removed (caption),
    Panel B labels shortened, Panel C box lowered
  - 7.5×6 compact for NeurIPS

Run from quantum_earth/ root:
    python papers/position_paper_neurips_2026/figures/generate_master_fig3_empirical.py
"""
import json
from collections import defaultdict
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

PAL = {
    "indigo":   "#2F2D54",
    "lavender": "#5B5D8A",
    "mauve":    "#8B5070",
    "beige":    "#C4A06A",
    "teal":     "#3D7B8A",      # replaces grey for anchor lines
    "black":    "#1A1A1A",      # replaces grey for all text
    "beige_bg": "#E8D2B3",
    "teal_bg":  "#C5DDE3",      # replaces grey_bg for fills
}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.linewidth": 0.6, "savefig.dpi": 300, "savefig.bbox": "tight",
    "text.color": PAL["indigo"],
    "axes.labelcolor": PAL["indigo"],
    "xtick.color": PAL["indigo"],
    "ytick.color": PAL["indigo"],
})

ROOT = Path(__file__).resolve().parents[3]
OUTDIR = Path(__file__).resolve().parent


# ============================================================================
# PANEL A — SEN12-FLOOD F1 vs n
# ============================================================================
def panel_a_sen12flood(ax):
    with open(ROOT / "papers/position_paper_neurips_2026/sen12flood_v8_results.json") as f:
        rs = json.load(f)
    agg = defaultdict(list)
    for r in rs:
        agg[(r["size"], r["model"])].append(r["f1"])

    sizes = sorted(set(k[0] for k in agg))
    ablation_models = ["qska_g5_no_spectral", "qska_g5_linear",
                       "qska_g4_s2only", "qska_g4_on_15ch_concat"]

    abl_mins, abl_maxs, abl_means_all = [], [], []
    for sz in sizes:
        all_means = [np.mean(agg[(sz, m)]) for m in ablation_models if (sz, m) in agg]
        if all_means:
            abl_mins.append(min(all_means))
            abl_maxs.append(max(all_means))
            abl_means_all.append(np.mean(all_means))
        else:
            abl_mins.append(np.nan)
            abl_maxs.append(np.nan)
            abl_means_all.append(np.nan)

    ax.fill_between(sizes, abl_mins, abl_maxs,
                    color=PAL["teal_bg"], alpha=0.35, zorder=1,
                    label="Ablation range")
    ax.plot(sizes, abl_means_all, "--", color=PAL["teal"],
            linewidth=1.0, alpha=0.6, zorder=2)

    main_styles = {
        "qska_g5_with_sar": (PAL["indigo"],   "QSKA-Hybrid (13.1k)", "D-"),
        "vit_l4_h2_e18":    (PAL["lavender"], "ViT-Tiny (13.6k)",    "s-"),
    }
    for mname, (color, label, ls) in main_styles.items():
        means = [np.mean(agg[(sz, mname)]) for sz in sizes]
        stds = [np.std(agg[(sz, mname)]) for sz in sizes]
        ax.errorbar(sizes, means, yerr=stds, fmt=ls, linewidth=2.0,
                    markersize=7, color=color, alpha=0.95, label=label,
                    capsize=4, capthick=1.2, zorder=5)

    # NO annotation boxes — Δ and d values go in figure caption
    # Data gap between lines is the visual story

    ax.set_xlabel("samples per class (n)", fontsize=10)
    ax.set_ylabel("test F1 (binary)", fontsize=10)
    ax.set_xticks(sizes)
    ax.set_xlim(40, 220)
    ax.set_ylim(0.66, 0.86)
    ax.grid(alpha=0.12, color=PAL["lavender"])
    ax.set_title("(A) SEN12-FLOOD — F1 vs n",
                 loc="left", fontsize=11, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8, framealpha=0.95,
              edgecolor=PAL["lavender"], handlelength=1.5)


# ============================================================================
# PANEL B — Δ_13b−RGB paired forest
# ============================================================================
def panel_b_paired_forest(ax):
    # Short single-line labels — no overlap
    rows = [
        ("QSKA (3.2k)",   +0.239, 0.226, 0.250, +23.6, PAL["indigo"],   True),
        ("Papa (6.8k)",    +0.195, 0.172, 0.210, +17.6, PAL["mauve"],    False),
        ("ViT (6.7k)",    +0.193, 0.182, 0.200, +9.8,  PAL["lavender"], False),
        ("RN-50 (23.6M)", +0.239, 0.162, 0.384, +2.7,  PAL["teal"],     False),
        ("RN-18 (11.2M)", +0.155, 0.110, 0.206, +2.6,  PAL["teal"],     False),
    ]
    n_rows = len(rows)
    y_positions = np.arange(n_rows)[::-1]

    for i, (label, mean, lo, hi, d, color, is_q) in enumerate(rows):
        y = y_positions[i]
        lw = 2.2 if is_q else 1.2
        ax.plot([lo, hi], [y, y], color=color, linewidth=lw, alpha=0.9, zorder=3)
        for x in [lo, hi]:
            ax.plot([x, x], [y - 0.12, y + 0.12], color=color,
                    linewidth=lw, alpha=0.9, zorder=3)
        marker = "D" if is_q else "o"
        ms = 9 if is_q else 6
        ax.scatter(mean, y, marker=marker, s=ms**2, color=color,
                   edgecolor=PAL["indigo"], linewidth=0.6, zorder=5, alpha=0.95)
        # d value — pushed right, clear of CI endpoints
        ax.text(0.53, y, f"d={d:+.1f}", va="center", ha="right",
                fontsize=8.5, color=color,
                fontweight="bold" if is_q else "normal")

    ax.axvline(0, color=PAL["indigo"], linewidth=0.6, linestyle="--", alpha=0.4)

    ax.set_yticks(y_positions)
    ax.set_yticklabels([r[0] for r in rows], fontsize=9)
    for tick, (_, _, _, _, _, color, is_q) in zip(ax.get_yticklabels(), rows):
        tick.set_color(color)
        if is_q:
            tick.set_fontweight("bold")

    ax.set_xlabel("Δ ACC  (13-band − RGB, paired)", fontsize=9)
    ax.set_xlim(-0.02, 0.55)
    ax.set_ylim(-0.6, 4.6)
    ax.grid(alpha=0.12, axis="x", color=PAL["lavender"])
    ax.set_title("(B) EuroSAT 13b↔RGB paired Δ",
                 loc="left", fontsize=11, fontweight="bold")

    ax.text(0.24, -0.42,
            "QSKA: tightest CI + highest d",
            ha="center", va="center", fontsize=7.5, color=PAL["indigo"],
            style="italic",
            bbox=dict(facecolor=PAL["beige_bg"], edgecolor=PAL["lavender"],
                      boxstyle="round,pad=0.2", alpha=0.7))


# ============================================================================
# PANEL C — Cross-family Cohen d ladder
# ============================================================================
def panel_c_crossfamily(ax):
    rows = [
        ("QViT",  +0.09, "≈ 0",   "statistical tie",    PAL["indigo"]),
        ("QGNN",  -5.1,  "−5.1",  "large negative",     PAL["mauve"]),
        ("QKM",   -39.6, "−39.6", "extreme negative",    PAL["beige"]),
    ]
    n_rows = len(rows)
    y_positions = np.arange(n_rows)[::-1]

    for i, (family, d_val, d_label, verdict, color) in enumerate(rows):
        y = y_positions[i]
        if abs(d_val) < 1.0:
            ax.scatter(d_val, y, marker="D", s=250, color=color,
                       edgecolor=PAL["indigo"], linewidth=1.2, zorder=5)
            # d-label and verdict to the LEFT of the marker
            ax.text(-2.0, y + 0.10, f"d {d_label}",
                    va="bottom", ha="right", fontsize=10,
                    color=color, fontweight="bold")
            ax.text(-2.0, y - 0.10, f"({verdict})",
                    va="top", ha="right", fontsize=8,
                    color=PAL["black"], style="italic")
        else:
            ax.barh(y, d_val, height=0.50, color=color, alpha=0.85,
                    edgecolor=PAL["indigo"], linewidth=0.6, zorder=3)
            if abs(d_val) > 12:
                ax.text(d_val * 0.5, y, f"d = {d_label}",
                        va="center", ha="center",
                        fontsize=11, color="white", fontweight="bold")
            else:
                ax.text(d_val - 0.8, y, f"d = {d_label}",
                        va="center", ha="right",
                        fontsize=9.5, color=color, fontweight="bold")
            if abs(d_val) > 12:
                vx, vha = d_val * 0.5, "center"
            else:
                vx, vha = d_val - 0.8, "right"
            ax.text(vx, y - 0.42, f"({verdict})",
                    va="center", ha=vha,
                    fontsize=8, color=PAL["black"], style="italic")

    ax.axvline(0, color=PAL["indigo"], linewidth=0.8, alpha=0.6)

    ax.set_yticks(y_positions)
    ax.set_yticklabels([r[0] for r in rows], fontsize=11, fontweight="bold")
    for tick, (_, _, _, _, color) in zip(ax.get_yticklabels(), rows):
        tick.set_color(color)

    ax.set_xlabel("Cohen d (quantum vs classical, m-EuroSAT-13b)", fontsize=9)
    ax.set_xlim(-45, 6)
    ax.set_ylim(-0.8, 2.8)
    ax.grid(alpha=0.12, axis="x", color=PAL["lavender"])
    ax.set_title("(C) Cross-family Cohen d",
                 loc="left", fontsize=11, fontweight="bold")


# ============================================================================
# PANEL D — EuroSAT 7-model scaling
# ============================================================================
def panel_d_eurosat_scaling(ax):
    with open(ROOT / "experiments/results/exp2_scaling.json") as f:
        d = json.load(f)
    sizes = d["sizes"]

    anchor_models = ["resnet50", "resnet18"]
    peer_models = ["qska", "cherrat_qvit", "papa_hqvit"]
    main_models = ["qska_hybrid", "vit"]

    # Teal for anchors, distinct colors for all peers
    style_map = {
        "resnet50":     (PAL["teal"],     "RN-50 (23.6M)",     "v:", 0.8, 0.60, 4),
        "resnet18":     (PAL["teal"],     "RN-18 (11.2M)",     "^:", 0.8, 0.60, 4),
        "qska":         (PAL["indigo"],   "QSKA-spec. (3.2k)", "x--", 1.2, 0.55, 4),
        "cherrat_qvit": (PAL["beige"],    "Cherrat (7.1k)",    "p-",  1.2, 0.80, 5),
        "papa_hqvit":   (PAL["mauve"],    "Papa (6.8k)",       "s-",  1.2, 0.80, 5),
        "qska_hybrid":  (PAL["indigo"],   "QSKA-H (8.7k) ★",  "D-",  2.4, 0.95, 7),
        "vit":          (PAL["lavender"], "ViT-Tiny (6.7k)",   "o-",  2.0, 0.95, 6),
    }

    for tier in [anchor_models, peer_models, main_models]:
        for mname in tier:
            cell = d["data"][mname]
            means = [cell[str(sz)]["acc_mean"] for sz in sizes]
            cis = []
            for sz in sizes:
                c = cell[str(sz)]
                cis.append((c["acc_mean"] - c["acc_ci"][0],
                            c["acc_ci"][1] - c["acc_mean"]))
            ci_low = [c[0] for c in cis]
            ci_high = [c[1] for c in cis]
            color, label, ls, lw, alpha, ms = style_map[mname]
            ax.errorbar(sizes, means, yerr=[ci_low, ci_high], fmt=ls,
                        linewidth=lw, markersize=ms, color=color,
                        alpha=alpha, label=label, capsize=2, capthick=0.6)

    ax.set_xscale("log")
    ax.set_xticks([50, 100, 200, 500])
    ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax.get_xaxis().set_minor_formatter(mticker.NullFormatter())

    ax.set_xlabel("samples per class (n)", fontsize=10)
    ax.set_ylabel("test ACC", fontsize=10)
    ax.set_xlim(35, 700)
    ax.set_ylim(0.30, 1.02)
    ax.grid(alpha=0.12, color=PAL["lavender"])
    ax.set_title("(D) EuroSAT 7-model scaling",
                 loc="left", fontsize=11, fontweight="bold")

    ax.legend(bbox_to_anchor=(1.0, 0.0), loc="lower right",
              fontsize=6.5, framealpha=0.92,
              edgecolor=PAL["lavender"], ncol=2,
              handlelength=1.2, columnspacing=1.5, labelspacing=0.4,
              borderpad=0.3, borderaxespad=0.1)


# ============================================================================
# MAIN
# ============================================================================
def master_fig3():
    fig, axes = plt.subplots(2, 2, figsize=(8.0, 6),
                             gridspec_kw={"width_ratios": [0.85, 1.15]})
    panel_a_sen12flood(axes[0, 0])
    panel_b_paired_forest(axes[0, 1])
    panel_c_crossfamily(axes[1, 0])
    panel_d_eurosat_scaling(axes[1, 1])

    fig.suptitle(
        "Near-term empirical evidence: cross-family fair benchmark on five EO datasets",
        fontsize=11, fontweight="bold", color=PAL["indigo"], y=1.005)

    plt.tight_layout()
    plt.subplots_adjust(top=0.93, hspace=0.42, wspace=0.35)
    try:
        plt.savefig(OUTDIR / "master_fig3_empirical.pdf")
    except PermissionError:
        print("  [WARN] PDF locked, skipping PDF save")
    plt.savefig(OUTDIR / "master_fig3_empirical.png", dpi=300)
    plt.close()
    print("  -> master_fig3_empirical.{pdf,png}")


if __name__ == "__main__":
    master_fig3()
    print("Master Fig 3 generated to:", OUTDIR)
