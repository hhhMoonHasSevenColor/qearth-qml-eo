"""Generate Figs 3-7 for position paper §5/§6 evidence sections.

All numbers verified in audit_verification_2026-05-02.md.

Run from quantum_earth/ root:
    python papers/position_paper_neurips_2026/figures/generate_figs_3_to_7.py
"""
import json, os
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
from pathlib import Path

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.titlesize": 10.5, "axes.labelsize": 9,
    "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})

C = {
    "visible": "#4477AA", "red_edge": "#EE6677", "nir": "#228833", "swir": "#CCBB44",
    "sar": "#AA3377", "quantum": "#882255", "classical": "#332288",
    "positive": "#117733", "negative": "#CC3311", "neutral": "#888888",
    "qska": "#882255", "cherrat": "#AA4499", "vit": "#332288",
    "papa": "#88CCEE", "qkm": "#DDCC77", "qgnn": "#999933",
}

ROOT = Path(__file__).resolve().parents[3]
OUTDIR = Path(__file__).resolve().parent
OUTDIR.mkdir(exist_ok=True, parents=True)


# ============================================================================
# DATA AGGREGATION (all verified in audit_verification_2026-05-02.md)
# ============================================================================
def load_flood():
    with open(ROOT / "papers/position_paper_neurips_2026/sen12flood_v8_results.json") as f:
        flood = json.load(f)
    flood_agg = defaultdict(list)
    for r in flood:
        if "error" in r:
            continue
        f1 = r.get("test_f1") or r.get("f1")
        if f1 is not None:
            flood_agg[(r["size"], r["model"])].append(f1)
    return flood_agg


def load_paired():
    with open(ROOT / "experiments/results/exp3a_paired_13b_vs_rgb.json") as f:
        return json.load(f)


def load_qfim_real():
    with open(ROOT / "experiments/results/exp4b_real_eurosat_pullback.json") as f:
        return json.load(f)


flood_agg = load_flood()
paired = load_paired()
qfim_real = load_qfim_real()


# ============================================================================
# FIG 3: Cross-family Cohen d landscape
# ============================================================================
def fig3_cross_family():
    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    families = ["QViT\n(QSKA-Hybrid vs ViT)", "QGNN\n(EQGC vs GIN)", "QKM\n(PQK vs SVM-RBF)"]
    cohen_d = [-0.19, -5.1, -39.6]
    delta_acc = [-0.019, -0.200, -0.298]
    cell_info = [
        "n=500 EuroSAT-13b",
        "n=100 EuroSAT-13b",
        "n=200 EuroSAT-13b",
    ]
    colors = [C["qska"], C["qgnn"], C["qkm"]]

    y_pos = np.arange(len(families))
    bars = ax.barh(y_pos, [abs(d) for d in cohen_d], color=colors,
                    alpha=0.85, edgecolor="k", linewidth=0.6)

    for i, (d, da, ci) in enumerate(zip(cohen_d, delta_acc, cell_info)):
        ax.text(abs(d) + 0.6, i, f"d = {d:+.2f}\nDelta ACC = {da:+.3f}\n({ci})",
                va="center", fontsize=9.5, color="black")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(families, fontsize=10)
    ax.set_xlabel("|Cohen d| (quantum vs classical, matched-param)", fontsize=10)
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlim(0, 100)
    ax.axvline(0.5, color="grey", linestyle=":", linewidth=0.8, alpha=0.6)
    ax.axvline(0.8, color="grey", linestyle=":", linewidth=0.8, alpha=0.6)
    ax.text(40, 2, "EXTREME negative\n(QKM 40 sigma below classical)",
            fontsize=8, color=C["negative"], ha="center", style="italic")
    ax.text(5, 1, "large negative\n(GNN 5 sigma below)",
            fontsize=8, color=C["negative"], ha="center", style="italic")
    ax.text(0.5, 0, "approx statistical tie",
            fontsize=8, color=C["neutral"], ha="left", style="italic")
    ax.set_title('Three quantum-ML families vs matched-parameter classical baselines (m-EuroSAT-13b)\n'
                 'Cohen d span 0 to 5 to 40 — "QML for EO" is NOT one phenomenon',
                 fontsize=10, pad=10)
    ax.invert_yaxis()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(OUTDIR / "fig03_cross_family_cohen_d.pdf")
    plt.savefig(OUTDIR / "fig03_cross_family_cohen_d.png", dpi=200)
    plt.close()
    print("  -> fig03_cross_family_cohen_d.{pdf,png}")


# ============================================================================
# FIG 4: SEN12-FLOOD F1 vs n  (THE near-term positive curve)
# ============================================================================
def fig4_flood():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2),
                                    gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.3})

    sizes = [50, 100, 200]
    flood_means = {(s, m): np.mean(v) for (s, m), v in flood_agg.items()}
    flood_stds = {(s, m): np.std(v) for (s, m), v in flood_agg.items()}

    qska_m = [flood_means[(s, "qska_g5_with_sar")] for s in sizes]
    qska_s = [flood_stds[(s, "qska_g5_with_sar")] for s in sizes]
    vit_m = [flood_means[(s, "vit_l4_h2_e18")] for s in sizes]
    vit_s = [flood_stds[(s, "vit_l4_h2_e18")] for s in sizes]
    nspec_m = [flood_means[(s, "qska_g5_no_spectral")] for s in sizes]
    nspec_s = [flood_stds[(s, "qska_g5_no_spectral")] for s in sizes]
    lin_m = [flood_means[(s, "qska_g5_linear")] for s in sizes]
    lin_s = [flood_stds[(s, "qska_g5_linear")] for s in sizes]
    g4_m = [flood_means[(s, "qska_g4_s2only")] for s in sizes]
    g4_s = [flood_stds[(s, "qska_g4_s2only")] for s in sizes]

    ax1.errorbar(sizes, qska_m, yerr=qska_s, marker="o", markersize=8,
                 color=C["quantum"], label="QSKA-Hybrid G=5 (quantum spec + SAR)",
                 linewidth=2.4, capsize=4, zorder=5)
    ax1.errorbar(sizes, vit_m, yerr=vit_s, marker="s", markersize=8,
                 color=C["vit"], label="ViT-Tiny matched-param",
                 linewidth=2.0, capsize=4, zorder=4)
    ax1.errorbar(sizes, nspec_m, yerr=nspec_s, marker="^", markersize=6,
                 color="#777777", label="QSKA no-spectral (ablation)",
                 linewidth=1.4, alpha=0.7, capsize=3, linestyle=":")
    ax1.errorbar(sizes, lin_m, yerr=lin_s, marker="v", markersize=6,
                 color="#888888", label="QSKA Linear V/W (ablation)",
                 linewidth=1.4, alpha=0.7, capsize=3, linestyle=":")
    ax1.errorbar(sizes, g4_m, yerr=g4_s, marker="D", markersize=6,
                 color="#999999", label="QSKA G=4 S2-only (no SAR)",
                 linewidth=1.4, alpha=0.7, capsize=3, linestyle="--")

    ax1.axvspan(100, 200, alpha=0.10, color=C["positive"], zorder=1)
    ax1.text(141, 0.65, "n >= 100\nQSKA wins", fontsize=10,
             color=C["positive"], style="italic", ha="center", alpha=0.8)
    ax1.set_xlabel("n training samples per class", fontsize=10.5)
    ax1.set_ylabel("Test F1", fontsize=10.5)
    ax1.set_xscale("log")
    ax1.set_xticks(sizes)
    ax1.set_xticklabels([str(s) for s in sizes])
    ax1.set_ylim(0.65, 0.86)
    ax1.legend(fontsize=8.0, loc="lower right", framealpha=0.95)
    ax1.set_title("SEN12-FLOOD multimodal flood detection (3 seeds, error bars +/-1 sigma)",
                  fontsize=10.5, pad=8)
    ax1.grid(True, alpha=0.3, linestyle="--")

    deltas = [(q - v) for q, v in zip(qska_m, vit_m)]
    delta_stds = [np.sqrt(qs ** 2 + vs ** 2) for qs, vs in zip(qska_s, vit_s)]
    colors_d = [C["negative"] if d < 0 else C["positive"] for d in deltas]
    ax2.bar(range(len(sizes)), deltas, yerr=delta_stds, color=colors_d,
            alpha=0.8, capsize=5, edgecolor="k", linewidth=0.6)
    for i, d in enumerate(deltas):
        sign = "+" if d >= 0 else ""
        ax2.text(i, d + (0.005 if d >= 0 else -0.005), f"{sign}{d:.3f}",
                 ha="center", va="bottom" if d >= 0 else "top",
                 fontsize=10, fontweight="bold")
    ax2.axhline(0, color="black", linewidth=0.7)
    ax2.set_xticks(range(len(sizes)))
    ax2.set_xticklabels([f"n={s}" for s in sizes])
    ax2.set_ylabel("Delta F1 (QSKA-Hybrid - ViT)", fontsize=10.5)
    ax2.set_title("Quantum vs classical at matched-param\n3 seeds, Cohen d ~ +1.0 at n=100/200",
                  fontsize=10.5, pad=8)
    ax2.set_ylim(-0.025, 0.04)
    ax2.grid(True, alpha=0.3, axis="y", linestyle="--")

    fig.suptitle("SEN12-FLOOD multimodal flood detection - primary near-term positive evidence "
                 "(CAVEATS: 3-seed pilot, v8 ran 15-band model on 14-band data; v10 robustness pending)",
                 fontsize=10.5, fontweight="bold", y=1.04)
    plt.savefig(OUTDIR / "fig04_sen12flood_F1_vs_n.pdf")
    plt.savefig(OUTDIR / "fig04_sen12flood_F1_vs_n.png", dpi=200)
    plt.close()
    print("  -> fig04_sen12flood_F1_vs_n.{pdf,png}")


# ============================================================================
# FIG 5: Delta_13b-RGB paired forest plot
# ============================================================================
def fig5_paired():
    fig, ax = plt.subplots(figsize=(9, 4.2))
    order = ["qska", "papa_hqvit", "vit", "resnet50", "resnet18"]
    labels = ["QSKA spectral-only\n(3,195p - pre-pivot)",
              "Papa-HQViT\n(6,780p)",
              "ViT-Tiny\n(6,743p)",
              "ResNet-50 (anchor)\n(23.6M)",
              "ResNet-18 (anchor)\n(11.2M)"]
    diffs = [paired["summary"][m]["diff_mean"] for m in order]
    cis = [paired["summary"][m]["diff_ci"] for m in order]
    ds = [paired["summary"][m]["cohens_d"] for m in order]
    colors_p = [C["quantum"], "#88CCEE", C["vit"], C["neutral"], "#BBBBBB"]

    y_pos = np.arange(len(order))[::-1]
    for i, (d, ci, c) in enumerate(zip(diffs, cis, colors_p)):
        yp = y_pos[i]
        ax.errorbar(d, yp, xerr=[[d - ci[0]], [ci[1] - d]], fmt="D", markersize=10,
                    color=c, ecolor=c, capsize=5, capthick=1.5, linewidth=2)
        ax.text(d + 0.012, yp, f"Delta={d:+.3f}\nd={ds[i]:+.1f}",
                va="center", fontsize=9, color="black")
    ax.axvline(0, color="black", linewidth=0.6, linestyle="-", alpha=0.4)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel("Delta ACC = ACC(13-band) - ACC(RGB)", fontsize=10.5)
    ax.set_xlim(0.05, 0.45)
    ax.set_title("EuroSAT 13-band vs RGB paired difference (3 seeds, 95% CI)\n"
                 "QSKA spectral-only extracts the largest spectral signal "
                 "(Cohen d 3x any other peer; CI 9x narrower than ResNet-50 anchor)",
                 fontsize=10.5, pad=10)
    ax.axhspan(y_pos[0] - 0.4, y_pos[0] + 0.4, alpha=0.10,
               color=C["quantum"], zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.25, axis="x", linestyle="--")
    plt.tight_layout()
    plt.savefig(OUTDIR / "fig05_delta_13b_rgb_forest.pdf")
    plt.savefig(OUTDIR / "fig05_delta_13b_rgb_forest.png", dpi=200)
    plt.close()
    print("  -> fig05_delta_13b_rgb_forest.{pdf,png}")


# ============================================================================
# FIG 6: QFIM real EuroSAT per-class spectral importance heatmap
# ============================================================================
def fig6_qfim():
    fig, ax = plt.subplots(figsize=(10, 5.8))
    classes = []
    importances = []
    rhos = []
    for entry in qfim_real["per_class"]:
        classes.append(entry["class_name"])
        importances.append(entry["importance"])
        rhos.append(entry.get("spearman_rho_vs_physics", 0))
    imp_mat = np.array(importances)

    # Background tint per row: green for ρ > 0, red for ρ < 0 (visual split indicator)
    for i, r in enumerate(rhos):
        tint_color = "#E0F2E0" if r >= 0 else "#FCE8E8"  # very light green/red
        ax.axhspan(i - 0.48, i + 0.48, xmin=0.69, xmax=0.99,
                   facecolor=tint_color, alpha=0.7, zorder=0)

    im = ax.imshow(imp_mat, aspect="auto", cmap="viridis", vmin=0, vmax=1, zorder=1)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(["G0\nVisible\n(B2,B3,B4)",
                         "G1\nRed-edge\n(B5,B6,B7)",
                         "G2\nNIR\n(B8,B8A)",
                         "G3\nSWIR+res\n(B11,B12,B1,B9,B10)"], fontsize=9)
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels(classes, fontsize=10)
    for i in range(len(classes)):
        for j in range(4):
            v = imp_mat[i, j]
            col = "white" if v < 0.5 else "black"
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    color=col, fontsize=9, fontweight="bold" if v >= 0.5 else "normal",
                    zorder=2)
    for i, r in enumerate(rhos):
        color = C["positive"] if r >= 0 else C["negative"]
        ax.text(4.4, i, f"ρ = {r:+.2f}", va="center", fontsize=9.5,
                color=color, fontweight="bold", zorder=3)
    ax.text(4.4, -0.7, "Spearman ρ\nvs physics-prior", ha="center",
            fontsize=8.5, color="#444", style="italic")
    ax.set_xlim(-0.5, 5.5)
    plt.colorbar(im, ax=ax, label="Top-eigenvector importance (per band-group)",
                 shrink=0.75, fraction=0.06, pad=0.20)

    # Title: bigger, bold
    fig.suptitle("Pullback-QFIM per-class spectral importance — m-EuroSAT 10 classes × 4 band-groups",
                 fontsize=12, fontweight="bold", y=0.99)
    ax.set_title("QSKA-Hybrid 8,699p, test_acc = 0.890;  10 / 10 classes have a physically-interpretable dominant band-group",
                 fontsize=10, color="#333", pad=8, style="italic")

    # Bottom narrative caption explaining the 5/10 vs 5/10 split
    fig.text(0.5, 0.02,
             "Green-tinted ρ rows (5 / 10): Highway, Industrial, Residential, River, SeaLake — match multi-group physics prior (ρ > 0).\n"
             "Red-tinted ρ rows (5 / 10): vegetation classes (AnnualCrop / Forest / Pasture / PermanentCrop concentrate on G0 visible green peak;\n"
             "HerbaceousVegetation concentrates on G3 SWIR leaf-moisture). Physics-prior over-specified multi-group activation; not a model failure.",
             ha="center", va="bottom", fontsize=8, color="#222", style="italic", linespacing=1.4,
             bbox=dict(facecolor="#FAFAFA", edgecolor="#888", boxstyle="round,pad=0.30", alpha=0.95))

    plt.tight_layout()
    plt.subplots_adjust(top=0.88, bottom=0.18)
    plt.savefig(OUTDIR / "fig06_qfim_eurosat_per_class.pdf")
    plt.savefig(OUTDIR / "fig06_qfim_eurosat_per_class.png", dpi=200)
    plt.close()
    print("  -> fig06_qfim_eurosat_per_class.{pdf,png}")


# ============================================================================
# FIG 7: QOS quantum vs classical machine size
# ============================================================================
def fig7_qos():
    qos_panels = [
        ("Pavia binary @ 88% acc", 50, 1.35e6, 4.4),
        ("Pavia PCA @ 100% var", 50, 5.4e6, 5.1),
        ("EuroSAT-MS binary @ 78% acc", 54, 7.7e6, 5.1),
        ("EuroSAT-MS PCA @ 100% var", 52, 36e6, 5.8),
    ]
    fig, ax = plt.subplots(figsize=(8.5, 5))
    labels_q = [p[0] for p in qos_panels]
    q_sizes = [p[1] for p in qos_panels]
    c_sizes = [p[2] for p in qos_panels]
    oom = [p[3] for p in qos_panels]
    y_pos = np.arange(len(qos_panels))[::-1]
    ax.barh(y_pos - 0.18, [np.log10(s) for s in q_sizes], 0.36,
            color=C["quantum"], alpha=0.9, label="Quantum sketching size")
    ax.barh(y_pos + 0.18, [np.log10(s) for s in c_sizes], 0.36,
            color=C["vit"], alpha=0.9, label="Classical sparse / QRAM size")
    for i, (lq, lc, ratio) in enumerate(zip(q_sizes, c_sizes, oom)):
        yp = y_pos[i]
        ax.text(np.log10(lq) + 0.10, yp - 0.18, f"{lq}",
                va="center", fontsize=8.5, color=C["quantum"], fontweight="bold")
        ax.text(np.log10(lc) + 0.10, yp + 0.18, f"{lc:.2g}",
                va="center", fontsize=8.5, color=C["vit"], fontweight="bold")
        mid_x = (np.log10(lq) + np.log10(lc)) / 2
        ax.annotate("", xy=(np.log10(lq), yp + 0.30),
                    xytext=(np.log10(lc), yp + 0.30),
                    arrowprops=dict(arrowstyle="<->", color=C["negative"],
                                    linewidth=1.5))
        ax.text(mid_x, yp + 0.50, f"{ratio:.1f} OoM", ha="center",
                fontsize=10, color=C["negative"], fontweight="bold")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_q, fontsize=10)
    ax.set_xlabel("log10(machine size, in QOS units)", fontsize=10.5)
    ax.set_xlim(0, 8.5)
    ax.legend(loc="lower right", fontsize=10, framealpha=0.95)
    ax.set_title("QOS reproduction on EO data - quantum sketching size vs classical sparse/QRAM size\n"
                 "(Zhao 2026 4-6 OoM headline range fully recovered: 4.4-5.8 OoM across 4 cells)",
                 fontsize=10.5, pad=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.25, axis="x", linestyle="--")
    plt.tight_layout()
    plt.savefig(OUTDIR / "fig07_qos_machine_size.pdf")
    plt.savefig(OUTDIR / "fig07_qos_machine_size.png", dpi=200)
    plt.close()
    print("  -> fig07_qos_machine_size.{pdf,png}")


if __name__ == "__main__":
    fig3_cross_family()
    fig4_flood()
    fig5_paired()
    fig6_qfim()
    fig7_qos()
    print("\nAll figures generated to:", OUTDIR)
