"""
Generator Grafik Vektor PDF untuk Paper RELAY (HANDOFF.md Stage F):
  - Vector PDF only (savefig('*.pdf'))
  - Okabe-Ito colorblind-safe palette
  - No title inside figure (caption handles it in IEEEtran main.tex)
  - Grayscale-readable hatching & markers

Menghasilkan:
  - testing/figures/fig1_overview.pdf : Diagram arsitektur sistem sesuai kode final (model.py)
  - testing/figures/fig2_results.pdf  : Perbandingan lintas domain (Cross-Room, Cross-Loc, Cross-Orient)
                                        + Disentanglement diagnostics (C1)
"""

import argparse
import json
import os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

OKABE = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "vermilion": "#D55E00",
    "sky": "#56B4E9",
    "purple": "#CC79A7",
    "grey": "#6E6E6E",
    "dark": "#222222",
}


def draw_fig1_overview(out_pdf):
    """Diagram arsitektur RELAY vektor PDF yang 100% cocok dengan implementasi aktual di src/model.py."""
    fig, ax = plt.subplots(figsize=(8.8, 3.5))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 4.7)
    ax.axis("off")

    def box(x, y, w, h, text, fc, ec="#222222", lw=1.1, fs=7.4, bold=False):
        p = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.08,rounding_size=0.12",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
        )
        ax.add_patch(p)
        ax.text(
            x + w / 2,
            y + h / 2,
            text,
            ha="center",
            va="center",
            fontsize=fs,
            fontweight="bold" if bold else "normal",
            color="#111111",
            linespacing=1.28,
        )

    def arrow(x1, y1, x2, y2, ls="-", color="#222222", lw=1.2, rad=0.0):
        arr = FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=11,
            linestyle=ls,
            color=color,
            linewidth=lw,
            connectionstyle=f"arc3,rad={rad}",
        )
        ax.add_patch(arr)

    # 1. Input CSI
    box(0.18, 1.75, 1.65, 1.25, "CSI Window\n$x \\in \\mathbb{R}^{3\\times 30\\times 256}$\n(Raw Amplitude)", "#F2F4F8")

    # 2. Dual-branch Encoder E_theta
    box(
        2.35,
        2.95,
        2.90,
        1.40,
        "Content Branch $E_\\theta^c$\nDC-Removed + Low-Pass\n4-Layer Conv2d + 4-Seg Pyramid\n$\\rightarrow \\mathbf{z}^c \\in \\mathbb{R}^{64}$",
        "#DCEEFF",
        ec=OKABE["blue"],
        lw=1.3,
    )
    box(
        2.35,
        0.58,
        2.90,
        1.45,
        "Domain Branch $E_\\theta^d$\nStatic Spatial Profile $\\phi_{\\mathrm{geom}}(x)$\nMLP + Info. Bottleneck\n$\\rightarrow \\mathbf{z}^d \\in \\mathbb{R}^{8}$ (+ GRL / HSIC)",
        "#FFF1D6",
        ec=OKABE["orange"],
        lw=1.3,
    )

    # 3. Spatial Memory M (bottom-center) & OOM Branch (middle-center, cleanly below z^c arrow)
    box(
        5.85,
        0.58,
        3.15,
        1.45,
        "Spatial Retrieval Memory $\\mathcal{M}$\nEntries: $(\\rho_m, e_m = \\mathbf{z}^d(x_{\\mathrm{ref}}^{(m)}))$\nTop-$K$ Cosine Sim. ($\\tau=0.02$)\nConformal OOM Check: $\\max s < \\delta$",
        "#E2F5EE",
        ec=OKABE["green"],
        lw=1.3,
    )
    box(
        6.18,
        2.38,
        2.50,
        0.72,
        "Flag OUT-OF-MEMORY\n(Optional label-free insert)",
        "#FCE8E6",
        ec=OKABE["vermilion"],
        lw=1.1,
        fs=7.0,
    )

    # 4. Conditioned Classifier Head (right)
    box(
        9.55,
        1.75,
        2.45,
        1.55,
        "Conditioned Head $g_\\phi$\nFiLM($e_{\\mathrm{ctx}} = \\sum w_m e_m$)\non $\\mathbf{z}^c$ (Frozen Weights)\n$\\rightarrow \\hat{y} \\in \\{1,\\dots,C\\}$",
        "#EFE4F7",
        ec=OKABE["purple"],
        lw=1.3,
        bold=True,
    )

    # Clean non-overlapping arrows
    arrow(1.91, 2.65, 2.27, 3.50)
    arrow(1.91, 2.10, 2.27, 1.30)

    # Content code z^c routed cleanly ABOVE OOM box
    arrow(5.33, 3.65, 9.47, 2.95, color=OKABE["blue"], lw=1.4, rad=-0.08)
    ax.text(7.45, 3.62, "Content code $\\mathbf{z}^c$", fontsize=7.6, color=OKABE["blue"], ha="center", fontweight="bold")

    # Domain branch -> Spatial Memory -> OOM & Classifier
    arrow(5.33, 1.30, 5.77, 1.30, color=OKABE["orange"], lw=1.4)
    arrow(7.43, 2.11, 7.43, 2.30, ls="--", color=OKABE["vermilion"], lw=1.2)
    arrow(9.08, 1.35, 9.47, 2.10, color=OKABE["green"], lw=1.4)
    ax.text(9.38, 1.45, "$e_{\\mathrm{ctx}}$", fontsize=8.0, color=OKABE["green"], ha="left", fontweight="bold")

    # Bottom caption strip
    ax.text(
        6.10,
        0.08,
        "Stage 1 (Source only): $\\mathcal{L} = \\mathcal{L}_{\\mathrm{rec}} + \\lambda_1 \\mathcal{L}_{\\mathrm{cls}} + \\lambda_2 \\mathcal{L}_{\\mathrm{ind}} + \\mathcal{L}_{\\mathrm{adv}} + \\lambda_3 \\mathcal{L}_{\\mathrm{con}}$  |  Stage 2 (Deployment): Frozen $E_\\theta, g_\\phi$; adaptation = label-free insertion into $\\mathcal{M}$.",
        ha="center",
        va="bottom",
        fontsize=6.8,
        color="#444444",
    )

    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
    plt.tight_layout(pad=0.2)
    plt.savefig(out_pdf, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[Figure] Generated {out_pdf}")


def draw_fig2_results(summary_json, out_pdf):
    """Multi-panel Figure 2: (a) Cross-Domain Comparison across 3 protocols, (b) C1 Disentanglement Probes."""
    with open(summary_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    plt.rcParams.update({"font.size": 8.2, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.3), gridspec_kw={"width_ratios": [1.38, 1.0]})

    # Panel (a): Cross-Domain Accuracy across Cross-Room, Cross-Location, Cross-Orientation
    protos = [("room_id", "Cross-Room"), ("loc_id", "Cross-Loc"), ("orient_id", "Cross-Orient")]
    plot_methods = [
        ("naive_cnn", "Naive CNN", OKABE["grey"], "//"),
        ("fewshot_1shot_proto", "1-Shot Proto", OKABE["sky"], ".."),
        ("fewshot_5shot_proto", "5-Shot Proto", OKABE["orange"], "\\\\"),
        ("joint_ae", "Joint AE", OKABE["purple"], ""),
        ("dann_inv", "DANN-R", OKABE["vermilion"], "xx"),
        ("relay_free", "RELAY (No Mem)", "#88C9B5", ""),
        ("relay_mem", "RELAY (Full)", OKABE["green"], ""),
    ]

    x = np.arange(len(protos))
    n_m = len(plot_methods)
    width = 0.80 / n_m

    for i, (mkey, mlabel, col, hatch) in enumerate(plot_methods):
        means, stds = [], []
        for pkey, _ in protos:
            minfo = data["protocols"].get(pkey, {}).get("methods", {}).get(mkey, {})
            means.append(minfo.get("acc_mean") or 0.0)
            stds.append(minfo.get("acc_std") or 0.0)
        offset = (i - (n_m - 1) / 2.0) * width
        yerr = stds if any(s > 0 for s in stds) else None
        ax1.bar(
            x + offset,
            means,
            width=width * 0.92,
            yerr=yerr,
            capsize=2,
            label=mlabel,
            color=col,
            edgecolor="#222222",
            linewidth=0.5,
            hatch=hatch,
        )

    ax1.axhline(100.0 / 6.0, color="#444444", linestyle=":", linewidth=1.0, label="Chance (16.7%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([p[1] for p in protos])
    ax1.set_ylabel("Activity Accuracy (%)")
    ax1.set_ylim(0, 118)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.grid(axis="y", linestyle="--", alpha=0.3)
    ax1.legend(loc="upper center", fontsize=6.4, ncol=4, frameon=False, columnspacing=0.8, handletextpad=0.4)
    ax1.text(-0.13, 1.02, "(a)", transform=ax1.transAxes, fontweight="bold", fontsize=9.5)

    # Panel (b): C1 Disentanglement Linear Probes on Held-out Domains
    probe_keys = [
        ("zc_to_y", "$\\mathbf{z}^c \\to y$\n(High)", OKABE["blue"]),
        ("zd_to_y", "$\\mathbf{z}^d \\to y$\n(Low)", OKABE["vermilion"]),
        ("zd_to_d", "$\\mathbf{z}^d \\to d$\n(High)", OKABE["green"]),
        ("zc_to_d", "$\\mathbf{z}^c \\to d$\n(Low)", OKABE["orange"]),
    ]
    xp = np.arange(len(probe_keys))
    p_styles = [
        ("room_id", "Cross-Room", ""),
        ("loc_id", "Cross-Loc", "//"),
        ("orient_id", "Cross-Orient", ".."),
    ]
    w2 = 0.25
    for j, (pkey, plabel, hatch) in enumerate(p_styles):
        c1 = data["protocols"].get(pkey, {}).get("c1", {})
        vals = [(c1.get(pk, {}).get("mean") or 0.0) for pk, _, _ in probe_keys]
        errs = [(c1.get(pk, {}).get("std") or 0.0) for pk, _, _ in probe_keys]
        yerr = errs if any(e > 0 for e in errs) else None
        cols = [col for _, _, col in probe_keys]
        ax2.bar(
            xp + (j - 1) * w2,
            vals,
            width=w2 * 0.90,
            yerr=yerr,
            capsize=2,
            color=cols,
            alpha=0.95 - 0.16 * j,
            edgecolor="#222222",
            linewidth=0.5,
            hatch=hatch,
            label=plabel,
        )

    ax2.axhline(100.0 / 6.0, color="#444444", linestyle=":", linewidth=1.0)
    ax2.set_xticks(xp)
    ax2.set_xticklabels([pk[1] for pk in probe_keys], fontsize=7.4)
    ax2.set_ylabel("Linear Probe Accuracy (%)")
    ax2.set_ylim(0, 118)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.grid(axis="y", linestyle="--", alpha=0.3)
    leg = ax2.legend(loc="upper center", fontsize=6.4, ncol=3, frameon=False, columnspacing=0.7, handletextpad=0.4)
    for lh in leg.legend_handles:
        lh.set_facecolor("#D0D0D0")
    ax2.text(-0.16, 1.02, "(b)", transform=ax2.transAxes, fontweight="bold", fontsize=9.5)

    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
    plt.tight_layout(pad=0.5)
    plt.savefig(out_pdf, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[Figure] Generated {out_pdf}")


def main():
    parser = argparse.ArgumentParser(description="Generate Vector PDF Figures for RELAY Paper")
    parser.add_argument(
        "--summary_json",
        type=str,
        default=os.path.join(PROJECT_ROOT, "analysis", "full_benchmark_summary.json"),
    )
    parser.add_argument("--fig_dir", type=str, default=os.path.join(PROJECT_ROOT, "figures"))
    args = parser.parse_args()

    draw_fig1_overview(os.path.join(args.fig_dir, "fig1_overview.pdf"))
    if os.path.exists(args.summary_json):
        draw_fig2_results(args.summary_json, os.path.join(args.fig_dir, "fig2_results.pdf"))
    else:
        print(f"[Info] {args.summary_json} belum ada; jalankan run_full_benchmark.py --aggregate_only dulu.")


if __name__ == "__main__":
    main()
