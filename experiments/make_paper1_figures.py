"""Generate publication-grade IEEE vector figures (Figs. 2, 3, 4) for Paper 1 (manifold_rd)."""
import csv
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "manifold_rd/figures"
RES_DIR = ROOT / "experiments/results/2026-12-19"
FW_JSON = ROOT / "manifold_rd/research/results/framework_checks.json"
sys.path.insert(0, str(ROOT / "manifold_rd/research"))

# IEEE serif typography
font = next(
    (f for f in ["Times New Roman", "Liberation Serif", "STIXGeneral"]
     if any(x.name == f for x in font_manager.fontManager.ttflist)),
    "DejaVu Serif",
)
plt.rcParams.update({
    "font.family": font,
    "mathtext.fontset": "stix",
    "font.size": 8.0,
    "axes.labelsize": 8.2,
    "axes.titlesize": 8.5,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "legend.fontsize": 6.8,
    "axes.linewidth": 0.72,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

LN2 = np.log(2.0)


def make_fig2_synthetic():
    """Fig. 2: 2x2 synthetic verification (Geometry, Curvature, Task Sandwich, Joint Sign Flip)."""
    from framework_checks import homogeneous, fisher_speed_and_curvature

    data = json.loads(FW_JSON.read_text())
    _, hom_curves = homogeneous()
    task_summary = data["task_summary"]
    task_curves = data["task_curves"]
    kt_rows = data["knowledge_task"]

    fig, axes = plt.subplots(2, 2, figsize=(7.15, 4.15), layout="constrained")
    ax, bx, cx, dx = axes.flat

    colors = {"S1": "#2e7d32", "S2": "#124971", "S3": "#b71c1c", "T2": "#d97706"}
    labels = {"S1": r"$S^1$ ($m=1$)", "S2": r"$S^2$ ($m=2$)", "S3": r"$S^3$ ($m=3$)", "T2": r"$T^2$ ($m=2$)"}
    for name, curve in hom_curves.items():
        c = np.array(curve)
        ax.semilogx(c[:, 0], c[:, 1], color=colors[name], label=labels[name], lw=1.3)
        bx.semilogx(c[:, 0], c[:, 2], color=colors[name], label=labels[name], lw=1.3)

    ax.set(xlabel="Distortion $D$ (squared distance)", ylabel="Rate (bits)", xlim=(1e-3, 1.0), ylim=(0, 16.5),
           title="(a) Intrinsic dimension sets the slope")
    ax.legend(frameon=False, loc="upper right", handlelength=1.6)

    bx.axhline(1.0 / 6.0, color="#124971", ls=":", lw=0.9, alpha=0.8)
    bx.axhline(1.0 / 3.0, color="#b71c1c", ls=":", lw=0.9, alpha=0.8)
    bx.text(1.3e-3, 1.0 / 6.0 + 0.015, r"$1/6$", fontsize=7, color="#124971")
    bx.text(1.3e-3, 1.0 / 3.0 + 0.015, r"$1/3$", fontsize=7, color="#b71c1c")
    bx.set(xlabel="Distortion $D$ (squared distance)", ylabel=r"$(R - R_{\mathrm{lead}})/D$ (nats)",
           xlim=(1e-3, 1.0), ylim=(-0.04, 0.42), title=r"(b) Curvature correction $\overline{\mathrm{Scal}}/(6m)$")

    # (c) Torus task vs joint vs generalized
    t = np.array(task_curves["task"])
    j = np.array(task_curves["joint"])
    g0 = np.array(task_curves["generalized"])
    d_grid = np.geomspace(2e-4, 0.3, 120)
    cx.semilogx(g0[:, 0], g0[:, 1], color="#d97706", lw=1.3, label="Generalized (calibrated)")
    cx.semilogx(j[:, 0], j[:, 1], color="#124971", lw=1.3, label=r"Joint ($\eta=0.01$)")
    cx.semilogx(t[:, 0], t[:, 1], color="#b71c1c", lw=1.3, label="Task ($r=1$)")
    cx.semilogx(d_grid, (task_summary["h_fisher_nat"] - 0.5 * np.log(4 * np.pi * np.e * d_grid)) / LN2,
                ":", color="#b71c1c", lw=0.95)
    cx.semilogx(d_grid, (task_summary["h_joint_nat"] - np.log(np.pi * np.e * d_grid)) / LN2,
                ":", color="#124971", lw=0.95)
    cx.set(xlabel="Distortion $D$ (nats)", ylabel="Rate (bits)", xlim=(2e-4, 0.3), ylim=(0, 12.2),
           title="(c) Task reduces slope from $m/2$ to $r/2$")
    cx.legend(frameon=False, loc="upper right", handlelength=1.6)

    # (d) Joint knowledge-task gain sign flip vs eta (Corollary 2)
    theta = 2 * np.pi * np.arange(720) / 720
    g_fish, _ = fisher_speed_and_curvature(theta, 0.2)
    tilted = (1.0 + 0.8 * np.cos(theta)) / 720.0
    mutual = float(np.log2(720.0) + np.sum(tilted * np.log2(tilted)))
    w = 1.25 * (1.0 + 0.5 * np.cos(theta))
    eta_dense = np.geomspace(1e-3, 10.0, 200)
    pred_dense = [
        mutual - 0.5 * float(np.sum(tilted * np.log2((0.5 * g_fish + e * w ** 2) / (0.5 * g_fish + e))))
        for e in eta_dense
    ]
    meas_eta = [row["eta"] for row in kt_rows]
    meas_val = [row["gain_at_0.0003"] for row in kt_rows]

    dx.axhspan(0, 0.36, color="#e8f5e9", alpha=0.55, zorder=0)
    dx.axhspan(-0.36, 0, color="#ffebee", alpha=0.55, zorder=0)
    dx.axhline(0.0, color="black", ls="--", lw=0.8, zorder=1)
    dx.axhline(mutual, color="#2e7d32", ls=":", lw=0.85, label=r"Task limit $I(U;K)=+0.255$")
    dx.axhline(-0.27600, color="#b71c1c", ls=":", lw=0.85, label=r"Geom. limit $-0.276$")
    dx.semilogx(eta_dense, pred_dense, color="#124971", lw=1.35, label="Corollary 2 prediction", zorder=3)
    dx.scatter(meas_eta, meas_val, color="#b71c1c", edgecolor="black", linewidth=0.5, s=26,
               zorder=4, label=r"BA ($D=3\times 10^{-4}$)")
    dx.text(1.3e-3, 0.14, "Rate saving", fontsize=6.8, color="#1b5e20")
    dx.text(0.28, -0.09, "Rate penalty", fontsize=6.8, color="#8e0000")
    dx.set(xlabel=r"Geometric fidelity weight $\eta$", ylabel=r"Knowledge gain $\Gamma_{K,\eta}$ (bits)",
           xlim=(1e-3, 10.0), ylim=(-0.38, 0.34), title="(d) Joint knowledge\u2013task sign flip")
    dx.legend(frameon=True, facecolor="white", framealpha=0.85, edgecolor="none",
              loc="lower left", handlelength=1.4, fontsize=6.2, borderpad=0.25)

    for a in (ax, bx, cx, dx):
        a.grid(alpha=0.22, which="both", lw=0.5)
        a.tick_params(top=True, right=True)

    out = OUT_DIR / "framework_4panel.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Wrote {out}")


def make_fig3_real_geometry_rank():
    """Fig. 3: (a) 3-tier dimensionality hierarchy r << m << d; (b) Task rank slopes vs r/2."""
    with (RES_DIR / "intrinsic_dim.csv").open() as f:
        id_rows = list(csv.DictReader(f))

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.15, 2.55), layout="constrained")

    # (a) Grouped bar chart on log scale
    short_names = ["C100\nResNet", "C100\nMobileNet", "IN-1K\nResNet", "IN-1K\nMobileNet"]
    order_keys = [
        ("cifar100", "resnet18.a1_in1k"),
        ("cifar100", "mobilenetv3_small_100.lamb_in1k"),
        ("imagenet-1k", "resnet18.a1_in1k"),
        ("imagenet-1k", "mobilenetv3_small_100.lamb_in1k"),
    ]
    lookup = {(r["dataset"], r["model"]): r for r in id_rows}
    d_amb = [float(lookup[k]["ambient_dim"]) for k in order_keys]
    g_pca = [float(lookup[k]["global_pca_pr"]) for k in order_keys]
    m_twonn = [float(lookup[k]["twonn_reg90"]) for k in order_keys]
    m_lb = [float(lookup[k]["lb_k20_mg"]) for k in order_keys]
    m_lpca = [float(lookup[k]["local_pca_pr"]) for k in order_keys]
    # Task Fisher participation rank for c=4 (r=3) from Table tab:rank midpoints
    r_eff = [1.48, 1.48, 2.13, 2.13]

    x = np.arange(len(short_names))
    w = 0.145
    ax.bar(x - 2 * w, d_amb, w, color="#455a64", edgecolor="black", lw=0.45, label="Ambient $d$")
    ax.bar(x - 1 * w, g_pca, w, color="#90a4ae", edgecolor="black", lw=0.45, label="Global PCA PR")
    ax.bar(x + 0 * w, m_lpca, w, color="#1565c0", edgecolor="black", lw=0.45, label=r"Local PCA PR ($m$)")
    ax.bar(x + 1 * w, m_twonn, w, color="#42a5f5", edgecolor="black", lw=0.45, label=r"TwoNN ($m$)")
    ax.bar(x + 2 * w, r_eff, w, color="#c62828", edgecolor="black", lw=0.45, label=r"Task PR ($r=3$)")
    ax.set_yscale("log")
    ax.set_ylim(1.0, 9500)
    ax.set_xticks(x)
    ax.set_xticklabels(short_names)
    ax.set_ylabel("Effective dimension (log scale)")
    ax.set_title(r"(a) Three-tier hierarchy $r \ll m \ll d$")
    ax.legend(frameon=False, ncol=3, loc="upper center", fontsize=6.0, columnspacing=0.55, handletextpad=0.25)
    ax.grid(axis="y", alpha=0.25, which="both", lw=0.5)
    ax.tick_params(top=True, right=True)

    # (b) Measured task-rank slopes vs r/2 and half participation rank (from tab:rank)
    rs = np.array([1, 2, 3, 5, 7])
    in_lo = np.array([0.500, 0.992, 1.444, 2.166, 2.669])
    in_hi = np.array([0.502, 0.999, 1.468, 2.320, 2.840])
    in_pr_mid = np.array([1.00, 1.66, 2.125, 2.82, 3.025]) / 2.0

    c_lo = np.array([0.499, 0.869, 1.074, 1.356, 1.404])
    c_hi = np.array([0.502, 0.910, 1.089, 1.406, 1.444])
    c_pr_mid = np.array([1.00, 1.405, 1.48, 1.86, 1.895]) / 2.0

    bx.plot(rs, rs / 2.0, "k:", lw=1.0, label=r"Limit law $r/2$ (Thm. 3)")
    bx.fill_between(rs, in_lo, in_hi, color="#124971", alpha=0.18)
    bx.plot(rs, 0.5 * (in_lo + in_hi), "o-", color="#124971", ms=4.2, lw=1.3, mec="black", mew=0.45,
            label="ImageNet-1K slope")
    bx.plot(rs, in_pr_mid, "o--", color="#124971", ms=3.2, lw=0.9, alpha=0.75, label=r"ImageNet-1K $\mathrm{PR}/2$")

    bx.fill_between(rs, c_lo, c_hi, color="#b71c1c", alpha=0.18)
    bx.plot(rs, 0.5 * (c_lo + c_hi), "s-", color="#b71c1c", ms=4.0, lw=1.3, mec="black", mew=0.45,
            label="CIFAR-100 slope")
    bx.plot(rs, c_pr_mid, "s--", color="#b71c1c", ms=3.0, lw=0.9, alpha=0.75, label=r"CIFAR-100 $\mathrm{PR}/2$")

    bx.set(xlabel="Task rank $r = c - 1$", ylabel="Slope (bits / halving of KL)",
           xticks=rs, ylim=(0.3, 3.7), title="(b) Certified task-rank slopes on real clouds")
    bx.legend(frameon=False, loc="upper left", fontsize=6.2, handlelength=1.6)
    bx.grid(alpha=0.25, lw=0.5)
    bx.tick_params(top=True, right=True)

    out = OUT_DIR / "real_geometry_rank.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Wrote {out}")


def make_fig4_real_knowledge():
    """Fig. 4: (a) Real r=1 metric regimes vs Thm 2(ii); (b) Real 2-D eta sweep; (c) Context mismatch."""
    with (RES_DIR / "knowledge_metric_part_a.csv").open() as f:
        rows_a = list(csv.DictReader(f))
    with (RES_DIR / "knowledge_metric_part_b.csv").open() as f:
        rows_b = list(csv.DictReader(f))

    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(7.15, 2.45), layout="constrained")

    # (a) Part A r=1: 4 regimes across 4 combos
    reg_order = ["law_only", "coarser", "bayes_update", "finer"]
    reg_labels = ["Law\nonly", "Coarser\nmetric", "Bayes\nupdate", "Finer\nmetric"]
    combos = [
        ("cifar100", "resnet18.a1_in1k", "C100/R", "#124971", "o"),
        ("cifar100", "mobilenetv3_small_100.lamb_in1k", "C100/M", "#42a5f5", "s"),
        ("imagenet-1k", "resnet18.a1_in1k", "IN/R", "#b71c1c", "^"),
        ("imagenet-1k", "mobilenetv3_small_100.lamb_in1k", "IN/M", "#ef6c00", "D"),
    ]
    lu_a = {(r["dataset"], r["model"], int(r["rank"]), r["regime"]): r for r in rows_a}
    x = np.arange(len(reg_order))
    w = 0.18
    ax.axhline(0.0, color="black", ls="--", lw=0.75)
    for idx, (ds, mod, lbl, col, mk) in enumerate(combos):
        offs = (idx - 1.5) * w
        vals = [float(lu_a[(ds, mod, 1, rg)]["gain_mid"]) for rg in reg_order]
        preds = [float(lu_a[(ds, mod, 1, rg)]["pred_from_law"]) for rg in reg_order]
        ax.bar(x + offs, vals, w * 0.92, color=col, alpha=0.82, edgecolor="black", lw=0.4, label=lbl)
        ax.scatter(x + offs, preds, marker="x", color="black", s=16, lw=0.85, zorder=5,
                   label="Thm. 2(ii)" if idx == 0 else None)
    ax.set_xticks(x)
    ax.set_xticklabels(reg_labels, fontsize=6.8)
    ax.set_ylabel("Knowledge gain (bits)")
    ax.set_ylim(-0.98, 0.95)
    ax.set_title("(a) Metric reshaping ($r=1$)")
    ax.legend(frameon=False, loc="lower left", ncol=2, fontsize=5.8, columnspacing=0.4, handletextpad=0.25)
    ax.grid(axis="y", alpha=0.22, lw=0.5)
    ax.tick_params(top=True, right=True)

    # (b) Part B: Real 2-D joint eta sweep (use x = eta + 0.004 pseudo-log or plot eta >= 0.02 + inset/tick for 0)
    # Better: map eta=0 to 0.005 on log axis with custom tick label "0"!
    bx.axhspan(0, 0.25, color="#e8f5e9", alpha=0.45, zorder=0)
    bx.axhspan(-0.95, 0, color="#ffebee", alpha=0.45, zorder=0)
    bx.axhline(0.0, color="black", ls="--", lw=0.75, zorder=1)
    for ds, mod, lbl, col, mk in combos:
        sub = [r for r in rows_b if r["dataset"] == ds and r["model"] == mod]
        sub.sort(key=lambda r: float(r["eta"]))
        xs = np.array([0.005 if float(r["eta"]) == 0.0 else float(r["eta"]) for r in sub])
        mids = np.array([float(r["gain_mid"]) for r in sub])
        los = np.array([float(r["gain_lo"]) for r in sub])
        his = np.array([float(r["gain_hi"]) for r in sub])
        preds = np.array([float(r["pred_cor2"]) for r in sub])
        bx.errorbar(xs, mids, yerr=[mids - los, his - mids], fmt=mk + "-", color=col,
                    ms=3.4, lw=1.1, elinewidth=0.7, capsize=1.6, mec="black", mew=0.4, label=lbl, zorder=4)
        bx.plot(xs, preds, ls=":", color=col, lw=0.85, alpha=0.8, zorder=3)
    bx.set_xscale("log")
    bx.set_xticks([0.005, 0.02, 0.1, 0.5, 2.0, 10.0])
    bx.set_xticklabels(["0", "0.02", "0.1", "0.5", "2", "10"], fontsize=6.8)
    bx.set_xlim(0.0038, 14.0)
    bx.set_ylim(-0.88, 0.22)
    bx.set_xlabel(r"Geometric weight $\eta$")
    bx.set_ylabel(r"Joint gain $\Gamma_{K,\eta}$ (bits)")
    bx.set_title("(b) Real 2-D sign flip (Cor. 2)")
    bx.legend(frameon=False, loc="lower left", fontsize=6.0, handlelength=1.4)
    bx.grid(alpha=0.22, which="both", lw=0.5)
    bx.tick_params(top=True, right=True)

    # (c) Context mismatch penalty (from tab:mismatch)
    eps = np.array([0.0, 0.10, 0.25, 0.50])
    mismatch_data = [
        ("C100/R (11.8)", "#124971", "o", [0.0, 1.18, 2.95, 5.91]),
        ("C100/M (11.7)", "#42a5f5", "s", [0.0, 1.17, 2.91, 5.83]),
        ("IN/R (9.0)", "#b71c1c", "^", [0.0, 0.92, 2.27, 4.53]),
        ("IN/M (6.2)", "#ef6c00", "D", [0.0, 0.63, 1.56, 3.11]),
    ]
    for lbl, col, mk, vals in mismatch_data:
        cx.plot(eps, vals, mk + "-", color=col, ms=3.8, lw=1.2, mec="black", mew=0.45, label=lbl)
    cx.set(xlabel=r"Context error probability $\varepsilon$", ylabel="Excess task KL (bits)",
           xlim=(-0.02, 0.53), ylim=(-0.2, 6.4), title="(c) Context mismatch cost")
    cx.legend(frameon=False, loc="upper left", fontsize=6.0, handlelength=1.4)
    cx.grid(alpha=0.25, lw=0.5)
    cx.tick_params(top=True, right=True)

    out = OUT_DIR / "real_knowledge_metric.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    make_fig2_synthetic()
    make_fig3_real_geometry_rank()
    make_fig4_real_knowledge()
