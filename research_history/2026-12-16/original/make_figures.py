"""Build the two manuscript figures from existing result files.

Figure 1 (motivation): circle and torus excess rate converging to the defect.
Figure 2 (mechanism): direction vs scale defect of every trained surface, with
the received distortion at AWGN 10 dB annotated.

Run with any Python that has numpy and matplotlib, e.g.
    ../../../manifold_rd/research/.venv/bin/python make_figures.py
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "figures"

ROOT = HERE.parents[2]  # .../语义流形曲面拓扑
DEFECT = ROOT / "MSA与编码曲面" / "三种亏量训练1213"

INK = "#1a1a1a"
GREY = "#8a8a8a"
BLUE = "#2f5d8a"
RED = "#a8342a"
GREEN = "#2f6b4f"


def figure1():
    d = json.loads((HERE / "results" / "surface_functional.json").read_text())
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.5))

    c = d["circle"]["uniform_source"]
    D = np.array(sorted(float(k) for k in c["mismatched_uniform_mass"]))
    u = np.array([c["mismatched_uniform_mass"][str(x) if str(x) in c["mismatched_uniform_mass"] else next(k for k in c["mismatched_uniform_mass"] if float(k) == x)] for x in D])
    v = np.array([c["mismatched_optimized_mass"][next(k for k in c["mismatched_optimized_mass"] if float(k) == x)] for x in D])
    a = ax[0]
    a.semilogx(D, u, "o-", color=BLUE, ms=3.5, lw=1.2, label="uniform mass")
    a.semilogx(D, v, "s--", color=GREEN, ms=3.2, lw=1.2, label="optimized mass")
    a.axhline(c["defect_bits"], color=RED, lw=1.0, ls=":")
    a.annotate(r"$\Lambda=0.211$ bit", (D.max() * 0.55, c["defect_bits"] + 0.006),
               color=RED, fontsize=7.5)
    a.set_xlabel(r"evaluation distortion $D_g$", fontsize=8)
    a.set_ylabel("rate excess (bit)", fontsize=8)
    a.set_title("(a) circle, conformal surface", fontsize=8.5)
    a.set_ylim(0.10, 0.235)
    a.tick_params(labelsize=7)
    a.legend(fontsize=7, loc="lower right", frameon=False)

    t = d["torus"]["surfaces"]
    b = ax[1]
    styles = {"raw": ("o-", BLUE, r"raw, $h=I$"),
              "dimension_only": ("s--", GREEN, "null coordinate rescaled"),
              "matched": ("^-", GREY, r"matched, $h=g_\eta$")}
    for key, (mk, col, lab) in styles.items():
        g = t[key]["gap_bits"]
        xs = np.array(sorted(float(k) for k in g))
        ys = np.array([g[next(k for k in g if float(k) == x)] for x in xs])
        b.semilogx(xs, ys, mk, color=col, ms=3.4, lw=1.2, label=lab)
        b.axhline(t[key]["defect_bits"], color=col, lw=0.8, ls=":")
    b.set_xlabel(r"evaluation distortion $D_g$", fontsize=8)
    b.set_ylabel("rate excess (bit)", fontsize=8)
    b.set_title("(b) torus, task ignores one coordinate", fontsize=8.5)
    b.set_ylim(-0.05, 1.0)
    b.tick_params(labelsize=7)
    b.legend(fontsize=6.6, loc="center right", frameon=False)

    fig.tight_layout(pad=0.4)
    out = FIG / "defect_components.png"
    fig.savefig(out, dpi=320)
    print(out)


def figure2():
    geo = list(csv.DictReader(open(DEFECT / "geometry.csv")))
    rows = list(csv.DictReader(open(DEFECT / "summary.csv")))
    groups = ["cifar100_resnet18", "cifar100_mobilenetv3_small_100",
              "imagenet-1k_resnet18", "imagenet-1k_mobilenetv3_small_100"]
    names = {"cifar100_resnet18": "CIFAR/RN18", "cifar100_mobilenetv3_small_100": "CIFAR/MBV3",
             "imagenet-1k_resnet18": "IN/RN18", "imagenet-1k_mobilenetv3_small_100": "IN/MBV3"}
    label = {"msa": "score", "direction": "direction only", "full": "full defect"}
    mark = {"msa": "o", "direction": "s", "full": "^"}
    col = {"msa": GREY, "direction": GREEN, "full": RED}

    def rx(g, m):
        for r in rows:
            if (r["group"] == g and r["setting"] == "val4" and r["channel"] == "awgn"
                    and r["db"] == "10" and r["method"] == m):
                return float(r["D"])
        raise KeyError((g, m))

    fig, ax = plt.subplots(figsize=(3.45, 2.65))
    for m in ("msa", "direction", "full"):
        xs, ys = [], []
        for g in groups:
            row = [r for r in geo if r["group"] == g and r["method"] == m][0]
            xs.append(float(row["direction"]))
            ys.append(float(row["spatial"]))
        ax.scatter(xs, ys, s=34, marker=mark[m], color=col[m], label=label[m],
                   zorder=3, edgecolors="white", linewidths=0.6)
    for g in groups:
        pts = []
        for m in ("msa", "direction", "full"):
            row = [r for r in geo if r["group"] == g and r["method"] == m][0]
            pts.append((float(row["direction"]), float(row["spatial"])))
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "-", color=INK,
                alpha=0.18, lw=0.9, zorder=1)
    # Name the two ends of each front so the four feature sets are identifiable.
    for g, xy, ha in ((groups[0], (-9, 7), "right"), (groups[1], (-9, 7), "right"),
                      (groups[2], (7, -2), "left"), (groups[3], (-9, 5), "right")):
        row = [r for r in geo if r["group"] == g and r["method"] == "full"][0]
        ax.annotate(names[g], (float(row["direction"]), float(row["spatial"])),
                    fontsize=6.2, color=INK, alpha=0.75, ha=ha,
                    xytext=xy, textcoords="offset points")
    ax.set_xlabel("direction defect (bit)", fontsize=8)
    ax.set_ylabel("spatial-scale defect (bit)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=6.4, frameon=False, loc="upper right")
    ax.set_ylim(0.08, 2.0)
    ax.text(0.03, 0.955,
            "one front per feature set:\nscore \u2192 direction \u2192 full",
            transform=ax.transAxes, fontsize=5.8, color=GREY, va="top")
    fig.tight_layout(pad=0.3)
    out = FIG / "defect_plane.png"
    fig.savefig(out, dpi=320)
    print(out)


if __name__ == "__main__":
    figure1()
    figure2()
