"""Single-column vector plots sized for IEEEtran (unified Paper 1 editorial style)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

font = next(
    (f for f in ['Times New Roman', 'Liberation Serif', 'STIXGeneral']
     if any(x.name == f for x in font_manager.fontManager.ttflist)),
    'DejaVu Serif',
)
plt.rcParams.update({
    'font.family': font,
    'mathtext.fontset': 'stix',
    'font.size': 7.8,
    'axes.labelsize': 8.1,
    'axes.titlesize': 8.3,
    'xtick.labelsize': 7.2,
    'ytick.labelsize': 7.2,
    'axes.linewidth': 0.65,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.major.size': 2.4,
    'ytick.major.size': 2.4,
    'axes.labelpad': 1.6,
    'xtick.major.pad': 2.3,
    'ytick.major.pad': 2.3,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'axes.unicode_minus': False,
    'legend.fontsize': 6.9,
})

# Unified muted IEEE academic palette (matching Paper 1)
# 0: deep navy, 1: forest green, 2: crimson, 3: warm amber/orange, 4: charcoal, 5: steel blue
styles = [
    ('#124971', 'o', '-'),
    ('#2e7d32', 'v', '--'),
    ('#b71c1c', 's', '-'),
    ('#ef6c00', '^', '--'),
    ('#37474f', 'D', ':'),
    ('#42a5f5', 's', '--'),
]


def pair(titles, ylabel, share=True):
    f, ax = plt.subplots(1, 2, figsize=(3.52, 1.88), sharey=share)
    f.subplots_adjust(left=0.128, right=0.985, bottom=0.205, top=0.765, wspace=0.10 if share else 0.34)
    for a, title in zip(ax, titles):
        a.set_title(title, pad=3.2)
        a.tick_params(top=True, right=True)
        a.grid(alpha=0.22, lw=0.45, zorder=0)
    ax[0].set_ylabel(ylabel)
    return f, ax


def line(a, x, y, k, name, band=None, lw=1.15, ms=3.5):
    c, m, ls = styles[k]
    if band is not None:
        a.fill_between(x, band[0], band[1], color=c, alpha=0.14, lw=0, zorder=2)
    a.plot(
        x, y, marker=m, color=c, ls=ls, mec='black', mew=0.42,
        ms=ms, lw=lw, label=name, clip_on=False, zorder=4,
    )


def save(f, a, p, ncol=None):
    h, l = a.get_legend_handles_labels()
    lg = f.legend(
        h, l, loc='upper center', bbox_to_anchor=(0.54, 1.01), ncol=ncol or len(l),
        handletextpad=0.35, columnspacing=0.85, handlelength=1.55, borderpad=0.25,
        frameon=False,
    )
    f.savefig(p, bbox_inches='tight', pad_inches=0.018)
    plt.close(f)
    print(p)
