"""Figure: where the delivered cross-barcode length comes from."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
FIG = HERE.parents[1] / 'figures' / 'chain.png'

rows = list(csv.DictReader((HERE / 'decompose.csv').open()))
for r in rows:
    for k in ('enc', 'quant', 'rx', 'chan', 'oracle'):
        r[k] = float(r[k])
sel = [r for r in rows if r['ch'] == 'awgn' and r['db'] == '10']
arms = [('ae', 'AE'), ('topoae', 'TopoAE'), ('rtdae', 'RTD-AE')]

plt.rcParams.update({'font.family': 'serif', 'font.size': 7,
                     'axes.linewidth': .6, 'xtick.major.width': .6,
                     'ytick.major.width': .6, 'xtick.major.size': 2.5,
                     'ytick.major.size': 2.5, 'legend.fontsize': 6.2})
fig, ax = plt.subplots(figsize=(3.4, 2.05))
x = np.arange(len(arms))
width = .26
cols = ['#bdbdbd', '#8aa8c8', '#2f4f6f']
for i, (key, label) in enumerate(zip(('enc', 'quant', 'rx'),
                                     ('encoder', 'alphabet', 'delivered'))):
    vals = [np.mean([r[key] for r in sel if r['arm'] == a]) for a, _ in arms]
    ax.bar(x + (i - 1) * width, vals, width, label=label, color=cols[i],
           edgecolor='#222222', linewidth=.35, zorder=3)
floor = np.mean([r['oracle'] for r in sel if r['arm'] == 'rtdae'])
ax.axhline(floor, color='#a03030', linewidth=.8, linestyle=(0, (3, 2)), zorder=2)
ax.set_xticks(x)
ax.set_xticklabels([n for _, n in arms])
ax.set_ylabel(r'cross-barcode length $T_1$')
ax.set_ylim(0, 1.02)
ax.set_yticks([0, .2, .4, .6])
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
handles = [Line2D([], [], color=cols[i], lw=4, label=l)
           for i, l in enumerate(('encoder', 'alphabet', 'delivered'))]
handles.append(Line2D([], [], color='#a03030', lw=.8, ls=(0, (3, 2)),
                      label='oracle, same alphabet'))
ax.legend(handles=handles, frameon=False, ncol=2, loc='upper center',
          bbox_to_anchor=(.5, 1.03), columnspacing=.9, handletextpad=.5,
          handlelength=1.1)
fig.tight_layout(pad=.15)
fig.savefig(FIG, dpi=600)
print('wrote', FIG)
