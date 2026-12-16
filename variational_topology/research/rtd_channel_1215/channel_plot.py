"""Figure: the channel term against the two other terms of the chain."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
FIG = HERE.parents[1] / 'figures' / 'channel.png'

rows = list(csv.DictReader((HERE / 'decompose.csv').open()))
for r in rows:
    for k in ('enc', 'quant', 'rx', 'chan'):
        r[k] = float(r[k])
arm = [r for r in rows if r['arm'] == 'rtdae']

plt.rcParams.update({'font.family': 'serif', 'font.size': 7,
                     'axes.linewidth': .6, 'xtick.major.width': .6,
                     'ytick.major.width': .6, 'xtick.major.size': 2.5,
                     'ytick.major.size': 2.5, 'legend.fontsize': 6.2})
fig, ax = plt.subplots(figsize=(3.4, 1.65))
db = [0, 5, 10, 15]
for ch, style, mark in (('awgn', '-', 'o'), ('rayleigh', '--', 's')):
    y = [np.mean([r['chan'] for r in arm if r['ch'] == ch and r['db'] == str(d)])
         for d in db]
    ax.plot(db, y, style, marker=mark, markersize=2.6, linewidth=.9,
            color='#2f4f6f' if ch == 'awgn' else '#a06a2f',
            label='AWGN' if ch == 'awgn' else 'Rayleigh')
alpha = np.mean([r['quant'] for r in arm if r['ch'] == 'clean'])
enc = np.mean([r['enc'] for r in arm if r['ch'] == 'clean'])
ax.axhline(alpha, color='#7f9cc0', linewidth=.7, linestyle=(0, (1, 1.5)))
ax.axhline(enc, color='#8c8c8c', linewidth=.7, linestyle=(0, (1, 1.5)))
ax.text(9.6, alpha + .04, 'alphabet', color='#54749b', fontsize=6, ha='right')
ax.text(9.6, enc + .05, 'encoder', color='#6f6f6f', fontsize=6, ha='right')
ax.set_xlabel('SNR (dB)')
ax.set_ylabel(r'channel term of $T_1$')
ax.set_xticks(db)
ax.set_xlim(-.6, 15.6)
ax.set_ylim(-.05, 1.95)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.legend(frameon=False, loc='upper right', handlelength=1.6,
          bbox_to_anchor=(1.0, 1.0))
fig.tight_layout(pad=.15)
fig.savefig(FIG, dpi=600)
print('wrote', FIG)
