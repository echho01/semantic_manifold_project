"""Regenerate the VTC figures from hard assignments (Paper 1 editorial style)."""
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'experiments'))
from ieee_plot import pair, line, save, np, plt
from check_delivery import read, sel, mean, RT
FIG = HERE.parent / 'figures'


def alphabet():
    data = sel(read(RT / 'assignment.csv'), n=16, channel='clean')
    f, ax = pair([r'(a) Cross-barcode $T_1$', r'(b) Collision bound $B_\pi$'], 'Mean length', False)
    f.subplots_adjust(top=0.77, wspace=0.34)
    x = np.arange(4)
    for a, key in zip(ax, ['T', 'collision']):
        ys = {}
        for k, m, l in [(0, 'nearest', 'Nearest'), (2, 'cone', 'Cone')]:
            rows = sel(data, method=m)
            ys[m] = [mean(rows, key, M=2 ** (i + 3)) for i in x]
            line(a, x, ys[m], k, l)
        a.fill_between(x, ys['cone'], ys['nearest'], color='#b71c1c', alpha=0.12, lw=0, zorder=1)
        line(a, x, [mean(data, 'floor', M=2 ** (i + 3)) for i in x], 4, r'Size bound $B_M$')
        a.set_xticks(x, [8, 16, 32, 64])
        a.set(xlim=(-0.22, 3.22), xlabel=r'Codebook size $M$')
    ax[0].set(ylim=(-0.08, 1.48), yticks=[0, 0.4, 0.8, 1.2])
    ax[1].set(ylim=(-0.045, 0.82), yticks=[0, 0.2, 0.4, 0.6, 0.8])
    save(f, ax[0], FIG / 'alphabet.pdf')


def blocks():
    data = read(RT / 'transfer.csv')
    f, ax = pair(['(a) 16-point evaluation', '(b) 64-point evaluation'], r'Reduction in $T_1$ (%)', False)
    for a, n in zip(ax, [16, 64]):
        a.axhline(0, color='black', lw=0.68, ls='--')
        base = mean(data, 'T', n=n, method='nearest')
        for k, method, label in [(0, 'stress', 'Stress'), (1, 'merge', 'Tree'), (2, 'cone', 'Cone')]:
            x = np.array([0.0, 2.5, 5.0, 10.0, 20.0])
            v = [base] + [mean(data, 'T', n=n, method=method, cap=c) for c in [1.025, 1.05, 1.1, 1.2]]
            line(a, x, 100 * (1 - np.array(v) / base), k, label)
        a.set(xlim=(-1.0, 21), xticks=[0, 5, 10, 15, 20], xlabel=r'Allowance $\rho$ (%)')
    ax[0].set(ylim=(-2, 34), yticks=[0, 10, 20, 30])
    ax[1].set(ylim=(-1.8, 3.2), yticks=[-1, 0, 1, 2, 3])
    save(f, ax[0], FIG / 'transfer.pdf')


def objectives():
    data = sel(read(RT / 'objectives.csv'), channel='rayleigh10')
    f, ax = pair(['(a) 16-point blocks', '(b) 64-point blocks'], 'Reduction vs. Nearest (%)')
    f.subplots_adjust(bottom=0.145, top=0.78)
    for a, n, last in zip(ax, [16, 64], ['Cone', 'Stress']):
        labels = ['Edge', 'Tree', 'Pair', last]
        rows = [sel(data, n=n, method=m)[0] for m in ['edge', 'merge', 'pair', last.lower()]]
        x = np.arange(len(rows))
        a.grid(False)
        a.grid(axis='y', alpha=0.25, lw=0.45, zorder=0)
        for b in x[:-1] + 0.5:
            a.axvline(b, color='.82', lw=0.45, ls=':', zorder=0)
        bw = 0.28
        for key, name, dx, c, m in [
            ('T', r'Cross-barcode $T_1$', -0.16, '#124971', 'o'),
            ('pair_pct', r'Query error $E_{\rm pair}$', 0.16, '#b71c1c', 's'),
        ]:
            y, lo, hi = np.array([[float(r[key + '_' + k]) for r in rows] for k in ['gain', 'lo', 'hi']])
            a.bar(x + dx, y, bw, color=c, alpha=0.22, edgecolor=c, lw=0.55, zorder=2)
            a.errorbar(
                x + dx, y, yerr=[y - lo, hi - y], label=name, fmt=m, color=c,
                capsize=2.0, ms=3.8, mec='black', mew=0.45, elinewidth=0.95, zorder=4,
            )
        a.set(ylim=(0, 22.5), yticks=[0, 5, 10, 15, 20], xlim=(-0.54, 3.54))
        a.set_xticks(x, labels, fontsize=7.2)
        a.tick_params(axis='x', length=0, pad=3.5)
    save(f, ax[0], FIG / 'objectives.pdf')


def variational():
    rows = read(RT / 'variational.csv')
    x = sorted({float(r['pct']) for r in rows})
    f, ax = pair(['(a) Collision bounds', '(b) Optimal costs'], 'Mean length', False)
    f.subplots_adjust(top=0.84, wspace=0.36)
    ys_all = []
    for a, curves in zip(ax, [
        [('B_star', r'$B^*$', 2), ('B_budget', r'$B_{u_D}$', 0), ('B_M', r'$B_M$', 4)],
        [('tree_T', r'Tree $T_1$', 3), ('T_star', r'$T^*$', 0), ('S_star', r'$S^*$', 2)],
    ]):
        a.axvline(10, color='.45', lw=0.65, ls='--', zorder=1)
        ys = {}
        for key, label, k in curves:
            ys[key] = [np.mean([float(r[key]) for r in rows if float(r['pct']) == v]) for v in x]
            line(a, x, ys[key], k, label)
        ys_all.append(ys)
        a.set(xlabel=r'Allowance $\rho$ (%)', xlim=(-1.3, 31.3), xticks=[0, 10, 20, 30])
        a.legend(
            loc='upper right', fontsize=6.5, handlelength=1.45, handletextpad=0.3,
            borderpad=0.25, labelspacing=0.18, frameon=True, facecolor='white',
            framealpha=0.88, edgecolor='none',
        )
    # Subtle shaded bands highlighting budget-forced collision floor & search gap
    ax[0].fill_between(x, ys_all[0]['B_M'], ys_all[0]['B_budget'], color='#124971', alpha=0.10, lw=0, zorder=1)
    ax[1].fill_between(x, ys_all[1]['T_star'], ys_all[1]['tree_T'], color='#ef6c00', alpha=0.13, lw=0, zorder=1)
    ax[1].text(19.5, 0.795, 'search gap', fontsize=6.5, ha='center', color='#b35000')
    ax[0].text(10.8, 0.615, r'$\rho=10\%$', fontsize=6.4, color='.32')
    ax[0].set(ylim=(0.305, 0.665), yticks=[0.35, 0.45, 0.55, 0.65])
    ax[1].set(ylim=(0.59, 1.09), yticks=[0.6, 0.75, 0.9, 1.05])
    f.savefig(FIG / 'variational.pdf', bbox_inches='tight', pad_inches=0.02)
    plt.close(f)
    print(FIG / 'variational.pdf')


if __name__ == '__main__':
    variational()
    objectives()
    alphabet()
    blocks()
