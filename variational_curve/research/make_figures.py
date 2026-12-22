"""Regenerate the letter's vector figures from checked measurements (Paper 1 editorial style)."""
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'experiments'))
from ieee_plot import pair, line, save, np
from check_delivery import read, sel, mean, tags, MS
FIG = HERE.parent / 'figures'


def rates():
    data = read(HERE / 'results/local_scale.csv')
    f, ax = pair(['(a) Circle', '(b) Product torus'], 'Excess rate (bits)')
    for j, a in enumerate(ax):
        a.set_xscale('log')
        a.grid(alpha=0.22, which='major', lw=0.45, zorder=0)
        ys_local = None
        xs_local = None
        lim_local = None
        for k, (name, label) in enumerate([('global', 'Global'), ('tilted', 'Tilted prior'), ('local', 'Local')]):
            rows = sel(data, n=720, dim=j + 1, mode=name)
            xs = [float(r['target']) for r in rows]
            ys = [float(r['excess']) for r in rows]
            line(a, xs, ys, k, label)
            if k != 1:
                lim = float(rows[0]['limit'])
                a.axhline(lim, color='#444444', lw=0.8, ls=':', label='Limit' if k == 0 else '_', zorder=2)
                if k == 2:
                    xs_local, ys_local, lim_local = xs, ys, lim
        # Subtle highlight of irreducible directional penalty on torus
        if j == 1 and lim_local is not None:
            a.axhspan(0.0, lim_local, color='#ffebee', alpha=0.55, zorder=0)
            a.text(0.0042, 0.042, r'$\Lambda_{\mathrm{dir}}$', fontsize=7.0, color='#8e0000')
        a.set(xlabel=r'Distortion $D$', xlim=(0.0022, 0.43), ylim=(-0.022, 0.365), yticks=[0, 0.1, 0.2, 0.3])
        a.set_xticks([0.003, 0.01, 0.03, 0.1, 0.3], ['.003', '.01', '.03', '.1', '.3'])
        a.minorticks_off()
    save(f, ax[0], FIG / 'defect_components.pdf')


def links(primary):
    ylabel = 'Full gain over Grid (%)' if primary else 'Full gain over Direction (%)'
    f, ax = pair(['(a) AWGN', '(b) Rayleigh fading'], ylabel)
    f.set_size_inches(3.52, 1.98)
    f.subplots_adjust(left=0.128, right=0.985, bottom=0.195, top=0.715, wspace=0.10)
    snr = [0, 5, 10, 15]
    # Unified dataset/backbone color mapping matching Paper 1 Fig. 4:
    # CIFAR-100/ResNet: navy (0), CIFAR-100/MobileNet: steel blue (5),
    # ImageNet/ResNet: crimson (2), ImageNet/MobileNet: amber (3)
    style_map = [0, 5, 2, 3]
    full_labels = [
        'CIFAR-100 / ResNet-18',
        'CIFAR-100 / MobileNetV3',
        'ImageNet / ResNet-18',
        'ImageNet / MobileNetV3',
    ]
    for a, ch in zip(ax, ['awgn', 'rayleigh']):
        if primary:
            a.axhspan(0.0, 42.0, color='#e8f5e9', alpha=0.32, zorder=0)
            a.axhline(0, color='black', lw=0.72, ls='--', zorder=1)
        else:
            a.axhspan(0.0, 11.5, color='#e8f5e9', alpha=0.48, zorder=0)
            a.axhspan(-4.5, 0.0, color='#ffebee', alpha=0.48, zorder=0)
            a.axhline(0, color='black', lw=0.75, ls='--', zorder=1)
        for tag, k, label in zip(tags, style_map, full_labels):
            rows = sel(read(MS / (tag + '_results.csv')), setting='val4', channel=ch)
            arms = ('full', 'geometry' if primary else 'direction')
            arr = np.array([[[mean(rows, 'D', arm=arm, db=db, seed=s) for db in snr]
                             for s in (1115, 1116, 1117)] for arm in arms])
            g = 100 * (1 - arr[0] / arr[1])
            line(a, snr, 100 * (1 - arr[0].mean(0) / arr[1].mean(0)), k, label, [g.min(0), g.max(0)])
        if primary:
            a.set(xlabel='SNR (dB)', xticks=snr, xlim=(-0.8, 15.8), ylim=(-2.0, 40.5), yticks=[0, 10, 20, 30, 40])
        else:
            a.set(xlabel='SNR (dB)', xticks=snr, xlim=(-0.8, 15.8), ylim=(-4.2, 10.6), yticks=[-4, 0, 4, 8])
    save(f, ax[0], FIG / ('full_grid.pdf' if primary else 'full_direction.pdf'), ncol=2)


if __name__ == '__main__':
    rates()
    links(True)
    links(False)
