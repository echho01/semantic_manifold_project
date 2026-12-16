import csv
from pathlib import Path
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
rows=list(csv.DictReader((root/'summary.csv').open()))
fig,axes=plt.subplots(2,4,figsize=(13,6.2),sharex=True,sharey=True)
for j,(ds,net) in enumerate([('cifar100','res'),('cifar100','mob'),('imagenet-1k','res'),('imagenet-1k','mob')]):
    for i,ch in enumerate(['awgn','rayleigh']):
        ax=axes[i,j]
        for name,color in [('geometry','#ad4d20'),('msa','#007771')]:
            for setting,ls in [('common','--'),('val4','-')]:
                r=[v for v in rows if v['dataset']==ds and v['model'].startswith(net) and v['setting']==setting and v['ch']==ch]
                ax.plot([0,5,10,15],[float(v[name+'_D']) for v in r],ls=ls,color=color,marker='o' if setting=='val4' else None,ms=4,label=('Geometry' if name=='geometry' else 'MSA')+(' / original scale' if setting=='common' else ' / 4-bit calibration'))
        ax.set_xticks([0,5,10,15]);ax.grid(axis='y',alpha=.22);ax.spines[['top','right']].set_visible(False)
        if i==0:ax.set_title(('CIFAR-100' if ds=='cifar100' else 'ImageNet-1K')+' / '+('ResNet-18' if net=='res' else 'MobileNetV3-S'),fontsize=11)
        if j==0:ax.set_ylabel(('AWGN' if not i else 'Rayleigh')+' distortion')
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',ncol=4,frameon=False)
fig.supxlabel('SNR (dB)    /    64 anchors, 6 BPSK symbols per image',fontsize=11)
fig.tight_layout(rect=(0,0,1,.91))
fig.savefig(root/'comparison.png',dpi=150)

