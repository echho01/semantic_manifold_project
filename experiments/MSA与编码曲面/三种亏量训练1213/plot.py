from pathlib import Path
import csv
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
data=list(csv.DictReader((root/'summary.csv').open()))
fig,axes=plt.subplots(2,4,figsize=(13,6.4),sharex=True,sharey=True)
for j,(ds,net) in enumerate([('cifar100','resnet18'),('cifar100','mobilenetv3_small_100'),('imagenet-1k','resnet18'),('imagenet-1k','mobilenetv3_small_100')]):
    for i,ch in enumerate(['awgn','rayleigh']):
        ax=axes[i,j]
        ax.axhline(0,color='#344055',lw=1.3,ls='--',label='MSA reference')
        for arm,name,c,m in [('direction','Direction','#007872','o'),('full','Full defect','#4865bf','s'),('hybrid','RD + full defect','#c65723','^')]:
            sub=[r for r in data if r['group']==ds+'_'+net and r['channel']==ch and r['setting']=='val4' and r['method']==arm]
            ax.plot([int(r['db']) for r in sub],[float(r['msa_reduction_pct']) for r in sub],marker=m,color=c,lw=2,ms=5,label=name)
        ax.set_xticks([0,5,10,15]);ax.grid(axis='y',alpha=.22);ax.spines[['top','right']].set_visible(False)
        if i==0:ax.set_title(('CIFAR-100' if ds=='cifar100' else 'ImageNet-1K')+' / '+('ResNet-18' if net=='resnet18' else 'MobileNetV3-S'),fontsize=11)
        if j==0:ax.set_ylabel(('AWGN' if not i else 'Rayleigh')+' gain (%)')
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',ncol=4,frameon=False)
fig.supxlabel('SNR (dB)   /   Distortion reduction vs MSA, higher is better   /   4-bit calibration, 6 BPSK symbols',fontsize=11)
fig.tight_layout(rect=(0,0,1,.91))
fig.savefig(root/'relative.png',dpi=160)

