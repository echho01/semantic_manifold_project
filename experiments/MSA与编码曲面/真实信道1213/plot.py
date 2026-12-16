import matplotlib.pyplot as p, csv
from pathlib import Path
root=Path(__file__).resolve().parent
data=list(csv.DictReader(open(root/'summary.csv')))
fig,axes=p.subplots(2,2,figsize=(10,6.6),sharex=True,sharey=True)
for ax,group in zip(axes.flat,sorted(set(r['group'] for r in data))):
    def rows(ch,arm):
        return [r for r in data if r['group']==group and r['channel']==ch and r['arm']==arm]
    for arm,color in [('fixed','#536580'),('joint','#007d71'),('local','#d15c22')]:
        for ch,ls in [('awgn','-'),('rayleigh','--')]:
            rr=rows(ch,'joint' if arm=='local' else arm)
            ax.plot([0,5,10,15],[float(r['Dlocal' if arm=='local' else 'D']) for r in rr],ls,marker='o' if ch=='awgn' else 's',ms=4,color=color,label=arm+' / '+ch)
    name=('CIFAR-100' if 'cifar' in group else 'ImageNet-1K')+'   '+('ResNet-18' if 'resnet' in group else 'MobileNetV3-Small')
    ax.set_title(name,loc='left',fontsize=11,fontweight='bold')
    ax.grid(axis='y',alpha=.2);ax.spines[['top','right']].set_visible(False)
    ax.set_xticks([0,5,10,15])
fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=3,loc='upper center',frameon=False)
fig.supylabel('Received semantic distortion (lower is better)',fontsize=11)
fig.supxlabel('SNR (dB)   /   6 BPSK symbols per sample',fontsize=11)
fig.tight_layout(rect=(0,.01,1,.91))
fig.savefig(root/'channel.png',dpi=150)
