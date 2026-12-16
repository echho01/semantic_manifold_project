"""Plot the paired size ablation separately from the original experiment."""
from figures import ROOT,read,TAGS,plt,np,style,colors
data=list(read(ROOT/'training_size.csv'))
fig,axes=plt.subplots(1,2,figsize=(11.6,5))
fig.subplots_adjust(left=.07,right=.98,top=.705,bottom=.235,wspace=.21)
fig.text(.04,.895,'增大 RTD 训练批量后，500 点评估的结果发生反转',weight='bold',fontsize=17)
fig.text(.04,.813,'相对普通 AE 的双向一阶 RTD 降幅，四组真实特征等权平均。正值表示改善，两图纵轴独立。',fontsize=10.5)
for ax,phase,label in zip(axes,['latent','awgn10'],['编码空间','10 dB AWGN 后的硬接收']):
    def scores(arm):
        return np.mean([[float(r[k]) for k in ['R16','R64','R500']] for r in data if r['tag'] in TAGS[4:] and r['arm']==arm and r['phase']==phase],axis=0)
    style(ax)
    ax.axhline(0,color='#42576a',lw=.8)
    ax.set_xticks(range(3),['评估 16 点','评估 64 点','评估 500 点'])
    ax.set_title(label,pad=10,fontsize=12)
    ax.set_ylim((-14,16) if phase=='latent' else (-.1,4.3))
    for offset,arm,name,col in [(-.185,'rtdae','16 点训练',colors[0]),(.185,'ae64','64 点训练',colors[1])]:
        gain=100*(1-scores(arm)/scores('ae'))
        ax.bar(np.arange(3)+offset,gain,color=col,width=.35,label=name)
        for i,v in enumerate(gain):
            ax.annotate(f'{v:+.2f}%',(i+offset,v),xytext=(0,4 if v>=0 else -4),textcoords='offset points',ha='center',va='bottom' if v>=0 else 'top',fontsize=9)
fig.legend(*axes[0].get_legend_handles_labels(),ncol=2,frameon=False,loc='lower center',bbox_to_anchor=(.5,.044))
fig.savefig(ROOT/'training.png',dpi=145)
