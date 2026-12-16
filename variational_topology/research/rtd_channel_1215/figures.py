"""Multi-scale robustness and publication-size figures from the recorded CSVs."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from report import ROOT,TAGS,read,save
from collections import defaultdict

plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,
                     'text.color':'#173149','axes.labelcolor':'#173149','xtick.color':'#374f61','ytick.color':'#374f61'})
means=list(read(ROOT/'means.csv'))
arms=['ae','rtdae','ae123','sem_ctrl','link123','rtd','topoae','lite']
colors=['#38557a','#007f7e','#cc7439']
labels=['普通 AE','RTD-AE','三阶 RTD-AE']


def collect():
    output=[]
    for folder in [ROOT,ROOT/'real']:
        big=list(read(folder/'scale500.csv'))
        medium=list(read(folder/'scale32.csv'))
        assert len(big)==1920 and len(medium)==1536
        assert all(abs(float(r['R1_500'])-(float(r['forward'])+float(r['reverse']))/2)<1e-8 for r in big)
        for tag in (TAGS[:4] if folder==ROOT else TAGS[4:]):
            for a in arms:
                for phase in ['latent','awgn10']:
                    base=next(r for r in means if r['tag']==tag and r['arm']==a and
                        (r['ch']=='latent' if phase=='latent' else (r['ch']=='awgn' and r['db']=='10')))
                    b=[float(r['R1_500']) for r in big if (r['tag'],r['arm'],r['phase'])==(tag,a,phase)]
                    assert len(b)==30 and np.isfinite(b).all()
                    m=[r for r in medium if r['tag']==tag and r['arm']==a]
                    val=phase=='awgn10' and a!='lite'
                    if val:
                        assert len(m)==48
                    output.append(dict(tag=tag,arm=a,phase=phase,R16=float(base['R1']),
                        R32=np.mean([float(r['R1']) for r in m]) if val else '',
                        R64=float(base['R1_64']),R500=np.mean(b),
                        R2_32=np.mean([float(r['R2']) for r in m]) if val else '',
                        R3_32=np.mean([float(r['R3']) for r in m]) if val else ''))
    save('scales.csv',output)
    return output


def style(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.grid(axis='y',color='#d8e1e7',lw=.7,zorder=0)
    ax.set_axisbelow(True)


def scale_chart(data):
    fig,axs=plt.subplots(1,2,figsize=(11.6,4.8))
    fig.subplots_adjust(left=.075,right=.98,top=.68,bottom=.2,wspace=.21)
    fig.text(.035,.89,'RTD-AE 相对普通 AE 的拓扑改善随批量变化',fontsize=17,weight='bold')
    fig.text(.035,.804,'四组真实特征等权平均，正值表示同一批量下的双向一阶 RTD 更低。',fontsize=11)
    for j,phase in enumerate(['latent','awgn10']):
        ax=axs[j]
        style(ax)
        keys=['R16','R64','R500'] if j==0 else ['R16','R32','R64','R500']
        def value(a):
            sub=[r for r in data if r['tag'] in TAGS[4:] and r['arm']==a and r['phase']==phase]
            return np.mean([[float(r[k]) for k in keys] for r in sub],axis=0)
        for a in arms:
            if j and a=='lite': continue
            print(phase,a,value(a).round(5))
        gains=100*(1-value('rtdae')/value('ae'))
        print('gain',gains)
        ax.bar(range(len(keys)),gains,width=.54,color=[colors[1] if v>0 else colors[2] for v in gains])
        ax.axhline(0,color='#38557a',lw=1)
        ax.set_title(['编码空间','10 dB AWGN 后的硬接收'][j],fontsize=12,pad=10)
        ax.set_xticks(range(len(keys)),[k[1:]+' 点' for k in keys])
        ax.set_ylim(min(0,min(gains))-.23*max(1,np.ptp(gains)),max(0,max(gains))+.22*max(1,np.ptp(gains)))
        for i,v in enumerate(gains):
            ax.annotate(f'{v:+.2f}%',(i,v),xytext=(0,4 if v>=0 else -4),textcoords='offset points',
                        ha='center',va='bottom' if v>=0 else 'top',fontsize=10)
    fig.text(.04,.048,'各图使用独立纵轴，单位为 %。500 点结果按原论文建议重复抽样 10 次。',fontsize=10,color='#49647b')
    fig.savefig(ROOT/'batch.png',dpi=150)


def topology_chart():
    fig,axs=plt.subplots(1,2,figsize=(11.4,5.3))
    fig.subplots_adjust(left=.165,right=.98,top=.71,bottom=.2,wspace=.32)
    fig.text(.035,.90,'合成点云与真实特征的环洞误差',fontsize=17,weight='bold')
    fig.text(.035,.815,'10 dB AWGN，64 点普通持久图。以全部条形消失的代价为 1，数值越低越好。',fontsize=11)
    for j,(tag,k) in enumerate([('ring',1),('sphere',2)]):
        ax=axs[j]
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        ax.grid(axis='x',color='#dce4ea',lw=.7)
        ax.set_axisbelow(True)
        def ratio(arm,real):
            sub=[r for r in means if r['arm']==arm and r['ch']=='awgn' and r['db']=='10' and
                (r['tag'] in TAGS[4:] if real else r['tag']==tag)]
            return sum(float(r['W'+str(k)]) for r in sub)/sum(float(r['empty'+str(k)]) for r in sub)
        for offset,isreal,color in [(-.17,False,colors[1]),(.17,True,colors[0])]:
            vals=[ratio(a,isreal) for a in ['topoae','ae','rtdae','ae123','sem_ctrl','link123']]
            ax.barh(np.arange(6)+offset,vals,height=.29,color=color)
            for i,v in enumerate(vals):
                ax.text(v+.025,i+offset,f'{v:.2f}',va='center',fontsize=8.5)
        ax.set_yticks(range(6),['TopoAE','普通 AE','RTD-AE','三阶 RTD-AE','纯语义','信道三阶'] if j==0 else ['']*6)
        ax.invert_yaxis()
        ax.set_title(['一维环   /   圆环与真实特征','二维空腔   /   球面与真实特征'][j],fontsize=12,pad=12)
        ax.axvline(1,color='#b66635',ls='--',lw=1.2)
        ax.set_xlim(0,1.53)
    fig.text(.14,.06,'●   合成数据',color=colors[1],fontsize=11)
    fig.text(.33,.06,'●   四组真实特征',color=colors[0],fontsize=11)
    fig.text(.56,.06,'虚线为源持久图到空图的距离基准',color='#995220',fontsize=10)
    fig.savefig(ROOT/'holes.png',dpi=150)


if __name__=='__main__':
    topology_chart()
    scale_chart(collect())
