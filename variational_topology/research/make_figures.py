"""Regenerate the VTC figures from hard assignments."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'experiments'))
from ieee_plot import pair, line, save, np
from check_delivery import read, sel, mean, RT
FIG=HERE.parent/'figures'

def alphabet():
    data=sel(read(RT/'assignment.csv'),n=16,channel='clean')
    f,ax=pair(['(a) Cross-barcode','(b) Collision bound'],'Length',False)
    x=np.arange(4)
    for a,key in zip(ax,['T','collision']):
        for k,m,l in [(0,'nearest','Nearest'),(2,'cone','Cone')]:
            rows=sel(data,method=m)
            line(a,x,[mean(rows,key,M=2**(i+3)) for i in x],k,l)
        line(a,x,[mean(data,'floor',M=2**(i+3)) for i in x],4,'Size bound')
        a.set_xticks(x,[8,16,32,64])
        a.set(xlim=(-.19,3.19),xlabel=r'Alphabet size $M$')
    ax[0].set(ylim=(-.08,1.48),yticks=[0,.4,.8,1.2])
    ax[1].set(ylim=(-.045,.8),yticks=[0,.2,.4,.6,.8])
    save(f,ax[0],FIG/'alphabet.pdf')

def blocks():
    data=read(RT/'transfer.csv')
    f,ax=pair(['(a) 16-point evaluation','(b) 64-point evaluation'],r'Reduction in $T_1$ (%)',False)
    for a,n in zip(ax,[16,64]):
        a.axhline(0,color='black',lw=.65,ls=':')
        base=mean(data,'T',n=n,method='nearest')
        for k,method,label in [(0,'stress','Stress'),(1,'merge','Tree'),(2,'cone','Cone')]:
            x=np.array([0.,2.5,5.,10.,20.])
            v=[base]+[mean(data,'T',n=n,method=method,cap=c) for c in [1.025,1.05,1.1,1.2]]
            line(a,x,100*(1-np.array(v)/base),k,label)
        a.set(xlim=(-1.,21),xticks=[0,5,10,15,20],xlabel=r'Allowance $\rho$ (%)')
    ax[0].set(ylim=(-2,34),yticks=[0,10,20,30])
    ax[1].set(ylim=(-1.8,3.2),yticks=[-1,0,1,2,3])
    save(f,ax[0],FIG/'transfer.pdf')

def objectives():
    data=sel(read(RT/'objectives.csv'),channel='rayleigh10')
    f,ax=pair(['(a) 16-point blocks','(b) 64-point blocks'],'Reduction (%)')
    f.subplots_adjust(bottom=.135,top=.73)
    for a,n,last in zip(ax,[16,64],['Cone','Stress']):
        labels=['Edge','Tree','Pair',last]
        rows=[sel(data,n=n,method=m)[0] for m in ['edge','merge','pair',last.lower()]]
        x=np.arange(len(rows))
        a.grid(axis='y',color='.86',lw=.45,zorder=0)
        for key,name,dx,c,m in [('T',r'Cross-barcode $T_1$',-.12,'#164ce2','o'),
                                 ('pair_pct',r'Query error $E_{\rm pair}$',.12,'#d22025','s')]:
            y,lo,hi=np.array([[float(r[key+'_'+k]) for r in rows] for k in ['gain','lo','hi']])
            a.errorbar(x+dx,y,yerr=[y-lo,hi-y],label=name,fmt=m,color=c,
                       capsize=2.15,ms=4.1,mec='black',mew=.55,elinewidth=1.05,zorder=3)
        a.set(ylim=(0,22),yticks=[0,5,10,15,20],xlim=(-.54,3.54))
        a.set_xticks(x,labels,fontsize=7.1)
        a.tick_params(axis='x',length=0,pad=4)
    save(f,ax[0],FIG/'objectives.pdf')

if __name__=='__main__':
    objectives()
    alphabet()
    blocks()
