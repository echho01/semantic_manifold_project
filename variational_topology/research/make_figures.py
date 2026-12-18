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
    f,ax=pair([r'(a) Cross-barcode $T_1$',r'(b) Collision bound $B_\pi$'],'Mean length',False)
    f.subplots_adjust(top=.77,wspace=.34)
    x=np.arange(4)
    for a,key in zip(ax,['T','collision']):
        a.grid(axis='y',color='.86',lw=.45,zorder=0)
        ys={}
        for k,m,l in [(0,'nearest','Nearest'),(2,'cone','Cone')]:
            rows=sel(data,method=m)
            ys[m]=[mean(rows,key,M=2**(i+3)) for i in x]
            line(a,x,ys[m],k,l)
        a.fill_between(x,ys['cone'],ys['nearest'],color='#e51c23',alpha=.10,lw=0,zorder=1)
        line(a,x,[mean(data,'floor',M=2**(i+3)) for i in x],4,r'Size bound $B_M$')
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
    f,ax=pair(['(a) 16-point blocks','(b) 64-point blocks'],'Reduction vs. Nearest (%)')
    f.subplots_adjust(bottom=.135,top=.77)
    for a,n,last in zip(ax,[16,64],['Cone','Stress']):
        labels=['Edge','Tree','Pair',last]
        rows=[sel(data,n=n,method=m)[0] for m in ['edge','merge','pair',last.lower()]]
        x=np.arange(len(rows))
        a.grid(axis='y',color='.86',lw=.45,zorder=0)
        for b in x[:-1]+.5:
            a.axvline(b,color='.80',lw=.45,ls=':',zorder=0)
        for key,name,dx,c,m in [('T',r'Cross-barcode $T_1$',-.14,'#164ce2','o'),
                                 ('pair_pct',r'Query error $E_{\rm pair}$',.14,'#e51c23','s')]:
            y,lo,hi=np.array([[float(r[key+'_'+k]) for r in rows] for k in ['gain','lo','hi']])
            a.errorbar(x+dx,y,yerr=[y-lo,hi-y],label=name,fmt=m,color=c,
                       capsize=2.0,ms=4.1,mec='black',mew=.55,elinewidth=1.0,zorder=3)
        a.set(ylim=(0,22),yticks=[0,5,10,15,20],xlim=(-.54,3.54))
        a.set_xticks(x,labels,fontsize=7.3)
        a.tick_params(axis='x',length=0,pad=4)
    save(f,ax[0],FIG/'objectives.pdf')

def variational():
    rows = read(RT/'variational.csv')
    x = sorted({float(r['pct']) for r in rows})
    f, ax = pair(['(a) Collision bounds', '(b) Optimal costs'], 'Mean length', False)
    f.subplots_adjust(top=.77, wspace=.36)
    for a, curves in zip(ax, [
        [('B_star', r'$B^*$', 2), ('B_budget', r'$B_{u_D}$', 0), ('B_M', r'$B_M$', 4)],
        [('tree_T', r'Tree $T_1$', 3), ('T_star', r'$T^*$', 0), ('S_star', r'$S^*$', 2)]
    ]):
        a.grid(axis='y', color='.86', lw=.45, zorder=0)
        a.axvline(10, color='.45', lw=.6, ls=(0, (2, 2)), zorder=1)
        ys = {}
        for key, label, k in curves:
            ys[key] = [np.mean([float(r[key]) for r in rows if float(r['pct']) == v]) for v in x]
            line(a, x, ys[key], k, label)
        a.set(xlabel=r'Allowance $\rho$ (%)', xlim=(-1.3,31.3), xticks=[0,10,20,30])
        a.legend(loc='upper right', fontsize=6.8, handlelength=1.6, handletextpad=.3,
                 borderpad=.25, labelspacing=.18, framealpha=1, edgecolor='#bcbcbc', fancybox=False
                 ).get_frame().set_linewidth(.45)
    ax[1].fill_between(x, ys['T_star'], ys['tree_T'], color='#ae159b', alpha=.10, lw=0, zorder=1)
    ax[1].text(19.5, .795, 'search gap', fontsize=6.6, ha='center', color='#6d0d61')
    ax[0].text(10.8, .62, r'$\rho=10\%$', fontsize=6.6, color='.3')
    ax[0].set(ylim=(.303,.665),yticks=[.35,.45,.55,.65])
    ax[1].set(ylim=(.59,1.09),yticks=[.6,.75,.9,1.05])
    f.savefig(FIG/'variational.pdf', bbox_inches='tight', pad_inches=.022)
    from matplotlib import pyplot as plt
    plt.close(f)


if __name__=='__main__':
    variational()
    objectives()
    alphabet()
    blocks()
