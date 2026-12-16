"""Single-column vector plots sized for IEEEtran."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
font=next((f for f in ['Times New Roman','Liberation Serif','STIXGeneral'] if any(x.name==f for x in font_manager.fontManager.ttflist)))
plt.rcParams.update({'font.family':font,'mathtext.fontset':'stix','font.size':8,'axes.labelsize':8.4,
    'axes.titlesize':8.5,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'axes.linewidth':.72,
    'xtick.direction':'in','ytick.direction':'in','xtick.major.size':2.6,'ytick.major.size':2.6,
    'axes.labelpad':1.4,'xtick.major.pad':2.3,'ytick.major.pad':2.3,'pdf.fonttype':42,'ps.fonttype':42,
    'axes.unicode_minus':False,'legend.fontsize':7.3})
styles=[('#164ce2','o','-'),('#008141','v','--'),('#e51c23','s','-'),('#ae159b','^','--'),('#242424','D',':')]

def pair(titles,ylabel,share=True):
    f,ax=plt.subplots(1,2,figsize=(3.5,1.89),sharey=share)
    f.subplots_adjust(left=.126,right=.982,bottom=.206,top=.735,wspace=.11 if share else .32)
    for a,title in zip(ax,titles):
        a.set_title(title,pad=3)
        a.tick_params(top=True,right=True)
    ax[0].set_ylabel(ylabel)
    return f,ax

def line(a,x,y,k,name,band=None):
    c,m,ls=styles[k]
    if band is not None:
        a.fill_between(x,band[0],band[1],color=c,alpha=.14,lw=0)
    a.plot(x,y,marker=m,color=c,ls=ls,mec='black',mew=.43,ms=3.5,lw=1.05,label=name,clip_on=False,zorder=4)

def save(f,a,p,ncol=None):
    h,l=a.get_legend_handles_labels()
    lg=f.legend(h,l,loc='upper center',bbox_to_anchor=(.52,1.01),ncol=ncol or len(l),
                handletextpad=.35,columnspacing=.9,handlelength=1.6,borderpad=.3,
                framealpha=1,edgecolor='#bcbcbc',fancybox=False)
    lg.get_frame().set_linewidth(.45)
    f.savefig(p,bbox_inches='tight',pad_inches=.018)
    plt.close(f)
    print(p)
