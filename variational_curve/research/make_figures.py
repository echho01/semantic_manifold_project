"""Regenerate the letter's vector figures from checked measurements."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'experiments'))
from ieee_plot import pair, line, save, np
from check_delivery import read, sel, mean, tags, MS
FIG=HERE.parent/'figures'

def rates():
    data=read(HERE/'results/local_scale.csv')
    f,ax=pair(['(a) Circle','(b) Product torus'],'Excess rate (bit)')
    for j,a in enumerate(ax):
        a.set_xscale('log')
        for k,(name,label) in enumerate([('global','Global'),('tilted','Tilted prior'),('local','Local')]):
            rows=sel(data,n=720,dim=j+1,mode=name)
            line(a,[float(r['target']) for r in rows],[float(r['excess']) for r in rows],k,label)
            if k!=1:
                a.axhline(float(rows[0]['limit']),color='.18',lw=.75,ls=':',label='Limit' if k==0 else '_')
        a.set(xlabel=r'Distortion $D$',xlim=(.0022,.43),ylim=(-.022,.36),yticks=[0,.1,.2,.3])
        a.set_xticks([.003,.01,.03,.1,.3],['.003','.01','.03','.1','.3'])
        a.minorticks_off()
    save(f,ax[0],FIG/'defect_components.pdf')

def links(primary):
    f,ax=pair(['(a) AWGN','(b) Rayleigh fading'],'Full gain over Grid (%)' if primary else 'Full gain over Direction (%)')
    snr=[0,5,10,15]
    for a,ch in zip(ax,['awgn','rayleigh']):
        a.axhline(0,color='black',lw=.7,ls=':')
        for tag,k,label in zip(tags,[2,3,0,1],['C/R','C/M','I/R','I/M']):
            rows=sel(read(MS/(tag+'_results.csv')),setting='val4',channel=ch)
            arms = ('full', 'geometry' if primary else 'direction')
            arr=np.array([[[mean(rows,'D',arm=arm,db=db,seed=s) for db in snr] for s in (1115,1116,1117)] for arm in arms])
            g=100*(1-arr[0]/arr[1])
            line(a,snr,100*(1-arr[0].mean(0)/arr[1].mean(0)),k,label,[g.min(0),g.max(0)])
        a.set(xlabel='SNR (dB)',xticks=snr,xlim=(-.8,15.8),yticks=[0,10,20,30,40] if primary else [-4,0,4,8])
    save(f,ax[0],FIG/('full_grid.pdf' if primary else 'full_direction.pdf'))

if __name__=='__main__':
    rates()
    links(True)
    links(False)
