"""Contrast 16- and 64-point auxiliary training on identical evaluation subsets."""
from report import ROOT,save,read,TAGS
import numpy as np
means=list(read(ROOT/'means.csv'))
scales=list(read(ROOT/'scales.csv'))
data=[]
for folder in [ROOT,ROOT/'real']:
    raw=list(read(folder/'wide_results.csv'))
    assert len(raw)==240
    for tag in (TAGS[:4] if folder==ROOT else TAGS[4:]):
        for phase in ['latent','awgn10']:
            subset=[r for r in raw if r['tag']==tag and r['phase']==phase]
            assert len(set((r['seed'],r['subset']) for r in subset))==30
            assert max(float(r['warm_error']) for r in subset)<1.e-4
            for a in ['ae','rtdae','ae64']:
                row=dict(tag=tag,phase=phase,arm=a)
                if a=='ae64':
                    row.update({k:np.mean([float(r[k]) for r in subset]) for k in ('R16','R64','R500','W1','W2','D10','I')})
                else:
                    s=next(r for r in scales if r['tag']==tag and r['arm']==a and r['phase']==phase)
                    row.update({k:float(s[k]) for k in ('R16','R64','R500')})
                    m=next(r for r in means if r['tag']==tag and r['arm']==a and r['ch']=='awgn' and r['db']=='10')
                    q=next(r for r in means if r['tag']==tag and r['arm']==a and r['ch']=='latent') if phase=='latent' else m
                    row.update(W1=float(q['W1']),W2=float(q['W2']),D10=float(m['D']),I=float(m['I']))
                data.append(row)
save('training_size.csv',data)
for phase in ['latent','awgn10']:
    for a in ['ae','rtdae','ae64']:
        sel=[r for r in data if r['arm']==a and r['phase']==phase and r['tag'] in TAGS[4:]]
        print(phase,a,'R16 R64 R500 W1 W2 D10 I',
              np.mean([[r[k] for k in ('R16','R64','R500','W1','W2','D10','I')] for r in sel],axis=0).round(6))
