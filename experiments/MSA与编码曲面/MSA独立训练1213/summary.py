from pathlib import Path
import numpy as np, csv
root=Path(__file__).resolve().parent
def pack(fn,rows):
    with (root/fn).open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
allrows=[]; summary=[]
for path in sorted(root.glob('*_results.csv')):
    tag=path.stem[:-8]
    z=np.load(root/(tag+'.npz'))
    rec=list(csv.DictReader(path.open()))
    assert len(rec)==216
    allrows.extend(rec)
    for setting in ['common','calibrated']:
        for ch in ['clean','awgn','rayleigh']:
            for db in ([-1] if ch=='clean' else [0,5,10,15]):
                row=dict(dataset=rec[0]['dataset'],model=rec[0]['model'].split('.')[0],setting=setting,ch=ch,db=db,n=len(z['id']))
                errors={}
                for arm in ['fixed','msa','geometry','joint']:
                    def get(k):return np.stack([z[f'{i}_{arm}_{k}'] for i in (1115,1116,1117)]).astype(float)
                    e=get(f'{setting}_{ch}_{db}')
                    errors[arm]=e
                    sub=[v for v in rec if v['arm']==arm and v['channel']==ch and v['db']==str(db) and v['setting']==setting]
                    assert np.allclose(e.mean(1),[float(v['D']) for v in sub])
                    row[arm+'_MSA']=get('msa').mean()
                    row[arm+'_D']=e.mean()
                    row[arm+'_I']=np.mean([float(v['I']) for v in sub])
                for a in ['fixed','geometry','joint']:
                    diff=errors['msa']-errors[a]
                    m=diff.mean()
                    b=1.96*diff.mean(0).std(ddof=1)/np.sqrt(row['n'])
                    row.update({a+'_gain_percent':100*m/errors['msa'].mean(),a+'_delta':m,a+'_lo':m-b,a+'_hi':m+b,a+'_wins':sum(diff.mean(1)>0)})
                summary.append(row)
    z.close()
pack('seeds.csv',allrows)
for path in sorted(root.glob('*_extra.csv'))+sorted(root.glob('*_four.csv')):
    four=path.stem.endswith('_four')
    tag=path.stem.rsplit('_',1)[0]
    z=np.load(root/(path.stem+'.npz'))
    rec=list(csv.DictReader(path.open()))
    assert len(rec)==(54 if four else 108)
    for setting in (['val4'] if four else ['val5','hard']):
        for ch in ['clean','awgn','rayleigh']:
            for db in ([-1] if ch=='clean' else [0,5,10,15]):
                row=dict(dataset=rec[0]['dataset'],model=rec[0]['model'].split('.')[0],setting=setting,ch=ch,db=db,n=len(z['id']))
                errors={}
                for arm in ['msa','geometry']:
                    e=np.stack([z[f'{i}_{arm}_{setting}_{ch}_{db}'] for i in (1115,1116,1117)]).astype(float)
                    errors[arm]=e
                    sub=[v for v in rec if v['arm']==arm and v['channel']==ch and v['db']==str(db) and v['setting']==setting]
                    assert np.allclose(e.mean(1),[float(v['D']) for v in sub])
                    row[arm+'_D']=e.mean()
                    row[arm+'_I']=np.mean([float(v['I']) for v in sub])
                diff=errors['msa']-errors['geometry']
                m=diff.mean()
                b=1.96*diff.mean(0).std(ddof=1)/np.sqrt(row['n'])
                row.update(geometry_gain_percent=100*m/errors['msa'].mean(),geometry_delta=m,geometry_lo=m-b,geometry_hi=m+b,geometry_wins=sum(diff.mean(1)>0))
                summary.append(row)
    z.close()
pack('summary.csv',summary)
for row in summary:
    if row['db']==10:
        print(row['dataset'],row['model'][:3],row['setting'],row['ch'],*[round(row.get(k,0),4) for k in ('msa_I','geometry_I','msa_D','geometry_D','joint_D','geometry_gain_percent','geometry_lo','geometry_wins')])

