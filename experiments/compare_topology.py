"""Compare the same hard block searches with different topological losses.
The two feature extractors share image IDs, so resample their blocks together.
"""
from check_delivery import RT, read, sel, tags, np
import csv

def aggregate():
    edge=read(RT/'edge_pair.csv')
    assert len(edge)==1920
    query=read(RT/'query_test.csv')
    out=[]
    for n in (16,64):
        base=read(RT/('assignment_cifar.csv' if n==16 else 'matched64.csv'))
        def index(rows):
            return {(r['tag'],r['method'],r['channel'],int(r['block'])):r for r in rows}
        t=index(base+sel(edge,n=n))
        q=index(sel(query,n=n)+sel(edge,n=n))
        for ch in ('clean','awgn5','rayleigh10'):
            methods=['nearest','edge','merge','pair','cone' if n==16 else 'stress']
            def get(m):
                scores=[]
                for tag in tags[:2]:
                    values=[]
                    for i in range(2048//n):
                        key=(tag,m,ch,i)
                        a,b=t[key],q[key]
                        assert abs(float(a['D'])-float(b['D']))<1e-10
                        values.append([float(a['T']),100*float(b['error']),float(a['D'])])
                    scores.append(values)
                return np.array(scores)
            ref=get('nearest')
            bs=np.random.default_rng(1024+n).integers(2048//n,size=(5000,2048//n))
            for m in methods:
                x=get(m)
                if ch=='clean':
                    assert (x[:,:,2]<=1.10*ref[:,:,2]+1e-10).all()
                row=dict(n=n,channel=ch,method=m)
                for k,name in enumerate(['T','pair_pct','D']):
                    v=x[:,:,k].mean(0)
                    u=ref[:,:,k].mean(0)
                    diff=100*(1-v[bs].mean(1)/u[bs].mean(1))
                    row[name]=v.mean()
                    row[name+'_gain']=100*(1-v.mean()/u.mean())
                    row[name+'_lo'],row[name+'_hi']=np.quantile(diff,[.025,.975])
                out.append(row)
                print(n,ch,m,'%.3f %.2f %.3f | %.2f %.2f'%(row['T'],row['pair_pct'],row['D'],row['T_gain'],row['pair_pct_gain']))
    with (RT/'objectives.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=out[0])
        w.writeheader()
        w.writerows(out)

if __name__=='__main__':
    aggregate()
