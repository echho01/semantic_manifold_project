"""Paper-specific regression tests. Run after generation, from the repository root."""
import sys, unittest
from check_delivery import read, sel, values, mean, ROOT, RT, MS, tags, np
sys.path.insert(0,str(RT))
from assignment import split, norm, cdist, tree, minimum_spanning_tree
from costs import closure

class Delivery(unittest.TestCase):
    def test_grid(self):
        a=read(ROOT/'variational_curve/research/results/local_scale.csv')
        self.assertEqual(len(a),96)
        self.assertLess(abs(values(a,'actual')-values(a,'target')).max(),1e-10)
        self.assertLess(abs(values(a,'excess',n=360)-values(a,'excess',n=720)).max(),1e-6)
        for dim,ref in [(1,[.21124675,0]),(2,[.24457032,.10423415])]:
            for mode,val in zip(['global','local'],ref):
                r=sel(a,n=720,dim=dim,target=.003,mode=mode)
                self.assertAlmostEqual(mean(r,'limit'),val,7)
                self.assertLess(abs(mean(r,'excess')-val),.0013)
    def test_link_table(self):
        s=read(MS/'summary.csv')
        src=(ROOT/'variational_curve/main.tex').read_text(encoding='utf8')
        for t in tags:
            r=read(RT/'real'/(t+'_cost.csv'))
            for ch,db in [('clean',-1),('awgn',0),('rayleigh',10)]:
                row=[mean(s,'D',setting='val4',method=k,group=t,channel=ch,db=db) for k in ['geometry','msa','direction','full']]
                row.append(mean(r,'D',arm='sem_ctrl',ch=ch,db=db))
                self.assertIn('&'.join('%.3f'%v for v in row),src)
    def test_bounds(self):
        a=np.ones((4,4))-np.eye(4)
        a[0,1]=a[1,0]=.2
        a[2,3]=a[3,2]=.4
        b=(np.arange(4)[:,None]//2!=np.arange(4)//2).astype(float)
        for k,v in split(a,b,2).items():
            self.assertAlmostEqual(v,0 if k=='loops' else .3)
        rng=np.random.default_rng(1115)
        for n in [4,8,16]:
            for _ in range(50):
                x=rng.normal(size=(n,3))
                y=x[rng.integers(n//2,size=n)]
                a,b=[norm(cdist(u,u)) for u in (x,y)]
                split(a,b,n//2)
                self.assertAlmostEqual(split(a,a,n)['T'],0)
    def test_pair_bounds(self):
        rng=np.random.default_rng(241216)
        for n in (2,3,4,7,16,64):
            for _ in range(32):
                def draw():
                    x=np.triu(rng.integers(0,15,size=(n,n)),1)/10
                    return x+x.T
                a,b=draw(),draw()
                delta=abs(np.minimum(closure(a),1)-np.minimum(closure(b),1))
                u,v=np.minimum(a,1),np.minimum(b,1)
                twice=tree(u).sum()+tree(v).sum()-2*tree(np.minimum(u,v)).sum()
                self.assertLessEqual(twice,delta.sum()/2+1.e-9)
                self.assertLessEqual(delta.sum()/2,(n*n//4)*twice+1.e-9)
                d=[]
                for x in [a,b]:
                    t=minimum_spanning_tree(np.triu(x+1.,1)).tocoo()
                    d.extend(abs(a-b)[t.row,t.col])
                self.assertLessEqual(delta.max(),max(d)+1.e-9)
                self.assertLessEqual(max(d),np.linalg.norm(d)+1.e-9)
    def test_objectives(self):
        s=read(RT/'objectives.csv')
        self.assertEqual(len(s),30)
        for n,arm,t,p in [(16,'cone',15.86,13.55),(16,'pair',10.76,17.48),
                           (64,'merge',8.56,17.63),(64,'pair',3.13,18.00),(64,'edge',9.74,15.41)]:
            r=sel(s,n=n,channel='rayleigh10',method=arm)
            for k,x in [('T',t),('pair_pct',p)]:
                self.assertEqual(round(mean(r,k+'_gain'),2),x)
                self.assertGreater(mean(r,k+'_lo'),0)
        q=read(RT/'real/scale500.csv')
        for m,a,b in [('topoae',26.67,77.22),('lite',30.13,83.22),('sem_ctrl',34.09,73.17)]:
            for ph,x in [('latent',a),('awgn10',b)]:
                self.assertEqual(round(mean(q,'R1_500',arm=m,phase=ph),2),x)
    def test_block_tables(self):
        q=read(RT/'query_test.csv')
        src=(ROOT/'variational_topology/main.tex').read_text(encoding='utf8')
        for n,file,arms in [(16,'assignment_cifar',['nearest','merge','cone']),(64,'matched64',['nearest','stress','merge'])]:
            for tag in tags[:2]:
                for ch in ['clean','awgn5','rayleigh10']:
                    rows=sel(read(RT/(file+'.csv')),tag=tag,channel=ch)
                    s=sel(q,n=n,tag=tag,channel=ch)
                    for arm in arms:
                        np.testing.assert_allclose(values(rows,'D',method=arm),values(s,'D',method=arm),atol=1e-12)
                    row=[mean(rows,'T',method=m) for m in arms]+[mean(rows,'D',method=m) for m in arms[::2]]
                    self.assertIn('&'.join('%.3f'%v for v in row),src)
                    if ch=='clean':
                        for m in arms:
                            self.assertTrue((values(rows,'D',method=m)<=1.1*values(rows,'D',method='nearest')+1e-10).all())
                    else:
                        d=values(rows,'T',method=arms[-1])-values(rows,'T',method='nearest')
                        self.assertLess(d.mean(),0)
                        if n==64:
                            lo,hi=np.quantile(np.random.default_rng(64).choice(d,(5000,32)).mean(1),[.025,.975])
                            print(tag,ch,'64-point paired CI',lo,hi)
if __name__=='__main__':
    unittest.main()
