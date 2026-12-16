"""Double precision sanity checks for the whitened pullback and its gradient."""
import torch as t
import math
t.manual_seed(1115)
t.set_default_dtype(t.float64)
N=7; x=t.randn(N,10);B=t.linalg.qr(t.randn(N,10,4)).Q.mT
M=t.randn(10,16);net=t.nn.Sequential(t.nn.Linear(10,12),t.nn.GELU(),t.nn.Linear(12,16))
J=t.randn(N,4,9)
g=J@J.mT
U=t.linalg.solve_triangular(t.linalg.cholesky(g),B,upper=False)
def evaluate():
    v=net[0](x)
    grad=.5*(1+t.erf(v/math.sqrt(2)))+v*t.exp(-.5*v*v)/math.sqrt(2*math.pi)
    D=U@M+((U@net[0].weight.T)*grad[:,None,:])@net[2].weight.T
    lam=t.linalg.eigvalsh(D@D.mT).reciprocal()
    a=lam.mean(1)
    return lam,2*a.log().mean()-.5*lam.log().sum(1).mean(),2*a.mean().log()-.5*lam.log().sum(1).mean()
lam,d,f=evaluate()
A=t.func.vmap(t.func.jacrev(lambda z:z@M+net(z)))(x)@B.mT
h=A.mT@A
ref=t.linalg.eigvals(t.linalg.solve(h,g)).real.sort(descending=True).values
assert t.allclose(lam,ref,atol=1e-10,rtol=1e-10)
print('max generalized eigenvalue error',float((lam-ref).abs().max().detach()))
assert f>=d>=0
for j in [1,2]:
    p=net[0].weight
    grad=t.autograd.grad(evaluate()[j],p)[0]
    step=t.randn_like(p)
    eps=1e-5
    with t.no_grad():
        start=p.clone();p.copy_(start+eps*step);high=evaluate()[j]
        p.copy_(start-eps*step);low=evaluate()[j];p.copy_(start)
        error=float(abs((high-low)/(2*eps)-(step*grad).sum()))
        print('loss',j,'directional derivative error',error)
        assert error<1e-7

