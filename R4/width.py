"""Fixed-energy width continuation and equal-cost triplets."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'R3'))
from multi import Grid,np
from concurrent.futures import ProcessPoolExecutor
from scipy.optimize import brentq
from verify import D3,D,save
def follow(nv):
    n,v=nv
    start=np.load(D3/f'dual_{n}_{v}_430.npz')
    G=Grid(n,v,1720,430);E=-.594
    free=start['test_0'];base=G.cost(free)
    def setd(d):
        G.d=d;G.e=G.c+d*np.array([-1.,0.,1.]);G.w=G.gamma*G.e;G.u=G.c/G.e
    def row(x,j):
        y=G.diagnostics(x)
        assert y['negative']==int(j==1) and y['ev2']>0 and y['err']<1e-10 and abs(y['E']-E)<1e-11
        assert y['edge']<0 and (j==0 or y['minH']>0)
        o=G.evaluate(x,details=True)
        av=G.c*o.H@(o.mu[o.mask]/G.w)
        fp=o.l-av/G.e
        slope=(fp[2]-fp[0])/(4*G.c)
        if j>0:assert slope<0
        return dict(n=n,v=v,d=G.d,root=j,gap=y['cost']-base,slope=slope,**y)
    rows=[];xs=[];x=start['test_2']
    for d in np.linspace(430,1032,17):
        setd(d);x=G.solve(x,E,'E',tol=6e-14)
        rows.append(row(x,2));xs.append(x)
    save(f'width_{n}.csv',rows)
    gaps=np.array([r['gap'] for r in rows])
    assert np.all(np.diff(gaps)<0) and gaps[0]>0 and gaps[-1]<0
    k=np.where(gaps<0)[0][0]
    def residual(d):
        setd(d)
        return G.cost(G.solve(xs[k],E,'E',tol=6e-14))-base
    dc=brentq(residual,rows[k-1]['d'],rows[k]['d'],xtol=1e-8)
    setd(dc)
    roots=[G.solve(x,E,'E',tol=6e-14) for x in (free,start['test_1'],xs[k])]
    test=[row(x,j) for j,x in enumerate(roots)]
    assert abs(test[0]['cost']-test[2]['cost'])<1e-11 and test[1]['gap']>0
    save(f'match_{n}.csv',test)
    np.savez_compressed(D/f'width_{n}.npz',track=np.array(xs),triplet=np.array(roots))
    print(n,dc,test[2]['slope'],test[1]['gap'],min(r['ev'] for r in rows),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:list(pool.map(follow,[(384,128),(768,256),(1024,512),(1536,512)]))
