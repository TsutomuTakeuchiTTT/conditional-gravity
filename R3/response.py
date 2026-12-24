"""Check the envelope derivative by resolving both sides at fixed energy."""
from experiment import *
def sensitivity():
    out=[]
    for n,v in GRIDS:
        if n<128:continue
        for d in (430,1032):
            G=Grid(n,v,1720,d)
            key=f'{n}_{v}_{d}';data=np.load(OUT/('dual_'+key+'.npz'))
            for j in [0,1,2]:
                x=data['test_'+str(j)];o=G.evaluate(x,details=True)
                z=G.c*o.H
                # k is the conditional cell probability, with per-level sum 1.
                kh=o.mu[o.mask]/G.w
                mean=z@kh
                fp=o.l-mean/G.e
                slope=(fp[2]-fp[0])/(4*G.c)
                if j==0:assert abs(slope)<1e-15
                else:assert slope<0
                r=dict(n=n,v=v,d=d,root=j,E=-.594,derivative=slope)
                oldmask=o.mask;del o
                for h,name in [(.1,'large'),(.01,'small')]:
                    costs=[];switch=[]
                    for sign in [-1,1]:
                        G.d=d+sign*h;G.e=G.c+G.d*np.array([-1.,0.,1.])
                        G.w=G.gamma*G.e;G.u=G.c/G.e
                        y=G.solve(x,-.594,'E',tol=5e-14)
                        cost=G.cost(y)
                        mask=y[:n,None]-y[-1]*G.K+logsumexp(y[n:-1]+np.log(G.gamma))>0
                        costs.append(cost);switch.append(np.sum(mask!=oldmask))
                    fd=(costs[1]-costs[0])/(2*h)
                    r[name+'_fd']=fd;r[name+'_changed']=max(switch)
                    r[name+'_err']=abs(slope-fd)
                G.d=d;G.e=G.c+G.d*np.array([-1.,0.,1.])
                G.w=G.gamma*G.e;G.u=G.c/G.e
                out.append(r)
    save('response',out)
    print('max absolute errors',*[max(r[k+'_err'] for r in out) for k in ['large','small']])
    print('with switches',*[sum(r[k+'_changed']>0 for r in out) for k in ['large','small']])
    assert max(r['small_err'] for r in out)<2e-10
if __name__=='__main__':sensitivity()
