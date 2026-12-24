from product import *
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from scipy.special import lambertw,softmax
from scipy.optimize import brentq
import csv,argparse

def save(name,rows):
    with open(OUT/(name+'.csv'),'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader()
        for r in rows:w.writerow({k:m.nstr(v,38) if isinstance(v,M) else v for k,v in r.items()})

def scout(n,v,V):
    # Separate float64 calculation on a fixed grid in log central mass factor.
    x=np.linspace(-2,10,1201)
    r=np.linspace(0,1,n+1)
    a,b=r[:-1],r[1:];s=np.diff(r**3)
    B=1.5*(b*b-a*a)/s;D=6*((b**5-a**5)/5-a**3*(b*b-a*a)/2)/s**2
    t=np.linspace(0,V,v+1)
    w=np.diff((t/V)**3);k=.3*np.diff(t**5)/np.diff(t**3)
    def profile(x):
        y=np.zeros((n,len(x)));y[0]=s[0]*np.exp(x)
        ya=np.zeros_like(y);ya[0]=y[0]
        logrho=x.copy();dlog=np.ones_like(x)
        for i in range(1,n):
            h=np.full(i,B[i-1]-B[i])
            h[-1]=D[i-1]-B[i]
            T=B[i]-D[i]
            arg=logrho-np.sum(h[:,None]*y[:i],axis=0)
            y[i]=lambertw(s[i]*T*np.exp(arg)).real/T
            logrho=arg-T*y[i]
            dlog=(dlog-np.sum(h[:,None]*ya[:i],axis=0))/(1+T*y[i])
            ya[i]=y[i]*dlog
        beta=y.sum(0);bp=ya.sum(0)
        P=y/beta
        Z=softmax(np.log(w[:,None])-k[:,None]*beta,axis=0)
        mu=np.sum(Z*k[:,None],axis=0)
        phi=-(B[:,None]*(np.cumsum(P,0)-P)+D[:,None]*P+(np.cumsum((B[:,None]*P)[::-1],0)[::-1]-B[:,None]*P))
        E=mu+.5*np.sum(phi*P,axis=0)
        de=np.sum(phi*(ya-P*bp),axis=0)/beta-bp*np.sum(Z*(k[:,None]-mu)**2,axis=0)
        return E,de,beta
    E,de,be=profile(x)
    assert np.all(np.isfinite(de))
    minima=np.where((de[1:]>0)&(de[:-1]<=0))[0]
    roots=[brentq(lambda t:profile(np.array([t]))[1][0],x[j],x[j+1]) for j in minima]
    return dict(nr=n,nv=v,V=V,detected_minima=len(roots),first_a=roots[0] if roots else '',max_dE=de.max()),[dict(nr=n,nv=v,V=V,a=j,E=h,beta=t,dE=g) for j,h,t,g in zip(x,E,be,de)]

def check(G,o,c,d,tag,E,allow_boundary=False):
    e,w=levels(c,d)
    p=G.masses(o)
    active=tag=='A'
    h=o.h if active else M(0)
    z=o.zeta if active else logit(p[0])
    Q=[1/(1+m.exp(-z-h/t)) for t in e]
    P=[sum(p[i*G.v:(i+1)*G.v]) for i in range(G.n)]
    phi=list(G.W*m.matrix(P))
    H=sum(x*G.k[i%G.v] for i,x in enumerate(p))+m.fdot(P,phi)/2
    err=max(abs(sum(p)-1),abs(E-H),abs(m.fdot(Q,w)-p[0]))
    if active:err=max(err,abs(sum(y*wi/t for y,wi,t in zip(Q,w,e))-G.S))
    vol=[s*u for s in G.s for u in G.w]
    cost=M(0);slack=M(1)
    for i,t in enumerate(p):
        D=m.log(t/vol[i])+o.alpha+o.beta*(G.k[i%G.v]+phi[i//G.v])
        if i==0:D+=z-logit(p[0])
        err=max(err,abs(D))
        q=Q if i==0 else [t*(1-y)/(1-p[0]) for y in Q]
        err=max(err,abs(m.fdot(q,w)-t))
        empty=1-sum(y*wi/ei for y,wi,ei in zip(q,w,e))/vol[i]
        if i>0 or not active:slack=min(slack,empty)
        else:err=max(err,abs(empty))
        cost+=sum(wi*y*m.log(y/vol[i]) for y,wi in zip(q,w))
    error=abs(cost-o.cost-getattr(o,'corr',0))
    ev=G.spectrum(o)
    assert (allow_boundary or (ev[0]<0)==(tag=="S")) and ev[1]>0 and slack>0 and min(p)>0
    assert err<M('1e-32') and error<M('1e-32')
    return dict(branch=tag,a=o.a,b=o.b,z=z,h=h,alpha=o.alpha,beta=o.beta,u=o.u,
        cost=cost,residual=err,cost_error=error,free_slack=slack,ev1=ev[0],ev2=ev[1],
        negative=int(sum(ev<0)),min_p=min(p))

def trial(x):
    n,v,V,a0,dps=x
    m.dps=dps
    G=Grid(n,v,V)
    F=G.fold(a0)
    ev=G.spectrum(F)
    u=np.array(G.masses(F),float)/G.vol
    sec=np.argsort(-u)[1]
    meta=dict(nr=n,nv=v,V=V)
    fold=dict(**meta,a=F.a,beta=F.beta,E=F.E,u=F.u,L=F.L,B3=F.B3,xp=F.xp,
              Epp=F.Epp,second_i=sec//v+1,second_j=sec%v+1,second_u=u[sec],
              sep=1-u[sec]/u[0],ev0=ev[0],ev1=ev[1],dE=F.dE[0],mass=F.p)
    assert abs(ev[0])<1e-10 and ev[1]>0 and sec>0
    rows=[];st=[];sh=[];failed=[]
    design=[(k,F.u*(1+M('.01')/2**k)) for k in range(10)]
    if n==24 and v in (8,12,16) and V==1.5:design.append((-1,M(1740)))
    for k,c in design:
        delta=c-F.u
        sub=dict(**meta,k=k,c=c,delta=delta,eps=delta/F.u)
        try:
            assert delta>0
            tc=G.bg_at(delta).E-F.E
            data=[]
            for frac in (M('.25'),M('.60')):
                d=c*frac
                f,s,o,res,seed=G.pair(c,d,None)
                data.append((frac,f,s,o,seed))
            mid=(data[0][1].E+data[1][1].E)/2
            tdiff=data[0][1].E-data[1][1].E
            assert tdiff<0
            cur=[];local=[]
            for frac,f,s,o,seed in data:
                d=c*frac
                t=f.E-F.E
                comp=dict(**sub,frac=frac,d=d,tc=tc,tM=t,ratio=t/tc,gap=(o.u-f.u)/delta,
                     barrier=(s.cost-f.cost)/delta**3,limit=-F.B3/12,
                     shift=tdiff/delta**3,window=-tdiff,mid=mid)
                for mode in (['cross','mid'] if k in (-1,0,4,9) else ['cross']):
                    if mode=='mid':f,s,o,res,_=G.pair(c,d,mid,seed)
                    E=mid if mode=='mid' else f.E
                    triplet=[check(G,b,c,d,tag,E) for b,tag in zip((f,s,o),'FSA')]
                    gap=triplet[2]['cost']-triplet[0]['cost']
                    assert triplet[1]['cost']>max(triplet[0]['cost'],triplet[2]['cost'])
                    if mode=='cross':
                        assert abs(gap)<M('1e-32')
                        comp.update(cost_residual=gap,barrier_abs=triplet[1]['cost']-triplet[0]['cost'])
                    else:
                        assert (gap>0)==(frac<M('.5'))
                    comp[mode+'_difference']=gap
                    local.extend([dict(**sub,frac=frac,mode=mode,E=E,**r) for r in triplet])
                comp.setdefault('mid_difference','')
                cur.append(comp)
            st+=local;rows+=cur
        except Exception as e:
            failed.append(dict(**sub,error=repr(e)))
    return fold,rows,st,failed

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--dps',type=int,default=50)
    p.add_argument('--jobs',type=int,default=6)
    args=p.parse_args()
    OUT=Path('results'+str(args.dps));OUT.mkdir(exist_ok=True)
    primary=[(n,v,1.5) for n in (24,32) for v in (4,8)]+[(24,12,1.5),(24,16,1.5),(24,4,2.),(24,4,3.),(16,4,3.)]
    grids=sorted(set(primary+[(n,4,V) for n in (4,8,12,16,20,24,32) for V in (1.5,2.,3.)]))
    scan=[];profiles=[];params=[]
    for g in grids:
        r,T=scout(*g);scan.append(r)
        if g[2]==1.5 and g[1]==4:profiles+=T
        if g in primary:
            params.append((*g,r['first_a'],args.dps))
    save('scan',scan);save('profiles',profiles)
    tables=[[],[],[],[]]
    with ProcessPoolExecutor(args.jobs) as pool:
        for fold,cc,ss,fail in pool.map(trial,params):
            print(fold['nr'],fold['nv'],fold['V'],float(fold['u']),len(cc),len(ss),[(x['k'],x['error']) for x in fail],flush=True)
            for t,items in zip(tables,[[fold],cc,ss,fail]):t+=items
            for name,items in zip(['folds','comparisons','states','failures'],tables):
                if items:save(name,items)
