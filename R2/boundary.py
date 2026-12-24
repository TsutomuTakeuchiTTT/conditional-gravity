"""Locate a stability boundary without seeding at a target filling threshold."""
from experiment import *
def trace(arg):
    n,v,r0,dps=arg
    m.dps=dps
    frac=M(r0)
    G=Grid(n,v,1.5)
    F=G.fold(6.98 if n==24 else 7.08)
    c=F.u*(1+M('.01')/(16 if v<=16 else 64))
    f,s,a,res,x=G.pair(c,c*frac,None)
    x=x[:4];H=-a.h/c
    t=[1-frac,M(1),1+frac]
    w=[t[0]/4,M('.5'),t[2]/4]
    records=[]
    def step(H,x):
        def ev(y,output=False):
            f=G.state(y[0]);a=G.state(y[1],y[2]);z=y[3];p=a.p
            Q=[1/(1+m.exp(-z+H/u)) for u in t]
            ia,ib,ic=[sum(wi*q*(1-q)/u**j for u,wi,q in zip(t,w,Q)) for j in range(3)]
            c=sum(wi*q/u for wi,q,u in zip(w,Q,t))/G.S
            corr=z*p-H*c*G.S+sum(wi*m.log(1-q) for wi,q in zip(w,Q))-p*m.log(p)-(1-p)*m.log(1-p)
            R=[f.E-a.E,a.eta-z+logit(p),m.fdot(Q,w)-p,a.cost+corr-f.cost]
            J=m.zeros(4);J[0,0]=f.dE[0];J[1,3]=-1;J[2,3]=ia
            for j in range(2):
                J[0,1+j]=-a.dE[j]
                J[1,1+j]=a.de[j]+a.dp[j]/(p*(1-p))
                J[2,1+j]=-a.dp[j]
                J[3,1+j]=-a.beta*a.dE[j]-R[1]*a.dp[j]
            J[3,0]=f.beta*f.dE[0];J[3,3]=-R[2]-H*ib
            if output:
                a.zeta=z;a.h=-H*c;a.corr=corr;a.curv=ic/(ia*ic-ib**2)-1/(p*(1-p))
                det=a.dE[0]*(a.de[1]-a.curv*a.dp[1])-a.dE[1]*(a.de[0]-a.curv*a.dp[0])
                dy=m.lu_solve(J,m.matrix([0,0,ib,-H*ic]))
                dc=(ib*dy[3]-ic)/G.S
                return f,a,c,det,dc
            return m.matrix(R),J
        y=newton(ev,x)
        f,a,c,det,dc=ev(y,True)
        ss=G.bg_at((c-F.u)/2,energy=f.E)
        assert f.u<F.u<ss.u<c<a.u
        st=[check(G,o,c,c*frac,tag,f.E) for tag,o in zip('FS',[f,ss])]
        evs=G.spectrum(a)
        st.append(check(G,a,c,c*frac,'A',f.E,allow_boundary=True))
        assert evs[1]>0 and st[1]['cost']>max(st[0]['cost'],st[2]['cost'])
        records.append(dict(nr=n,nv=v,V=1.5,frac=frac,H=H,c=c,eps=c/F.u-1,
                       E=f.E,aF=f.a,aS=ss.a,aA=a.a,bA=a.b,z=a.zeta,h=a.h,det=det,dc=dc,evF=st[0]['ev1'],evS=st[1]['ev1'],evA=evs[0],evA2=evs[1],
                       residual=max(o['residual'] for o in st),cost_diff=st[2]['cost']-st[0]['cost'],slack=st[2]['free_slack']))
        return y,det
    x,det=step(H,x)
    assert records[0]['evA']>0 and records[0]['dc']>0
    for i in range(80):
        old=H;H*=M('1.45')
        x,d=step(H,x)
        if d*det<0:break
    else:raise ValueError('No boundary')
    assert records[-1]['evA']<0 and records[-1]['dc']<0
    lo,hi=old,H
    for i in range(16):
        mid=(lo+hi)/2
        x,d=step(mid,x)
        if d*det>0:lo=mid
        else:hi=mid
    xa,da=step(lo,x);xb,db=step(hi,x)
    assert records[-2]['evA']>0>records[-1]['evA'] and records[-2]['dc']>0>records[-1]['dc']
    for i in range(4):
        H=hi-db*(hi-lo)/(db-da)
        x,dd=step(H,xb)
        lo,da,hi,db,xb=hi,db,H,dd,x
        if abs(dd)<M('1e-26'):break
    assert abs(records[-1]['dc'])<M('1e-15') and abs(records[-1]['evA'])<1e-12
    return records

if __name__=='__main__':
    import experiment
    p=argparse.ArgumentParser();p.add_argument('--jobs',type=int,default=4);p.add_argument('--dps',type=int,default=50)
    p.add_argument('--extension',action='store_true')
    p.add_argument('--radial32',action='store_true')
    args=p.parse_args()
    prefix='nr32_' if args.radial32 else ('extra_' if args.extension else '')
    experiment.OUT=Path('results'+str(args.dps));experiment.OUT.mkdir(exist_ok=True)
    rows=[];limits=[]
    with ProcessPoolExecutor(args.jobs) as pool:
        tasks=[(32 if args.radial32 else 24,v,r,args.dps) for v in ((8,) if args.radial32 else ((20,24) if args.extension else (4,8,12,16))) for r in ('.25','.6')]
        runs=[pool.submit(trace,t) for t in tasks]
        for task,job in zip(tasks,runs):
            try:group=job.result()
            except Exception:
                import traceback
                traceback.print_exc()
                print(task,'failed',flush=True)
                continue
            rows+=group;limits.append(group[-1])
            print(task,len(group),float(group[-1]['eps']),float(group[-1]['c']),flush=True)
            save(prefix+'traces',rows);save(prefix+'limits',limits)
    assert len(limits)==len(tasks)
