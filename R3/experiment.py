"""Main phase-space refinement. Physical parameters unchanged on both sequences."""
from paths import *
BASE=-0.6566682385727756
TARGETS={'R2':BASE,'low':-.620,'fixed':-.600,'test':-.594}
GRIDS=[(n,n//3) for n in (24,48,96,192,384,768,1536)]+[(n,n//2) for n in (128,256,512,1024)]
def run(arg):
    n,v,d=arg;meta=dict(n=n,v=v,d=d)
    key='%d_%d_%d'%arg
    G=Grid(n,v,1720,d)
    th=np.unique(np.round(np.r_[np.arange(-1.8,2.61,.02),np.arange(-.025,.931,.001) if n<=48 else [0],np.arange(-.003,.012,.0001) if n==24 else [0]],8))
    T=Track(G,th)
    save('curve_'+key,T.path)
    ex=T.extrema()
    save('extrema_'+key,[dict(**meta,**r) for r in ex])
    out=[];sol={}
    def record(x,tag,j,erg):
        r=G.diagnostics(x);s=tag+'_'+str(j)
        assert abs(r['E']-erg)<5e-11 and r['err']<5e-10 and r['edge']<0
        assert r['ev2']>0 and abs(r['ev'])>1e-8
        assert abs(G.cost(x)-r['cost'])<1e-10
        out.append(dict(**meta,tag=tag,root=j,target=erg,**r));sol[s]=x
    # First and second contact; for the second, use the largest unpenalized discriminant outside cell 11.
    def contact2(t):
        x=T.at(t)[0]
        return t-max(0.,min(x[0]-x[1],x[-1]*(G.K[1]-G.K[0])))
    t2=brentq(contact2,0,.5,xtol=1e-14)
    event=[]
    for tag,t in [('first',0.),('second',t2)]:
        x,e=T.at(t)
        event.append(dict(**meta,tag=tag,theta=t,E=e,beta=x[-1],radial=x[0]-x[1],velocity=x[-1]*(G.K[1]-G.K[0])))
    save('contacts_'+key,event)
    for tag,E in TARGETS.items():
        rr=T.roots(E)
        assert rr
        for j,x in enumerate(rr):record(x,tag,j,E)
    if n>=96:
        E,rr=T.equal(ex[0]['E'],ex[-1]['E'])
        for j,x in enumerate(rr):record(x,'equal',j,E)
        assert abs(out[-1]['cost']-out[-3]['cost'])<2e-12
    else:
        # The coarse curves can have additional pairs of extrema. Isolate the crossing of the outer two minima.
        lo,hi=((-0.65666829,-0.65666809) if n==24 else (-.6193,-.6166))
        if n==48:
            E,rr=T.equal(lo,hi)
            for j,x in enumerate(rr):record(x,'equal',j,E)
    save('states_'+key,out)
    np.savez_compressed(OUT/('dual_'+key+'.npz'),**sol)
    print(key,len(out),[(r['tag'],round(r['E'],9),r['count'],r['negative']) for r in out],flush=True)
    return len(out)
if __name__=='__main__':
    import argparse,traceback
    p=argparse.ArgumentParser()
    p.add_argument('--jobs',type=int,default=4)
    p.add_argument('--only',nargs='*',type=int)
    args=p.parse_args()
    tasks=[(n,v,d) for n,v in GRIDS for d in (430,1032) if not args.only or n in args.only]
    with ProcessPoolExecutor(args.jobs) as pool:
        runs=[pool.submit(run,t) for t in tasks]
        for t,job in zip(tasks,runs):
            try:job.result()
            except Exception:
                print('FAILED',t,flush=True);traceback.print_exc()
        assert all(job.exception() is None for job in runs)
