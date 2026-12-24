"""Direct check from saved multipliers. No use of the optimizer or its projections."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np
from scipy.linalg import null_space,eigvalsh
import csv
p=Path('results')
def rows(f):
    with open(f) as fi:return list(csv.DictReader(fi))
def verify(n,v,d,tag,r,x,W):
    a=np.arange(1,n+1,dtype=float);b=np.arange(1,v+1,dtype=float)
    s=(a**3-(a-1)**3)/n**3;t=(b**3-(b-1)**3)/v**3
    K=.675*(b**5-(b-1)**5)/(v**5*t)
    c=1720.;gam=np.array([1,2,1])/(4*c);e=c+np.array([-d,0,d]);w=e*gam
    g=x[:n];l=x[n:-1];beta=x[-1]
    free=np.exp(g[:,None]-beta*K)
    L=np.exp(l)*gam
    load=free*sum(L);active=load>1
    i,j=np.where(active)
    lo=np.zeros(len(i));hi=np.log(load[i,j])*max(e)/c+1e-12
    for _ in range(51):
        h=(lo+hi)/2
        high=free[i,j]*(np.exp(-h[:,None]*(c/e))@L)>1
        lo=np.where(high,h,lo);hi=np.where(high,hi,h)
    q=free[:,:,None]*L
    q[i,j]*=np.exp(-h[:,None]*(c/e))
    S=np.outer(s,t);m=S[:,:,None]*q*e
    P=m.sum(axis=2);rho=P.sum(1);phi=W@rho;Kin=P.sum(0)@K
    E=Kin+rho@phi/2
    C=np.sum(m*np.log(q/gam))
    Cd=l@w-beta*(Kin+rho@phi)-c*S[i,j]@h
    err=max(np.max(abs(q.sum(2)[active]-1),initial=0),np.max(abs(g+beta*phi)),abs(P.sum()-1),
            np.max(abs(m.sum(1).sum(0)/w-1)),abs((S*(1-q.sum(2))).sum()-(1-1/c)))
    assert np.min(q)>0 and np.max(q.sum(2)[~active])<1 and min(h,default=1)>0
    assert len(i)==int(r['count']) and abs(S[active].sum()-float(r['volume']))<1e-14
    assert abs(P[active].sum()-float(r['mass']))<1e-13
    eu=abs(E-float(r['target']));dc=abs(C-float(r['cost']));de=abs(C-Cd)
    assert err<1e-10 and eu<1e-11 and max(dc,de)<1e-11
    assert float(r['ev2'])>0 and int(r['negative'])==int(float(r['ev'])<0)
    dev=dg=du=''
    if n==24:
        sq=np.sqrt(m)
        mat=np.zeros((4+len(i),n,v,3));mat[:3]=sq*np.eye(3)[:,None,None,:]
        mat[3]=sq*(phi[:,None]+K)[:,:,None]
        mat[4+np.arange(len(i)),i,j]=sq[i,j]*(c/e)
        N=null_space(mat.reshape(len(mat),-1))
        X=(sq[:,:,:,None]*N.reshape(n,v,3,-1)).sum((1,2))
        lam=1+eigvalsh(beta*X.T@W@X,subset_by_index=[0,1])
        dev=np.max(abs(lam-np.array([float(r['ev']),float(r['ev2'])])))
        assert dev<1e-11
        if tag=='R2' and int(r['root'])<3:
            ref=[z for z in rows('../R2/results75/common_states.csv') if z['nv']=='8' and z['mode']=='mid' and float(z['frac'])==d/c][int(r['root'])]
            dg=abs(float(ref['cost'])-C);du=abs(float(ref['u'])-P[0,0]/S[0,0])
            assert dg<1e-12 and du<1e-5
    return dict(n=n,v=v,d=d,tag=tag,root=r['root'],constraints=err,energy=eu,stored_cost=dc,dual_cost=de,
                direct_spectrum=dev,R2_cost=dg,R2_density=du)
def check():
    records=[];comparisons=[]
    for kind,name in [('states','dual'),('near','extra')]:
        for f in sorted(p.glob(kind+'_*.csv')):
            key=f.stem.split('_',1)[1];n,v,d=map(int,key.split('_'))
            z=np.load(p/(name+'_'+key+'.npz'))
            # Polynomial antiderivatives in integer shell indices.
            B=[];D=[]
            for b in range(1,n+1):
                a=b-1;vol=b**3-a**3
                B.append(3*n*(b*b-a*a)/(2*vol))
                D.append(3*n*(2*(b**5-a**5)-5*a**3*(b*b-a*a))/(5*vol**2))
            W=-np.minimum.outer(B,B);np.fill_diagonal(W,-np.array(D))
            table=rows(f)
            for r in table:
                tag=r['tag'];x=z[tag+'_'+r['root']]
                records.append(verify(n,v,d,tag,r,x,W))
            for tag in dict.fromkeys(r['tag'] for r in table):
                a=[r for r in table if r['tag']==tag]
                assert [int(r['negative']) for r in a]==[j%2 for j in range(len(a))]
                cost=np.array([float(r['cost']) for r in a])
                if len(a)==3:
                    assert cost[1]>max(cost[0],cost[2]) and int(a[0]['count'])==0 and int(a[-1]['count'])>1
                    if tag=='equal':assert abs(cost[2]-cost[0])<2e-12
                    if tag in ['test','left','right'] and n>=384:assert (cost[2]-cost[0])*(700-d)>0
                comparisons.append(dict(n=n,v=v,d=d,tag=tag,E=a[0]['target'],roots=len(a),
                    gap=cost[-1]-cost[0] if len(a)>1 else '',saddle_above_higher=cost[1]-max(cost[0],cost[2]) if len(a)==3 else '',
                    count=a[-1]['count'],volume=a[-1]['volume'],mass=a[-1]['mass']))
    assert len(records)==250
    for file,rr in [('audit',records),('comparisons',comparisons)]:
        with open(p/(file+'.csv'),'w',newline='') as fi:
            wr=csv.DictWriter(fi,fieldnames=list(rr[0]));wr.writeheader();wr.writerows(rr)
    for key in list(records[0])[5:]:print(key,max(r[key] for r in records if r[key]!=''))
    print('Verified',len(records),'records')
if __name__=='__main__':check()
