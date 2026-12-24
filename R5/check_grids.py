"""Independent checks of the R4 dual data, including the constrained index.
No solver code from R0--R4 is used. Arrays are evaluated from volume probabilities.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import csv
import numpy as np
from scipy.sparse.linalg import LinearOperator,eigs
from scipy.special import roots_legendre
R=Path('../R4/results')
def read(f):
    with open(f) as stream:return list(csv.DictReader(stream))
@lru_cache(None)
def make(n,j):
    q,w=roots_legendre(5)
    r=(np.arange(n)[:,None]+(1+q)/2)/n
    dr=w/(2*n);s=(3*r*r)@dr
    V=1.5;v=(np.arange(j)[:,None]+(1+q)/2)*V/j
    dv=w*V/(2*j)
    t=(3*v*v)@dv/V**3
    K=(1.5*v**4)@dv/(V**3*t)
    outer=3*(r@dr)/s
    # Use the inner integral from shell start up to r for the diagonal.
    diag=(6*r*(r**3-(np.arange(n)/n)[:,None]**3))@dr/s**2
    def G(a):
        return (outer*np.r_[0,np.cumsum(a[:-1])]+np.r_[np.cumsum((a[1:]*outer[1:])[::-1])[::-1],0]+diag*a)
    return np.outer(s,t),K,G
def verify(r,x):
    n,j,d=int(r['n']),int(r['v']),float(r['d'])
    c=1720.;gam=np.array([.25,.5,.25])/c
    e=np.array([c-d,c,c+d]);w=e*gam
    S,K,G=make(n,j)
    beta=x[-1]
    l=x[n:-1];raw=np.exp(x[:n,None]-beta*K)
    a=np.exp(l)*gam;load=raw*sum(a)
    mask=load>1
    assert mask.sum()==int(r['count'])
    ii,jj=np.nonzero(mask)
    # Solve in y=exp(-zeta / max(e)).
    q0=raw[mask,None]*a
    lo=np.zeros(len(ii));hi=np.ones_like(lo)
    for _ in range(52):
        t=(lo+hi)/2
        q=q0*t[:,None]**(max(e)/e)
        over=q.sum(1)>1
        lo=np.where(over,lo,t);hi=np.where(over,t,hi)
    z=-max(e)*np.log(t)
    errcap=np.max(abs(q.sum(1)-1),initial=0.)
    free=S*raw;free[mask]=0
    dens=np.zeros(S.shape)
    dens[mask]=q@e
    mass=free*(a@e)+S*dens
    P=mass.sum(1);phi=-G(P);en=phi[:,None]+K
    E=.5*phi@P+K@mass.sum(0)
    m=(S[mask,None]*q)*e
    fr=a*e
    Z=fr*free.sum()+m.sum(0)
    C=(fr@l)*free.sum()+(fr.sum()*(free*np.log(raw)).sum())+(m*np.log(q/gam)).sum()
    err=max(np.max(abs(Z/w-1)),abs(P.sum()-1),np.max(abs(x[:n]+beta*phi)),errcap)
    assert abs(E+.594)<1e-10 and err<2e-10 and abs(C-float(r['cost']))<1e-10
    # Build the four global constraint columns after eliminating the local normal.
    # Projected scalar mass response in each cell, preserving the local volume.
    u=m/e
    D=u/(u@(1/e))[:,None]**.5 if len(ii) else u
    dm=m-D*D.sum(1)[:,None]
    proj=mass.copy();proj[mask]=dm.sum(1)
    col=free.sum(1)[:,None]*fr
    np.add.at(col,ii,dm)
    B=np.c_[col,(proj*en).sum(1)]
    gram=np.zeros((4,4));gram[:3,:3]=np.diag(Z)-D.T@D
    gram[3,:3]=gram[:3,3]=col.T@phi+fr*(K@free.sum(0))+dm.T@K[jj]
    gram[3,3]=(proj*en**2).sum()
    A=proj.sum(1)
    Y=np.linalg.solve(gram,B.T)
    # Nonzero eigenvalues via reversing the rectangular product. No dense
    # gravitational matrix, Cholesky transform or dense Hessian diagonalization.
    op=LinearOperator((n,n),matvec=lambda v:beta*G(A*v-B@(Y@v)),dtype=float)
    lam=eigs(op,k=3,which='LR',v0=np.linspace(1,2,n),tol=1e-12,return_eigenvectors=False)
    ev=np.sort(1-lam.real)
    ds=max(abs(ev[:2]-[float(r['ev']),float(r['ev2'])]))
    assert max(abs(lam.imag))<1e-9 and ds<1e-8 and (ev<0).sum()==int(r['negative'])
    # Integrate over log-level, including all inactive cells as a zero atom.
    xg,wg=roots_legendre(40);delta=np.log(e[2]/e[0])/2
    slope=0.;F=free.sum();h=S[mask]*raw[mask]
    for t,u in zip(xg,wg):
        trial=e[0]*np.exp((1+t)*delta)
        zt=z/trial;dens=h*np.exp(-zt);norm=F+sum_float(dens)
        avg=dens@zt/norm
        var=(F*avg**2+dens@((zt-avg)**2))/norm
        slope-=u*delta*var/(4*c)
    assert abs(slope-float(r['slope']))<1e-14
    # Broaden to d'=1204 with a channel, preserving mass within each cell.
    w2=gam*(c+np.array([-1204.,0.,1204.]))
    T=(d/1204)*np.eye(3)+(1-d/1204)*np.tile(c*gam,(3,1))
    channel=T*(w2/gam)[None,:]/e[:,None]
    mass2=m@channel;fr2=fr@channel
    assert np.max(abs(channel.sum(1)-1))<1e-14 and max(abs(Z@channel/w2-1))<2e-10
    assert np.max(abs(mass2.sum(1)-m.sum(1)),initial=0)<1e-12 and abs(sum(fr)-sum(fr2))<1e-12
    drop=(fr@np.log(fr/w)-fr2@np.log(fr2/w2))*F
    drop+=(m*np.log(q/gam)).sum()-(mass2*np.log((q@T)/gam)).sum()
    assert (drop>0 if len(ii) else abs(drop)<1e-12)
    return dict(n=n,v=j,d=d,root=r['root'],energy_error=abs(E+.594),constraint_error=err,
        cost_error=abs(C-float(r['cost'])),cost=C,ev1=ev[0],ev2=ev[1],spectrum_error=ds,
        width_derivative=slope,slope_error=abs(slope-float(r['slope'])),trial_cost_decrease=drop)
sum_float=np.sum
def audit(n):
    out=[]
    with np.load(R/f'width_{n}.npz') as vals:
        for name,k in [('match','triplet'),('width','track')]:
            for r,x in zip(read(R/f'{name}_{n}.csv'),vals[k],strict=True):out.append(verify(r,x))
    assert abs(out[2]['cost']-out[0]['cost'])<1e-11 and out[1]['cost']>out[0]['cost']
    assert np.all(np.diff([r['cost'] for r in out[3:]])<0)
    print(n,len(out),flush=True)
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:out=sum(pool.map(audit,[384,768,1024,1536]),[])
    with open('results/grids_check.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
    for k in out[0]:
        if 'error' in k:print(k,max(r[k] for r in out))
