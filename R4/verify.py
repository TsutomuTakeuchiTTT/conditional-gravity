"""Check the field by Newton's integral and the R3 slopes by a variance integral."""
import os
for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[name]='1'
from pathlib import Path
import csv
import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.special import roots_legendre
D=Path('results');D3=Path('../R3/results')
def read(f):
    with open(f) as s:return list(csv.DictReader(s))
def save(name,records):
    with open(D/name,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
def sph(v):
    v={a:float(b) for a,b in v.items()}
    A,B,d,psi=(v[a] for a in ['A','B','d','psi'])
    r,y,m,_=np.loadtxt(D/f'profile_{A:g}_{int(d)}.csv',delimiter=',',skiprows=1).T
    # Reintegrate over the tabulated radii, independently of the ODE mesh.
    ip=CubicHermiteSpline(r,y,-m/(r*r*psi))
    a,w=roots_legendre(6)
    x=(r[1:,None]+r[:-1,None]+a*np.diff(r)[:,None])/2
    Y=ip(x).clip(0).ravel()
    b,h=roots_legendre(36);b=(1+b)/2
    z=np.sqrt(np.maximum(0,1-(1-A/B)/Y))[:,None]
    t=np.c_[z*b,z+(1-z)*b];wt=1.5*t*t*np.c_[z*h,(1-z)*h]
    p=np.exp([v['z0'],v['z1'],0]);p/=sum(p)
    e=1720+np.array([-d,0,d])
    theta=A-B*(1-Y[:,None]*(1-t*t))
    q=np.exp(theta[:,:,None])*p
    ix=theta>0;raw=q[ix]
    lo=np.zeros(len(raw));hi=theta[ix]*max(e)
    for _ in range(54):
        H=(lo+hi)/2
        occ=raw*np.exp(-H[:,None]/e)
        high=occ.sum(1)>1
        lo=np.where(high,H,lo);hi=np.where(high,hi,H)
    q[ix]=occ
    occ3=np.einsum('ij,ijh->ih',wt,q)
    vol=16*np.pi**2/3*(2*psi*Y)**1.5/v['vol']
    mass=(vol*(occ3@e)).reshape(x.shape)*x*x*np.diff(r)[:,None]*w/2
    M=np.r_[0,mass.sum(1).cumsum()]
    outer=np.r_[(mass/x).sum(1)[::-1].cumsum()[::-1],0]
    errM=max(abs(m-M));errP=max(abs(1+psi*y-M/r-outer))
    assert max(errM,errP)<1e-5
    return dict(A=A,d=d,mass_error=errM,potential_error=errP,net_mass=M[-1])
def product():
    rows=[]
    for v in read(D3/'response.csv'):
        n,j,d,i=(int(v[a]) for a in ['n','v','d','root'])
        x=np.load(D3/f'dual_{n}_{j}_{d}.npz')['test_'+str(i)]
        e=1720+np.array([-d,0,d])
        R=np.arange(n+1)/n;s=np.diff(R**3);t=np.arange(j+1)/j
        K=.675*np.diff(t**5)/np.diff(t**3)
        base=np.exp(x[:n,None]-x[-1]*K)
        S=s[:,None]*np.diff(t**3)
        l=np.array([1,2,1])*np.exp(x[n:-1])/(4*1720)
        idx=base*sum(l)>1
        b=base[idx];lo=np.zeros(len(b));hi=np.log(b*sum(l))*max(e)
        for _ in range(54):
            h=(lo+hi)/2
            q=b[:,None]*l*np.exp(-h[:,None]/e)
            over=q.sum(1)>1
            lo=np.where(over,h,lo);hi=np.where(over,hi,h)
        mass=base*(l@e);mass[idx]=q@e
        kin=(S*mass).sum(0)@K
        W=-((S*mass).sum(1)@x[:n])/(2*x[-1])
        assert abs(kin+W+.594)<1e-10
        T=S*base;free=T[~idx].sum()
        nodes,w=roots_legendre(32)
        val=0
        for a,u in zip(nodes,w):
            level=1720+d*a
            prob=T[idx]*np.exp(-h/level)
            prob/=free+prob.sum()
            variance=prob@(h*h)-(prob@h)**2
            val-=d*u*variance/(4*1720*level**3)
        err=abs(val-float(v['derivative']))
        assert err<1e-16
        rows.append(dict(n=n,j=j,d=d,i=i,slope=val,err=err,K=kin,W=W,virial=2*kin+W))
    return rows
if __name__=='__main__':
    t=[sph(v) for v in read(D/'spheres.csv')]
    save('field.csv',t);print(t,flush=True)
    p=product();save('product.csv',p)
    print('variance',max(r['err'] for r in p),'virial',min(r['virial'] for r in p),max(r['virial'] for r in p))
