"""Conditional spherical stationary profiles on an invariant energy support."""
import numpy as np
from scipy.special import softmax,roots_legendre
from scipy.integrate import solve_ivp
from scipy.optimize import root,brentq
from scipy.interpolate import CubicSpline
from functools import lru_cache
import csv
from pathlib import Path
OUT=Path('results')
OUT.mkdir(exist_ok=True)
c=1720.
gamma=np.array([1.,2.,1.])/(4*c)
@lru_cache(None)
def quad(n):
    x,w=roots_legendre(n)
    return (x+1)/2,w/2
def table(theta,p,e):
    # Local volume fractions and multiplier.
    q=np.exp(theta[...,None])*p
    H=np.zeros_like(theta)
    sel=theta>0
    if sel.any():
        v=c/e
        raw=q[sel];h=theta[sel]/(v@p)
        for j in range(14):
            b=raw*np.exp(-h[:,None]*v)
            t=b.sum(1)
            dh=np.log(t)*t/(b@v)
            h+=dh
            if np.max(abs(dh))<1.e-14:break
        H[sel]=h;q[sel]=raw*np.exp(-h[:,None]*v)
    return q,H
def moments(y,A,B,p,e,k):
    # t = v / sqrt(2 Psi). Split the speed integral exactly at contact.
    y=np.atleast_1d(y)
    z,w=quad(k)
    h=np.sqrt(np.clip(1-(1-A/B)/np.maximum(y,1e-30),0,1))[:,None]
    t=np.hstack((h*z,h+(1-h)*z));wt=np.hstack((h*w,(1-h)*w))*3*t*t
    theta=A-B*(1-y[:,None]*(1-t*t))
    q,H=table(theta,p,e);u=q@e
    return np.column_stack((np.einsum('ij,ija->ia',wt,q),np.sum(wt*u*t*t,1),h[:,0]**3,np.sum(wt*u*(theta>0),1)))
def profile(z,A,d,N=320,k=20,nr=96,tol=2e-10,detail=False):
    p=softmax(np.r_[z[:2],0.]);e=c+np.array([-d,0.,d])
    B=z[2];yc=1-A/B
    assert B>max(A,0)
    mesh=np.linspace(0,1,N+1)
    if A>0:mesh=np.r_[yc*mesh, yc+(1-yc)*mesh[1:]**2]
    dens=moments(mesh,A,B,p,e,k)[:,:3]@e/c
    tab=CubicSpline(mesh,dens)
    def field(x,Y):
        y,m=Y
        return [-m/x**2,x*x*max(y,0.)**1.5*tab(max(y,0.))]
    def edge(x,Y):return Y[0]
    edge.terminal=True
    x0=1e-6
    sol=solve_ivp(field,(x0,2e5),[1-dens[-1]*x0*x0/6,dens[-1]*x0**3/3],
        method='DOP853',rtol=tol,atol=tol*.002,events=edge,dense_output=True)
    if not len(sol.t_events[0]):raise ArithmeticError(z)
    X=sol.t[-1];m0=sol.y[1,-1];psi=X/m0
    xc=brentq(lambda x:sol.sol(x)[0]-yc,x0,X) if A>0 else 0.
    # Split radial integral at contact. Cosine mapping regularizes endpoints.
    bdy=np.unique(np.r_[0.,xc,X])
    a,w=quad(nr)
    x=(bdy[:-1,None]+np.diff(bdy)[:,None]*(1-np.cos(np.pi*a))/2).ravel()
    dx=(np.diff(bdy)[:,None]*(np.pi/2)*np.sin(np.pi*a)*w).ravel()
    y,m=sol.sol(x); y=np.maximum(y,0.)
    R=moments(y,A,B,p,e,k)
    measure=dx*x*x*y**1.5;I=measure.sum();weights=measure/I
    occ=weights@R[:,:3]
    if not detail:return np.log(occ/gamma)
    u=R[:,:3]@e
    kin=psi*weights@(y*R[:,3]);W=.5*weights@(u*(-1-psi*y))
    P=16*np.pi**2/3*(2*psi)**1.5*I/X**3
    q,H=table(np.array([A],float),p,e)
    r=np.linspace(0,1,1001);r[0]=x0/X
    yy,mm=sol.sol(X*r)
    rho=moments(np.maximum(yy,0.),A,B,p,e,k)[:,:3]@e*np.maximum(yy,0.)**1.5*X**3/(4*np.pi*I)
    beta=B/psi
    row=dict(A=A,d=d,z0=z[0],z1=z[1],B=B,beta=beta,X=X,psi=psi,vol=P,edge_u=(p@e)*np.exp(A-B),
        peak=q[0]@e,filled_radius=xc/X,fvol=weights@R[:,4],fmass=weights@R[:,5],kin=kin,W=W,
        energy=kin+W,virial=abs(2*kin+W),levels=max(abs(occ/gamma-1)),poisson=abs(m0*c/I-1))
    return row,np.c_[r,yy,mm/m0,rho]
def find(A,d,init,**kw):
    z=root(lambda z:profile(z,A,d,**kw),init,tol=2e-11)
    assert max(abs(z.fun))<1e-8,z
    return profile(z.x,A,d,detail=True,**kw),z.x
def compute(pair):
    A,d=pair
    init=[0.,np.log(2.),8.45+A]
    (a,_),z=find(A,d,init)
    (b,t),z=find(A,d,z,N=1280,k=40,nr=192,tol=2.e-12)
    for key in ['beta','psi','energy','fmass','peak','filled_radius','vol']:
        b['change_'+key]=abs(b[key]-a[key])
    np.savetxt(OUT/f"profile_{A:g}_{d}.csv",t,header="radius,y,mass,rho",delimiter=",",comments="")
    assert max(b['poisson'],b['virial'],b['levels'])<2e-8
    return b
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(4) as pool:
        rows=list(pool.map(compute,[(A,d) for A in (-.5,1.5) for d in [430,1032]]))
    with (OUT/'spheres.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
    for r in rows:print(r)
