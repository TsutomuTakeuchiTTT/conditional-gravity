"""Unit-interval boundary value solve. No import or initial profiles from R4."""
import csv
import numpy as np
from scipy.integrate import solve_bvp,cumulative_trapezoid
from scipy.special import roots_legendre
from scipy.optimize import brentq
from pathlib import Path
def gauss(n):
    x,w=roots_legendre(n)
    return (x+1)/2,w/2
c=1720.;volumes=np.array([1,2,1])/(4*c)
def attempt(A,d,order=20,tol=2e-7):
    e=c+np.array([-d,0,d])
    nodes,weights=gauss(order)
    def evaluate(y,p,final=False):
        B,a,b,h=p
        y=np.clip(y,0,1.01)
        rel=np.exp([a,0,b]);rel/=sum(rel)
        # Local occupancy at velocity fraction t. Active and free intervals integrated separately.
        cut=np.sqrt(np.maximum(0.,1-(1-A/B)/np.maximum(y,1e-10)))[:,None]
        t=np.c_[cut*nodes,cut+(1-cut)*nodes]
        w=3*t*t*np.c_[cut*weights,(1-cut)*weights]
        q=np.exp(A-B*(1-y[:,None]*(1-t*t)))[:,:,None]*rel
        idx=np.where(cut[:,0]>0)[0]
        if len(idx):
            r=q[idx,:order,:]
            # Solve for exp(-zeta/c) in (0,1] by Newton iteration.
            k=c/e
            m=(1/r.sum(2))**(1/(rel@k))
            for _ in range(9):
                v=r*m[:,:,None]**k
                ratio=(v.sum(2)-1)/(v@k)
                m*=1-ratio
                if np.max(abs(ratio))<2e-14:break
            assert np.max(abs(v.sum(2)-1))<2e-10
            q[idx,:order,:]=v
        Q=np.einsum('ij,ijk->ki',w,q)
        if final:
            u=q@e
            return Q,np.sum(w*u*t*t,1),np.sum(w*u*u,1),np.sum(w[:,:order]*u[:,:order],1)
        return Q
    def rhs(r,z,p):
        y=z[0].clip(0,1.01)
        mom=evaluate(y,p)
        return np.vstack([z[1],-np.exp(p[3])*y**1.5*(e@mom/c),
                          r*r*y**1.5*(mom/volumes[:,None]-1)])
    def bc(a,b,p):return np.r_[a[0]-1,a[1],a[2:],b[0],b[2:]]
    r=np.linspace(0,1,131)**2
    # Analytic softened logarithmic initial guess. No numerical reference data.
    a=1900.
    y=1-np.log1p(a*r*r)/np.log1p(a)
    dy=-2*a*r/((1+a*r*r)*np.log1p(a))
    seed=np.vstack([y,dy,np.zeros((3,len(y)))])
    init=[8.5+A,-np.log(2),-np.log(2),np.log(35000.)]
    S=np.zeros((5,5));S[1,1]=-2
    ans=solve_bvp(rhs,bc,r,seed,p=init,S=S,tol=tol,max_nodes=3500)
    if not ans.success:raise ArithmeticError((A,d,ans.message,ans.p,ans.rms_residuals.max()))
    B,l,h,logx=ans.p;psi=-1/ans.y[1,-1]
    edge=brentq(lambda r:ans.sol(r)[0]-1+A/B,0,1) if A>0 else 0.
    # independent final moments in scaled radius
    a,w=gauss(200)
    r=np.r_[edge*a,edge+(1-edge)*a];dr=np.r_[edge*w,(1-edge)*w]
    y=ans.sol(r)[0].clip(0)
    occ,kin,u2,fm=evaluate(y,ans.p,True)
    measure=r**2*dr*y**1.5;V=sum(measure);measure/=V
    K=psi*(measure@(kin*y));W=-(measure@((e@occ)*(1+psi*y)))/2
    fine=volumes@(e**2);coarse=measure@u2
    return dict(A=A,d=d,order=order,tolerance=tol,nodes=len(ans.x),ode_rms=max(ans.rms_residuals),B=B,
        beta=B/psi,psi=psi,vol=V*(2*psi)**1.5*16*np.pi**2/3,energy=K+W,
        fmass=measure@fm,filled_radius=edge,virial=abs(2*K+W),levels=max(abs(occ@measure/volumes-1)),
        mean_square=coarse,label_square=fine,retained_fraction=coarse/fine)
if __name__=='__main__':
    out=[]
    for A in (-.5,1.5):
        for d in (430,1032):
            for order,tol in [(14,1e-6),(26,3e-8)]:
                a=attempt(A,d,order,tol);out.append(a)
                print(A,d,order,a['nodes'],a['beta'],a['energy'],a['retained_fraction'],flush=True)
    with open('../R4/results/spheres.csv') as f:ref={(float(r['A']),int(r['d'])):r for r in csv.DictReader(f)}
    for r in out:
        for k in ['beta','psi','vol','energy','filled_radius','fmass']:
            r['diff_'+k]=abs(r[k]-float(ref[r['A'],r['d']][k]))
        assert 0<r['retained_fraction']<1 and r['diff_energy']<1.e-5
    with open('results/spheres_check.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
