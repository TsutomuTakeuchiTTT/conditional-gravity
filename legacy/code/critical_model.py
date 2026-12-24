"""Fixed-energy simple soft mode at a single capacity contact.

This constructs a finite-cell Newton example by CHOOSING cell kinetic energies
so that a prescribed BG stationary point is microcanonically marginal.
It is not a continuation of the previous common-velocity-ball example, and is
not a Vlasov simulation or a dynamically accessible stellar equilibrium.

Run: python audit_critical_capacity.py --output-dir results
Dependencies: numpy, scipy. No network access.
"""
from __future__ import annotations
import argparse
import json
import platform
from pathlib import Path
import numpy as np
import scipy
from numpy.typing import NDArray
from scipy.linalg import eigh, null_space
from scipy.optimize import root, brentq
from scipy.special import expit
Array = NDArray[np.float64]


def shell_matrix(s: Array) -> tuple[Array, Array]:
    r = np.r_[0., np.cumsum(s)**(1./3.)]
    W = np.zeros((len(s), len(s)))
    for i in range(len(s)):
        a,b=r[i:i+2]; d=b**3-a**3
        W[i,i]=-6/d**2*((b**5-a**5)/5-a**3*(b*b-a*a)/2)
        for j in range(i):
            W[i,j]=W[j,i]=-1.5*(b*b-a*a)/d
    return r,W


def checked_root(fun, x0, jac=None, tol=3e-11):
    ans=root(fun,np.array(x0,float),jac=jac,method='hybr',options={'xtol':1e-11})
    r=float(np.max(np.abs(fun(ans.x))))
    if not np.all(np.isfinite(ans.x)) or r>tol:
        raise RuntimeError(f'Root failure: {ans.message}; residual={r:.3g}')
    return ans.x,r


class CriticalNewton:
    def __init__(self):
        self.s=np.array([.12,.23,.31,.34]); self.mu=1.; self.cap=1.2
        self.u=np.array([self.cap,1.04,.95,0.])
        self.u[-1]=(1-self.s[:-1]@self.u[:-1])/self.s[-1]
        self.gamma0=1-1/self.cap; self.g=1-self.gamma0
        self.radii,self.W=shell_matrix(self.s)
        self.T=null_space(self.s[None,:]); self.c=self.T[0].copy()
        D=np.diag(self.s); self.HH=D@self.W@D
        C2=np.diag(self.s/self.u)
        # BG stationarity implies a is proportional to -T^T s log(u).
        a_dir=-self.T.T@(self.s*np.log(self.u))
        U=null_space(a_dir[None,:]); Q=self.T@U
        eig,_=eigh(Q.T@C2@Q,-Q.T@self.HH@Q)
        self.beta=float(eig[0])
        p=self.s*self.u
        raw=-np.log(self.u)/self.beta-self.W@p
        # Common additive offset changes only the energy origin at fixed mass.
        self.K=raw-raw.min()+.3
        self.E=self.energy(self.u)
        self.HHz=self.T.T@self.HH@self.T
        self.a=self.T.T@self.energy_grad(self.u)
        self.A=self.T.T@(C2+self.beta*self.HH)@self.T
        self.U=null_space(self.a[None,:]); self.HE=self.U.T@self.A@self.U
        vals,vecs=eigh(self.HE); self.eig_HE=vals
        q=self.U@vecs[:,0]
        if self.c@q<0:q=-q
        self.q=q; self.sigma=float(self.c@q)
        self.ell=float(self.a@self.A@q/(self.a@self.a))
        dq=self.T@q
        self.g3=float(-np.sum(self.s*dq**3/self.u**2)
                      -3*self.ell*(q@self.T.T@self.HH@self.T@q))
        self.L=self.ell/self.sigma
        self.B=self.g3/self.sigma**3
        self.Bord=np.block([[self.A,self.a[:,None],self.c[:,None]],
                   [self.a[None,:],np.zeros((1,2))],
                   [self.c[None,:],np.zeros((1,2))]])
        if self.eig_HE[1]<=0 or self.sigma<1e-6 or self.B>=0:
            raise RuntimeError('The designed example failed the intended assumptions.')

    def energy(self,u):
        p=self.s*u; return float(self.K@p+.5*p@self.W@p)
    def energy_grad(self,u):return self.s*(self.K+self.W@(self.s*u))
    def cost(self,u):return float(np.sum(self.s*u*np.log(u)))
    def grad(self,u):return self.s*(np.log(u)+1)
    def hess(self,u):return np.diag(self.s/u)
    def energy_increment(self,z):
        return float(self.a@z+.5*z@self.HHz@z)
    def station_increment(self,z,beta):
        # Stable difference about the analytically constructed BG stationary point.
        du=self.T@z; u=self.u+du
        return self.T.T@(self.s*np.log1p(du/self.u)+self.beta*self.HH@du
                        +(beta-self.beta)*self.energy_grad(u))

    def constrained_bg(self,rho,t):
        # Both energy and contact-cell density are fixed. This problem remains
        # regular at the zero soft eigenvalue.
        def fun(x):
            u=self.u+self.T@x[:3]; beta,alpha=x[3:5]
            if u.min()<=0: raise RuntimeError('Newton iterate left positive densities.')
            return np.r_[self.station_increment(x[:3],beta)+alpha*self.c,
                         self.energy_increment(x[:3])-t,self.c@x[:3]-rho]
        def jac(x):
            u=self.u+self.T@x[:3]; a=self.T.T@self.energy_grad(u)
            A=self.T.T@(self.hess(u)+x[3]*self.HH)@self.T
            return np.block([[A,a[:,None],self.c[:,None]],
                      [a[None,:],np.zeros((1,2))],
                      [self.c[None,:],np.zeros((1,2))]])
        x,res=checked_root(fun,np.r_[np.zeros(3),self.beta,0.],jac)
        u=self.u+self.T@x[:3]
        dr=np.linalg.solve(jac(x),np.r_[np.zeros(4),1.])
        return dict(x=x,u=u,beta=float(x[3]),alpha=float(x[4]),
             rho=rho,t=t,cost=self.cost(u),Phi_rho=-float(x[4]),
             Phi_rhorho=-float(dr[-1]),residual=res)

    def free_equilibrium(self,t):
        # Bracket search does not use the predicted square-root coefficient.
        right=self.constrained_bg(0.,t)
        left_r=-1e-4
        while True:
            left=self.constrained_bg(left_r,t)
            if left['Phi_rho']*right['Phi_rho']<0:break
            left_r*=2
            if left_r<-.15:raise RuntimeError('Free branch not bracketed.')
        rho=brentq(lambda r:self.constrained_bg(r,t)['Phi_rho'],left_r,0.,xtol=5e-14)
        ans=self.constrained_bg(rho,t)
        if ans['Phi_rhorho']<=0 or rho>=0 or ans['u'][1:].max()>=self.cap:
            raise RuntimeError('Not the desired stable, inactive free branch.')
        return ans

    def active_equilibrium(self,t,width):
        s=self.s[0]; e=self.cap+width*np.array([-1.,0.,1.])
        gam=self.g*np.array([.25,.5,.25])
        theta0=np.log((1-s)/(self.g-s))
        def unpack(x):
            u=self.u+self.T@x[:3]; beta,ell,theta=x[3:6]
            xx=expit(np.log(s/(1-s))+ell/e+theta)
            return u,beta,ell,theta,xx
        def fun(x):
            u,beta,ell,theta,xx=unpack(x);w=u[0]
            if u.min()<=0:raise RuntimeError('Nonpositive density.')
            bgp=s*np.log(w*(1-s)/(1-s*w)); jp=s*theta-bgp
            return np.r_[self.station_increment(x[:3],beta)+jp*self.c,
                      self.energy_increment(x[:3])-t,gam@xx-s,(gam*e)@xx-s*w]
        def jac(x):
            u,beta,ell,theta,xx=unpack(x);w=u[0]
            bg2=s*(1/w+s/(1-s*w));a=self.T.T@self.energy_grad(u)
            out=np.zeros((6,6))
            out[:3,:3]=self.T.T@(self.hess(u)+beta*self.HH)@self.T-bg2*np.outer(self.c,self.c)
            out[:3,3]=a;out[:3,5]=s*self.c;out[3,:3]=a;out[5,:3]=-s*self.c
            v=gam*xx*(1-xx)
            out[4,4]=np.sum(v/e);out[4,5]=np.sum(v)
            out[5,4]=np.sum(v);out[5,5]=np.sum(e*v)
            return out
        x,res=checked_root(fun,np.r_[np.zeros(3),self.beta,0.,theta0],jac)
        u,beta,ell,theta,xx=unpack(x);SF=1-s*u[0]
        tau=self.s[1:]*u[1:]/SF
        kern=np.zeros((4,4));kern[0,1:]=xx
        kern[1:,1:]=tau[:,None]*(1-xx)
        kern[1:,0]=(self.s[1:]-tau*(self.g-s))/self.gamma0
        gamma=np.r_[self.gamma0,gam];levels=np.r_[0.,e]
        thetas=np.r_[theta,np.log(tau*(1-s)/self.s[1:])]
        stat=thetas+beta*(self.K+self.W@(self.s*u))
        full_res=max(float(abs(kern@gamma-self.s).max()),
               float(abs(kern@(gamma*levels)-self.s*u).max()),
               float(abs(kern.sum(axis=0)-1).max()),float(np.ptp(stat)),
               abs(self.energy(u)-self.E-t))
        v=gam*xx*(1-xx)
        G=np.array([[np.sum(v/e),np.sum(v)],[np.sum(v),np.sum(e*v)]])
        J2=s*s*np.linalg.inv(G)[1,1]-s*(1/u[0]+s/SF)
        A=self.T.T@(self.hess(u)+beta*self.HH)@self.T+J2*np.outer(self.c,self.c)
        a=self.T.T@self.energy_grad(u);U=null_space(a[None,:])
        mineig=float(eigh(U.T@A@U,eigvals_only=True)[0])
        if not (ell<0 and kern[1:,0].min()>0 and u[0]>self.cap and mineig>0):
            raise RuntimeError('Active equilibrium failed sign/stability test.')
        if full_res>3e-10:raise RuntimeError('Full KKT residual too large.')
        return dict(t=t,width=width,rho=float(self.c@x[:3]),u=u,beta=float(beta),
                ell=float(ell),kernel=kern,min_energy_eigenvalue=mineig,
                residual=res,full_KKT_residual=full_res)

    def kappa(self,width):
        e=self.cap+width*np.array([-1.,0.,1.]);gam=self.g*np.array([.25,.5,.25])
        A_cap=np.sum(gam/e)/self.g
        chi=self.cap*A_cap-1
        return float(self.s[0]/(self.cap*chi*(1-self.s[0]*self.cap)))


def velocity_shells(K):
    # Equal velocity-space volumes: b^3-a^3=1. K=3/10*(b^5-a^5).
    def kval(a):
        b=np.cbrt(a**3+1);return .3*(b**5-a**5)
    ans=[]
    for k in K:
        if abs(k-.3)<1e-12:a=0.
        else:a=brentq(lambda a:kval(a)-k,0.,10.,xtol=1e-13)
        b=np.cbrt(a**3+1)
        ans.append(dict(vmin=a,vmax=b,K=float(k),K_rebuilt=kval(a),cube_volume=b**3-a**3))
    return ans


def serial(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {k:serial(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [serial(v) for v in x]
    return x


def main(output):
    output.mkdir(parents=True,exist_ok=True)
    m=CriticalNewton()
    # Three derivatives from differentiated constrained KKT, not from the
    # unconditioned Fisher Hessian or a pseudoinverse of the singular KKT.
    rr=np.linalg.solve(m.Bord,np.r_[np.zeros(4),1.])
    et=np.linalg.solve(m.Bord,np.r_[np.zeros(3),1.,0.])
    checks=dict(soft_kernel_residual=float(np.linalg.norm(m.A@m.q-m.ell*m.a)),
             energy_tangency=float(abs(m.a@m.q)),
             rho_tangent_error=float(np.max(abs(rr[:3]-m.q/m.sigma))),
             mixed_derivative_error=float(abs(-et[-1]-m.L)),
             stationary_residual=float(np.max(abs(m.T.T@(m.grad(m.u)+m.beta*m.energy_grad(m.u))))))
    derivative_checks=[]
    for h in [1e-3,5e-4,2e-4,1e-4]:
        p=m.constrained_bg(h,0);n=m.constrained_bg(-h,0)
        Bfd=(p['Phi_rho']+n['Phi_rho'])/h**2
        derivative_checks.append(dict(step=h,B_finite_difference=Bfd,B_theory=m.B,
                                relative_error=abs(Bfd-m.B)/abs(m.B)))
    free=[]
    for t in [-1e-6/4**i for i in range(10)]:
        sol=m.free_equilibrium(t)
        pred=-np.sqrt(-2*m.L*t/m.B)
        sol['square_root_prediction']=pred
        sol['rho_over_sqrt_abs_t']=sol['rho']/np.sqrt(abs(t))
        sol['relative_asymptotic_error']=abs(sol['rho']/pred-1)
        free.append(sol)
    cases=[]
    for width in [.3,.7]:
        kap=m.kappa(width)
        K=np.block([[m.A+kap*np.outer(m.c,m.c),m.a[:,None]],
                    [m.a[None,:],np.zeros((1,1))]])
        solK=np.linalg.solve(K,np.r_[np.zeros(3),1.])
        eta=float(m.c@solK[:3]);eta_formula=-m.L/kap
        active=[]
        for t in [1e-8,5e-9,2.5e-9,1.25e-9]:
            sol=m.active_equilibrium(t,width)
            sol['density_secant']=sol['rho']/t
            sol['beta_secant']=(sol['beta']-m.beta)/t
            active.append(sol)
        rich=2*active[-1]['density_secant']-active[-2]['density_secant']
        rb=2*active[-1]['beta_secant']-active[-2]['beta_secant']
        # The formal active continuation is positive definite on the energy tangent,
        # while the true contact has a remaining zero curvature ray.
        active_eig=eigh(m.HE+kap*np.outer(m.U.T@m.c,m.U.T@m.c),eigvals_only=True)
        cases.append(dict(width=width,kappa=kap,eta_active_formula=eta_formula,
            eta_active_direct_border=eta,identity_relative_error=abs(eta/eta_formula-1),
            beta_slope_active=float(solK[-1]),active_contact_eigenvalues=active_eig,
            active_mass_Hessian_eigenvalues=eigh(m.A+kap*np.outer(m.c,m.c),eigvals_only=True),
            inactive_soft_direction_curvature=float(m.q@m.A@m.q),
            density_Richardson=rich,density_Richardson_relative_error=abs(rich/eta_formula-1),
            beta_Richardson=rb,beta_Richardson_relative_error=abs(rb/solK[-1]-1),
            nonlinear_checks=active))
    b_rich=(4*derivative_checks[-1]['B_finite_difference']-derivative_checks[-2]['B_finite_difference'])/3
    result=dict(description='Constructed Newton simple microcanonical soft mode at single capacity contact',
        limitations=['Static finite-cell variational model, not dynamics',
          'Cell kinetic energies deliberately selected to place a critical point',
          'Not the previous common-velocity-ball Newton model',
          'No cell-refinement or continuous-level convergence experiment',
          'No global minimum or Vlasov accessibility claim'],
        versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__),
        s=m.s,u_star=m.u,K=m.K,W=m.W,radii=m.radii,velocity_shells=velocity_shells(m.K),
        gamma0=m.gamma0,g=m.g,cap=m.cap,mu=m.mu,beta_star=m.beta,E_star=m.E,
        mass_basis=m.T,A=m.A,a=m.a,c=m.c,energy_basis=m.U,HE=m.HE,HE_eigenvalues=m.eig_HE,
        q=m.q,sigma=m.sigma,ell=m.ell,g3=m.g3,L=m.L,B=m.B,
        construction_checks=checks,third_derivative_checks=derivative_checks,
        B_Richardson=b_rich,B_Richardson_relative_error=abs(b_rich/m.B-1),
        sqrt_coefficient=np.sqrt(2*abs(m.L)/abs(m.B)),
        beta_slope_at_fixed_contact_density=float(et[-2]),
        free_square_root_checks=free,level_cases=cases)
    (output/'results.json').write_text(json.dumps(serial(result),ensure_ascii=False,indent=2)+'\n')
    summary={k:result[k] for k in ['u_star','K','beta_star','E_star','gamma0','HE_eigenvalues','sigma','ell','L','B','construction_checks','third_derivative_checks']}
    summary['free_scaling']=[{k:v for k,v in a.items() if k in ['t','rho','rho_over_sqrt_abs_t','relative_asymptotic_error']} for a in free]
    summary['cases']=[{k:v for k,v in a.items() if k!='nonlinear_checks'} for a in cases]
    summary['max_full_KKT_residual']=max(s['full_KKT_residual'] for c in cases for s in c['nonlinear_checks'])
    text=json.dumps(serial(summary),ensure_ascii=False,indent=2)
    (output/'summary.json').write_text(text+'\n');print(text)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=Path('results'))
    main(parser.parse_args().output_dir)
