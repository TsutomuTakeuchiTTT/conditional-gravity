"""Independent fixed-energy single-contact audit.

This is a finite-dimensional static variational calculation, not a Vlasov
simulation. Newton energies are exact cell averages for concentric uniform
spatial shells, each crossed with the same uniform unit velocity ball.

Run: python audit_fixed_energy_contact.py --output-dir results
Requires: numpy, scipy. No network access is used.
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
from pathlib import Path

import numpy as np
import scipy
from numpy.typing import NDArray
from scipy.integrate import quad
from scipy.linalg import null_space
from scipy.optimize import root
from scipy.special import expit

Array = NDArray[np.float64]


def solve_checked(fun, x0: Array, jac=None, tolerance: float = 2e-11):
    result = root(fun, x0, jac=jac, method="hybr", options={"xtol": 2e-12})
    residual = float(np.max(np.abs(fun(result.x))))
    if not np.all(np.isfinite(result.x)) or residual > tolerance:
        raise RuntimeError(f"Root residual {residual:.3g}; {result.message}")
    return result.x, residual


def shell_matrix(s: Array) -> tuple[Array, Array]:
    """Return radii and Newton W, with G=M=R=1 and shell volume fractions s."""
    radii = np.r_[0., np.cumsum(s) ** (1. / 3.)]
    n = len(s)
    W = np.zeros((n, n))
    for i in range(n):
        lo, hi = radii[i:i+2]
        vol = hi**3 - lo**3
        W[i, i] = -6. / vol**2 * (
            (hi**5 - lo**5) / 5. - lo**3 * (hi**2 - lo**2) / 2.)
        for j in range(i):
            W[i, j] = W[j, i] = -1.5 * (hi**2 - lo**2) / vol
    return radii, W


def shell_matrix_quadrature(radii: Array) -> Array:
    """Independent potential-then-radial-integral evaluation."""
    n = len(radii) - 1
    ans = np.zeros((n, n))
    for i in range(n):
        ai, bi = radii[i:i+2]
        di = bi**3-ai**3
        for j in range(n):
            aj, bj = radii[j:j+2]
            dj = bj**3-aj**3
            def integrand(r):
                inner = (max(min(r, bj)**3-aj**3, 0.) / dj) / r if r > 0 else 0.
                lower = max(r, aj)
                outer = 1.5*(bj*bj-lower*lower)/dj if lower < bj else 0.
                return -3*r*r/di*(inner+outer)
            pts = [r for r in (aj, bj) if ai < r < bi]
            ans[i, j] = quad(integrand, ai, bi, points=pts,
                             epsabs=2e-13, epsrel=2e-13)[0]
    return ans


class NewtonModel:
    def __init__(self):
        self.s = np.array([.12, .23, .31, .34])
        self.mu = 1.
        self.gamma0 = .1
        self.g = 1. - self.gamma0
        self.cap = self.mu / self.g
        self.radii, self.W = shell_matrix(self.s)
        # <v^2/2> = 3/10 for a uniform unit velocity ball.
        self.K = np.full(4, .3)
        self.T = null_space(self.s[None, :])
        D = np.diag(self.s / self.mu)
        self.HH = D @ self.W @ D
        self.c = self.T[0].copy()

    def energy(self, u: Array) -> float:
        p = self.s * u / self.mu
        return float(self.K @ p + .5 * p @ self.W @ p)

    def energy_grad(self, u: Array) -> Array:
        return (self.s / self.mu) * (self.K + self.W @ (self.s * u / self.mu))

    def bg_cost(self, u: Array) -> float:
        return float(np.sum(self.s*u/self.mu*np.log(u/self.mu)))

    def bg_grad(self, u: Array) -> Array:
        return self.s/self.mu * (np.log(u/self.mu)+1.)

    def bg_hess(self, u: Array) -> Array:
        return np.diag(self.s/(self.mu*u))

    def contact(self):
        def fun(x):
            u = self.mu + self.T@x[:3]
            beta = x[3]
            return np.r_[self.T.T@(self.bg_grad(u)+beta*self.energy_grad(u)),
                         u[0]-self.cap]
        def jac(x):
            u = self.mu+self.T@x[:3]
            A = self.T.T@(self.bg_hess(u)+x[3]*self.HH)@self.T
            a = self.T.T@self.energy_grad(u)
            return np.block([[A, a[:, None]], [self.c[None, :], np.zeros((1,1))]])
        x, res = solve_checked(fun, np.r_[np.zeros(3), .4], jac)
        u = self.mu+self.T@x[:3]
        A = self.T.T@(self.bg_hess(u)+x[3]*self.HH)@self.T
        a = self.T.T@self.energy_grad(u)
        U = null_space(a[None, :])
        HE = U.T@A@U
        if np.linalg.eigvalsh(HE).min() <= 0:
            raise RuntimeError("Contact is not strictly fixed-energy stable.")
        P = U@np.linalg.solve(HE, U.T)
        bordered = np.block([[A, a[:, None]], [a[None, :], np.zeros((1,1))]])
        ib = np.linalg.inv(bordered)
        v = ib[:3, -1]
        b = float(ib[-1, -1])
        eta = float(self.c@v)
        return dict(x=x, u=u, beta=float(x[3]), energy=self.energy(u), A=A, a=a,
                    HE=HE, P=P, bordered=bordered, v=v, b=b, eta=eta,
                    RE=float(self.c@P@self.c), root_residual=res,
                    bordered_P_error=float(np.max(np.abs(ib[:3,:3]-P))))

    def bg_at_energy(self, target: float, x0: Array):
        def fun(x):
            u=self.mu+self.T@x[:3]
            return np.r_[self.T.T@(self.bg_grad(u)+x[3]*self.energy_grad(u)),
                         self.energy(u)-target]
        def jac(x):
            u=self.mu+self.T@x[:3]
            A=self.T.T@(self.bg_hess(u)+x[3]*self.HH)@self.T
            a=self.T.T@self.energy_grad(u)
            return np.block([[A,a[:,None]],[a[None,:],np.zeros((1,1))]])
        x,res=solve_checked(fun,x0,jac)
        return x,res


class LevelCase:
    def __init__(self, model: NewtonModel, width: float, contact: dict):
        self.model=model
        self.width=width
        self.levels=np.r_[0., model.cap-width, model.cap, model.cap+width]
        self.gamma=np.r_[model.gamma0, model.g*np.array([.25,.5,.25])]
        if self.levels[1] <= 0:
            raise ValueError("Positive level lower bound violated.")
        self.e=self.levels[1:]
        self.gam=self.gamma[1:]
        if abs(self.gamma@self.levels-model.mu)>2e-14:
            raise RuntimeError("Initial mean was not preserved.")
        self.Ac=float(np.sum(self.gam/self.e)/model.g)
        self.chi=model.cap*self.Ac-1.
        s=model.s[0]
        self.SF=model.mu-s*model.cap
        self.kappa=s/(model.cap*self.chi*self.SF)
        self.theta0=np.log((1-s)/(model.g-s))/model.mu
        self.vA=contact['v'] - self.kappa*(contact['P']@model.c)*contact['eta']/(1+self.kappa*contact['RE'])
        self.bA=contact['b']-self.kappa*contact['eta']**2/(1+self.kappa*contact['RE'])
        self.etaA=float(model.c@self.vA)
        self.ratio=1/(1+self.kappa*contact['RE'])
        self.delta_value_curvature=contact['b']-self.bA
        self.ellw=-1/(self.chi*self.SF)
        bg2=s/model.mu*(1/model.cap+s/self.SF)
        self.thetaw=(self.kappa+bg2)/s

    def solve_active(self, target: float, contact: dict):
        m=self.model; s=m.s[0]; dE=target-contact['energy']
        # Start from the contact itself, not the predicted linear response.
        x0=np.r_[contact['x'],0.,self.theta0]
        def unpack(x):
            u=m.mu+m.T@x[:3]; beta,ell,theta=x[3:6]
            xx=expit(np.log(s/(1-s))+m.mu*ell/self.e+m.mu*theta)
            return u,beta,ell,theta,xx
        def fun(x):
            u,beta,ell,theta,xx=unpack(x); w=u[0]
            bg1=s/m.mu*np.log(w*(1-s)/(m.mu-s*w))
            Jp=s*theta-bg1
            stat=m.T.T@(m.bg_grad(u)+beta*m.energy_grad(u))+Jp*m.c
            return np.r_[stat,m.energy(u)-target,self.gam@xx-s,
                         (self.gam*self.e)@xx-s*w]
        def jac(x):
            u,beta,ell,theta,xx=unpack(x); w=u[0]; a=m.T.T@m.energy_grad(u)
            bg2=s/m.mu*(1/w+s/(m.mu-s*w))
            out=np.zeros((6,6))
            out[:3,:3]=m.T.T@(m.bg_hess(u)+beta*m.HH)@m.T-bg2*np.outer(m.c,m.c)
            out[:3,3]=a; out[:3,5]=s*m.c; out[3,:3]=a
            out[5,:3]=-s*m.c
            vx=self.gam*xx*(1-xx)
            out[4,4]=m.mu*np.sum(vx/self.e); out[4,5]=m.mu*np.sum(vx)
            out[5,4]=m.mu*np.sum(vx); out[5,5]=m.mu*np.sum(self.e*vx)
            return out
        x,res=solve_checked(fun,x0,jac)
        u,beta,ell,theta,xx=unpack(x)
        SF=m.mu-s*u[0]; tau=m.s[1:]*u[1:]/SF
        kernels=np.zeros((4,4))
        kernels[0,1:]=xx
        kernels[1:,1:]=tau[:,None]*(1-xx)[None,:]
        kernels[1:,0]=(m.s[1:]-tau*(m.g-s))/m.gamma0
        moments=kernels@(self.gamma*self.levels)
        volumes=kernels@self.gamma
        alltheta=np.r_[theta,np.log(tau*(1-s)/m.s[1:])/m.mu]
        eps=m.K+m.W@(m.s*u/m.mu)
        stat=alltheta+beta*eps/m.mu
        mask=kernels[:,1:]>0
        terms=np.zeros_like(kernels[:,1:])
        terms[mask]=(kernels[:,1:]*np.log(kernels[:,1:]/m.s[:,None]))[mask]
        cost=float(np.sum((self.gam*self.e/m.mu)*terms.sum(axis=0)))
        if ell >= 0 or kernels[1:,0].min() <= 0:
            raise RuntimeError("Assumed active set was not satisfied.")
        error=max(np.max(abs(moments-m.s*u)),np.max(abs(volumes-m.s)),
                  np.max(abs(kernels.sum(axis=0)-1)),float(np.ptp(stat)),
                  abs(m.energy(u)-target))
        if error > 2e-10:
            raise RuntimeError(f"Full primal/dual equilibrium check failed: {error}")
        # Exact active-face conditional curvature at this point.
        vv=xx*(1-xx)
        GG=m.mu*np.array([[np.sum(self.gam*vv/self.e),np.sum(self.gam*vv)],
                          [np.sum(self.gam*vv),np.sum(self.gam*self.e*vv)]])
        J2=s*s*np.linalg.inv(GG)[1,1]-s/m.mu*(1/u[0]+s/SF)
        Aactive=m.T.T@(m.bg_hess(u)+beta*m.HH)@m.T+J2*np.outer(m.c,m.c)
        aa=m.T.T@m.energy_grad(u); UU=null_space(aa[None,:])
        return dict(x=x,u=u,beta=float(beta),ell=float(ell),theta=float(theta),
                    kernels=kernels,cost=cost,root_residual=res,
                    full_kkt_residual=float(error),
                    min_empty_free=float(kernels[1:,0].min()),
                    min_fixed_energy_eigenvalue=float(np.linalg.eigvalsh(UU.T@Aactive@UU).min()))


def bordered_algebra_tests():
    rng=np.random.default_rng(20261008)
    max_res=0.; max_formula_error=0.; records=[]
    for normal_sign in [-1.,0.,1.]:
        for _ in range(12):
            n=5; R=rng.normal(size=(n-1,n-1)); HE=R.T@R+np.eye(n-1)
            cross=rng.normal(size=n-1)
            A=np.block([[np.array([[cross@np.linalg.solve(HE,cross)+normal_sign]]),cross[None,:]],
                        [cross[:,None],HE]])
            a=np.r_[1.,np.zeros(n-1)]; c=rng.normal(size=n); kap=float(np.exp(rng.normal()))
            U=null_space(a[None,:]); P=U@np.linalg.solve(U.T@A@U,U.T)
            K=np.block([[A,a[:,None]],[a[None,:],np.zeros((1,1))]])
            inv=np.linalg.inv(K); v=inv[:-1,-1]; b=inv[-1,-1]
            RE=float(c@P@c); eta=float(c@v)
            vA=v-kap*(P@c)*eta/(1+kap*RE)
            bA=b-kap*eta*eta/(1+kap*RE)
            kp=K+kap*np.outer(np.r_[c,0.],np.r_[c,0.])
            direct=np.linalg.solve(kp,np.r_[np.zeros(n),1.])
            err=np.max(abs(np.r_[vA,bA]-direct))/max(1.,np.max(abs(direct)))
            max_formula_error=max(max_formula_error,float(err))
            max_res=max(max_res,float(np.max(abs(inv[:-1,:-1]-P))))
    for a00 in [1.5,0.,-.5]:
        A=np.diag([a00,2.,3.]); a=np.array([1.,0.,0.]); c=np.array([1.,1.,0.]); kap=1.
        K=np.block([[A,a[:,None]],[a[None,:],np.zeros((1,1))]])
        Ki=np.linalg.inv(K); P=Ki[:3,:3]; v=Ki[:3,-1]; b=Ki[-1,-1]
        RE=float(c@P@c); eta=float(c@v)
        records.append(dict(A00=a00,beta_energy_slope_free=float(b),
              beta_energy_slope_active=float(b-kap*eta**2/(1+kap*RE)),
              R_energy=RE,eta=eta,
              eigenvalues_free=np.linalg.eigvalsh(A).tolist(),
              eigenvalues_active=np.linalg.eigvalsh(A+kap*np.outer(c,c)).tolist(),
              status="Abstract quadratic example, NOT a Newton equilibrium"))
    return dict(random_cases=36,max_relative_update_error=max_formula_error,
                max_absolute_P_error=max_res,abstract_examples=records)


def serial(obj):
    if isinstance(obj,np.ndarray):return obj.tolist()
    if isinstance(obj,np.generic):return obj.item()
    if isinstance(obj,dict):return {k:serial(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):return [serial(x) for x in obj]
    return obj


def main(output: Path):
    output.mkdir(parents=True,exist_ok=True)
    m=NewtonModel(); contact=m.contact()
    qerr=float(np.max(abs(m.W-shell_matrix_quadrature(m.radii))))
    if contact['eta'] == 0:
        raise RuntimeError('Tangential contact: this audit requires transverse contact.')
    # Active side means eta_F*dE>0; here energy decreases.
    sigma=float(np.sign(contact['eta']))
    steps=[1e-4,5e-5,2e-5,1e-5,5e-6,2e-6,1e-6]
    rows=[]; cases=[]
    for width in [.35,.75]:
        case=LevelCase(m,width,contact); localrows=[]
        for step in steps:
            dE=sigma*step; target=contact['energy']+dE
            sol=case.solve_active(target,contact)
            bgx,bgres=m.bg_at_energy(target,contact['x'].copy())
            ubg=m.mu+m.T@bgx[:3]; cbg=m.bg_cost(ubg)
            # Also solve a genuine free-side nonlinear equilibrium.
            targetF=contact['energy']-dE
            free,free_res=m.bg_at_energy(targetF,contact['x'].copy())
            uf=m.mu+m.T@free[:3]
            if np.max(uf) >= m.cap:
                raise RuntimeError('Free-side BG solution has reached a capacity boundary.')
            row=dict(width=width,abs_energy_step=step,dE=dE,
                eta_active_fd=(sol['u'][0]-contact['u'][0])/dE,
                eta_active_theory=case.etaA,
                beta_energy_slope_active_fd=(sol['beta']-contact['beta'])/dE,
                beta_energy_slope_active_theory=case.bA,
                eta_free_fd=(uf[0]-contact['u'][0])/(-dE),
                beta_energy_slope_free_fd=(free[3]-contact['beta'])/(-dE),
                response_ratio_fd=((sol['u'][0]-contact['u'][0])/dE)/contact['eta'],
                response_ratio_theory=case.ratio,
                value_curvature_increment_fd=2*(sol['cost']-cbg)/dE**2,
                value_curvature_increment_theory=case.delta_value_curvature,
                full_kkt_residual=sol['full_kkt_residual'],
                active_lambda=sol['ell'],min_free_empty=sol['min_empty_free'],
                min_energy_tangent_hessian=sol['min_fixed_energy_eigenvalue'])
            rows.append(row);localrows.append(row)
        # Two first-order one-sided quotients at h and h/2: Richardson h->0.
        h=1e-5
        ra=next(r for r in localrows if r['abs_energy_step']==h)
        rb=next(r for r in localrows if r['abs_energy_step']==h/2)
        extrap={}
        for key,theory in [('eta_active_fd',case.etaA),
                           ('beta_energy_slope_active_fd',case.bA),
                           ('eta_free_fd',contact['eta']),
                           ('beta_energy_slope_free_fd',contact['b'])]:
            value=2*rb[key]-ra[key]
            extrap[key]=dict(richardson_value=value,theory=theory,
                            relative_error=abs(value-theory)/abs(theory))
        cases.append(dict(width=width,levels=case.levels,gamma=case.gamma,
                          inverse_moment=case.Ac,chi=case.chi,kappa=case.kappa,
                          active_response=case.vA,eta_active=case.etaA,
                          response_ratio=case.ratio,beta_energy_slope_active=case.bA,
                          value_curvature_increment=case.delta_value_curvature,
                          nonlinear_checks=extrap))
    with (output/'finite_difference_checks.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
    report=dict(description='Self-consistent static Newton-shell fixed-energy contact audit',
         limitations=['Not Vlasov dynamics','Not a collisional evolution',
                      'No cell-refinement or continuous-level convergence experiment',
                      'No claim of global equilibrium stability',
                      'Negative canonical mode examples are abstract matrices, not Newton runs'],
         versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__),
         parameters=dict(s=m.s,mu=m.mu,gamma0=m.gamma0,cap=m.cap,radii=m.radii,
                         W=m.W,K=m.K,mass_basis=m.T),
         newton_quadrature_max_absolute_error=qerr,
         contact=contact,cases=cases,algebra=bordered_algebra_tests(),
         maximum_full_kkt_residual=max(r['full_kkt_residual'] for r in rows))
    (output/'results.json').write_text(json.dumps(serial(report),indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(serial({k:report[k] for k in ['newton_quadrature_max_absolute_error',
                      'maximum_full_kkt_residual','cases','algebra']}),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=Path('results'))
    args=parser.parse_args()
    main(args.output_dir)
