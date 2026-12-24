"""Two-parameter unfolding of the fixed-energy capacity/soft-mode contact.

Uses the UNCHANGED constructed Newton model of the preceding critical audit.
Only initial level distributions change: cap=cap_star+delta, g=mu/cap,
positive levels=cap+(-width,0,width), with weights g*(1/4,1/2,1/4).
This is a finite-cell static calculation, not a dynamical/thermodynamic claim.
Run: python audit_unfolding.py --output-dir results
"""
from __future__ import annotations
import argparse, json, platform, hashlib
from pathlib import Path
import numpy as np
import scipy
from numpy.polynomial.legendre import leggauss
from scipy.linalg import null_space, eigh
from scipy.optimize import root, brentq
from critical_model import CriticalNewton, checked_root, serial


def gauss_integral(fun, lo, hi, order=16):
    if lo == hi: return 0.0
    xx,ww=leggauss(order)
    return float((hi-lo)/2*np.dot(ww,[fun((lo+hi)/2+(hi-lo)/2*x) for x in xx]))


class ShiftedFamily:
    def __init__(self,model,delta,width):
        self.m=model;self.delta=float(delta);self.width=float(width)
        self.cap=model.cap+delta;self.g=1/self.cap;self.g0=1-self.g
        self.s=model.s[0];self.e=self.cap+width*np.array([-1.,0.,1.])
        self.gam=self.g*np.array([.25,.5,.25]);self.x0=self.s/self.g
        self.SF0=1-self.s*self.cap
        self.theta0=np.log((1-self.s)/(self.g-self.s))
        if min(self.e)<=0 or not 0<self.g0<1 or self.g<=self.s:
            raise ValueError('Family is outside the positive, regular single-contact class.')
        A=np.sum(self.gam/self.e)/self.g;chi=self.cap*A-1
        self.kappa=float(self.s/(self.cap*chi*self.SF0))
        self.max_binary_residual=0.

    def occupation(self,ell,dtheta):
        # Stable difference from the contact kernel, including very small excesses.
        em=np.expm1(ell/self.e+dtheta)
        dx=self.x0*(1-self.x0)*em/(1+self.x0*em)
        x=self.x0+dx
        return x,dx

    def jp_from_theta(self,y,dtheta):
        return float(self.s*(dtheta-np.log1p(y/self.cap)
                             +np.log1p(-self.s*y/self.SF0)))

    def binary(self,y):
        # Equality branch; callers enforce the active sign when needed.
        if y==0.:
            return dict(ell=0.,dtheta=0.,jp=0.,J2=self.kappa,x=np.full(3,self.x0),residual=0.)
        def fun(z):
            x,dx=self.occupation(*z)
            return np.array([self.gam@dx,(self.gam*self.e)@dx-self.s*y])
        def jac(z):
            x,_=self.occupation(*z);v=self.gam*x*(1-x)
            return np.array([[np.sum(v/self.e),np.sum(v)],[np.sum(v),np.sum(v*self.e)]])
        z,res=checked_root(fun,np.zeros(2),jac,tol=2e-13)
        self.max_binary_residual=max(self.max_binary_residual,res)
        x,_=self.occupation(*z);G=jac(z);w=self.cap+y;SF=1-self.s*w
        J2=self.s**2*np.linalg.inv(G)[1,1]-self.s*(1/w+self.s/SF)
        return dict(ell=float(z[0]),dtheta=float(z[1]),jp=self.jp_from_theta(y,z[1]),
                    J2=float(J2),x=x,residual=res)

    def jp(self,x):
        return self.binary(x-self.delta)['jp']

    def full_active(self,t):
        m=self.m;s=self.s
        bg=m.constrained_bg(self.delta,t)
        def unpack(z):
            u=m.u+m.T@z[:3];beta,ell,dt=z[3:6]
            x,dx=self.occupation(ell,dt)
            return u,beta,ell,dt,x,dx
        def fun(z):
            u,beta,ell,dt,x,dx=unpack(z);y=u[0]-self.cap
            if u.min()<=0 or 1-s*u[0]<=0:raise RuntimeError('Invalid density iterate.')
            jp=self.jp_from_theta(y,dt)
            return np.r_[m.station_increment(z[:3],beta)+jp*m.c,
                         m.energy_increment(z[:3])-t,
                         self.gam@dx,(self.gam*self.e)@dx-s*y]
        def jac(z):
            u,beta,ell,dt,x,dx=unpack(z);w=u[0];SF=1-s*w
            a=m.T.T@m.energy_grad(u);bg2=s*(1/w+s/SF)
            out=np.zeros((6,6))
            out[:3,:3]=m.T.T@(m.hess(u)+beta*m.HH)@m.T-bg2*np.outer(m.c,m.c)
            out[:3,3]=a;out[:3,5]=s*m.c;out[3,:3]=a;out[5,:3]=-s*m.c
            v=self.gam*x*(1-x)
            out[4,4]=np.sum(v/self.e);out[4,5]=np.sum(v)
            out[5,4]=np.sum(v);out[5,5]=np.sum(v*self.e)
            return out
        z,res=checked_root(fun,np.r_[bg['x'][:4],0.,0.],jac,tol=2e-12)
        u,beta,ell,dt,x,dx=unpack(z);rho=float(m.c@z[:3]);SF=1-s*u[0]
        tau=m.s[1:]*u[1:]/SF
        kernel=np.zeros((4,4));kernel[0,1:]=x
        kernel[1:,1:]=tau[:,None]*(1-x)
        kernel[1:,0]=(m.s[1:]-tau*(self.g-s))/self.g0
        gamma=np.r_[self.g0,self.gam];levels=np.r_[0.,self.e]
        thetas=np.r_[self.theta0+dt,np.log(tau*(1-s)/m.s[1:])]
        stat=thetas+beta*(m.K+m.W@(m.s*u))
        residual=max(np.max(abs(kernel@gamma-m.s)),np.max(abs(kernel@(gamma*levels)-m.s*u)),
                     np.max(abs(kernel.sum(axis=0)-1)),np.ptp(stat),abs(m.energy(u)-m.E-t))
        v=self.gam*x*(1-x)
        G=np.array([[np.sum(v/self.e),np.sum(v)],[np.sum(v),np.sum(v*self.e)]])
        J2=s*s*np.linalg.inv(G)[1,1]-s*(1/u[0]+s/SF)
        A=m.T.T@(m.hess(u)+beta*m.HH)@m.T+J2*np.outer(m.c,m.c)
        a=m.T.T@m.energy_grad(u);U=null_space(a[None,:]);ev=eigh(U.T@A@U,eigvals_only=True)
        ans=dict(t=t,rho=rho,u=u,beta=float(beta),ell=float(ell),J2=float(J2),
          excess=float(rho-self.delta),kernel=kernel,energy_eigenvalues=ev,
          full_KKT_residual=float(residual),equation_residual=res,
          admissible=bool(ell<0 and rho>self.delta and kernel[1:,0].min()>0),
          min_empty_free=float(kernel[1:,0].min()))
        if residual>2e-10:raise RuntimeError(f'Full KKT residual {residual}')
        return ans


def contact(model,delta):
    scale=delta**2
    z=brentq(lambda r:model.constrained_bg(delta,scale*r)['Phi_rho']/scale,-1.,1.,xtol=2e-13)
    sol=model.constrained_bg(delta,scale*z)
    return dict(delta=delta,t=scale*z,t_over_delta2=z,
                contact_curvature=sol['Phi_rhorho'],beta=sol['beta'],residual=sol['residual'],u=sol['u'])


def bg_roots(m,t,delta):
    # Two roots are required only inside the positive-offset coexistence region.
    r=abs(delta)
    fl=lambda x:m.constrained_bg(x,t)['Phi_rho']
    left=-r
    while fl(left)>=0:
        left*=2
        if left<-.03:raise RuntimeError('Stable BG root left the local audit neighborhood.')
    xf=brentq(fl,left,0.,xtol=8e-15)
    xs=brentq(fl,0.,delta,xtol=8e-15)
    out=[]
    for x in (xf,xs):
        sol=m.constrained_bg(x,t);u=sol['u'];a=m.T.T@m.energy_grad(u)
        U=null_space(a[None,:]);A=m.T.T@(m.hess(u)+sol['beta']*m.HH)@m.T
        sol['energy_eigenvalues']=eigh(U.T@A@U,eigvals_only=True)
        sol['full_stationarity_residual']=float(np.ptp(np.log(u)+sol['beta']*(m.K+m.W@(m.s*u))))
        out.append(sol)
    return out


def equal_value_case(m,delta,width,ct,order=16):
    f=ShiftedFamily(m,delta,width);tc=ct['t']
    cache={}
    def gap(ratio,details=False):
        t=ratio*tc
        free,saddle=bg_roots(m,t,delta)
        active=f.full_active(t)
        if not active['admissible']:raise RuntimeError('Wrong active branch at equal-value comparison.')
        xf=free['rho'];xa=active['rho']
        # Integrate derivatives to avoid subtracting almost equal O(1) costs.
        bgdiff=gauss_integral(lambda x:m.constrained_bg(x,t)['Phi_rho'],xf,xa,order)
        j=gauss_integral(lambda y:f.binary(y)['jp'],0.,xa-delta,order)
        val=bgdiff+j
        if details:return val,free,saddle,active,j
        return val/(abs(m.B)*delta**3)
    ratio=brentq(gap,.04,.96,xtol=1e-10)
    value,free,saddle,active,j=gap(ratio,True);t=ratio*tc
    barrier=gauss_integral(lambda x:m.constrained_bg(x,t)['Phi_rho'],free['rho'],saddle['rho'],order)
    betajump=active['beta']-free['beta'];densityjump=active['rho']-free['rho']
    reduced=m.constrained_bg(active['rho'],t)
    h=2e-4
    derivative_gap=(gap(ratio+h)-gap(ratio-h))/(2*h)*abs(m.B)*delta**3/tc
    envelope=-(active['beta']-free['beta'])
    return dict(delta=delta,width=width,gamma0=f.g0,cap=f.cap,levels=np.r_[0,f.e],gamma=np.r_[f.g0,f.gam],
                kappa_at_delta=f.kappa,kappa_at_zero=m.kappa(width),contact=ct,
                t_equal=t,equal_over_contact=ratio,t_equal_over_delta2=t/delta**2,
                equal_gap=value,equal_gap_scaled=value/(abs(m.B)*delta**3),
                free={k:v for k,v in free.items() if k!='x'},saddle={k:v for k,v in saddle.items() if k!='x'},active=active,
                density_jump=densityjump,density_jump_over_delta=densityjump/delta,
                beta_jump=betajump,beta_jump_over_delta=betajump/delta,
                barrier=barrier,barrier_over_delta3=barrier/delta**3,
                active_cost_correction=j,
                hard_reduction_density_error=float(np.max(abs(reduced['u']-active['u']))),
                equal_gap_derivative=derivative_gap,equal_gap_envelope=envelope,
                envelope_relative_error=abs(derivative_gap/envelope-1),
                max_binary_residual=f.max_binary_residual)


def derivative_coefficients(m):
    K=m.Bord;r=np.linalg.solve(K,np.r_[np.zeros(4),1.]);e=np.linalg.solve(K,np.r_[np.zeros(3),1.,0.])
    du=m.T@r[:3]
    K1=np.zeros((5,5));K1[:3,:3]=m.T.T@np.diag(-m.s*du/m.u**2)@m.T+r[3]*m.HHz
    K1[:3,3]=m.HHz@r[:3];K1[3,:3]=K1[:3,3]
    r2=-np.linalg.solve(K,K1@r);re=-np.linalg.solve(K,K1@e)
    du2=m.T@r2[:3]
    K2=np.zeros((5,5));K2[:3,:3]=m.T.T@np.diag(2*m.s*du**2/m.u**3-m.s*du2/m.u**2)@m.T+r2[3]*m.HHz
    K2[:3,3]=m.HHz@r2[:3];K2[3,:3]=K2[:3,3]
    r3=-np.linalg.solve(K,2*K1@r2+K2@r)
    return dict(L=m.L,B3=m.B,D=-re[-1],C4=-r3[-1],B3_differentiated_KKT=-r2[-1])


def main(out,quick=False):
    out.mkdir(parents=True,exist_ok=True);m=CriticalNewton();co=derivative_coefficients(m)
    Ds=[.001,.0005,.00025,.000125] if not quick else [.001]
    cases=[]
    for delta in Ds:
        ct=contact(m,delta)
        for width in [.3,.7]:
            ans=equal_value_case(m,delta,width,ct)
            L,B,D,C4=co['L'],co['B3'],co['D'],co['C4'];k=ans['kappa_at_zero']
            c2=-B/(8*L);c3=B*D/(32*L*L)-5*C4/(192*L)+3*B*B/(64*k*L)
            ans['t_equal_prediction_second']=c2*delta**2
            ans['t_equal_prediction_third']=c2*delta**2+c3*delta**3
            ans['third_order_time_error']=ans['t_equal']-ans['t_equal_prediction_third']
            ans['third_order_error_over_delta4']=ans['third_order_time_error']/delta**4
            cases.append(ans)
            print('case',delta,width,'ratio',ans['equal_over_contact'],'jump/d',ans['density_jump_over_delta'],
                  'barrier/d3',ans['barrier_over_delta3'],'KKT',ans['active']['full_KKT_residual'],flush=True)
    shape=[]
    for i,delta in enumerate(Ds):
        a,b=cases[2*i:2*i+2]
        pred=3*m.B*m.B/(64*m.L)*(1/a['kappa_at_zero']-1/b['kappa_at_zero'])
        measured=(a['t_equal']-b['t_equal'])/delta**3
        shape.append(dict(delta=delta,coefficient=measured,predicted_limit=pred,
                          relative_error=abs(measured/pred-1)))
    negative=[]
    for delta in [-.001,-.0005]:
        ct=contact(m,delta);f=ShiftedFamily(m,delta,.7)
        a=f.full_active(.5*ct['t'])
        # Regular contact on the stable BG branch, not a simultaneous fold.
        bg=m.constrained_bg(delta,ct['t']);Phi_xt=-np.linalg.solve(np.block([
           [m.T.T@(m.hess(bg['u'])+bg['beta']*m.HH)@m.T,(m.T.T@m.energy_grad(bg['u']))[:,None],m.c[:,None]],
           [(m.T.T@m.energy_grad(bg['u']))[None,:],np.zeros((1,2))],
           [m.c[None,:],np.zeros((1,2))]]),np.r_[np.zeros(3),1.,0.])[-1]
        negative.append(dict(delta=delta,contact=ct,active_at_half_contact=a,
                  free_contact_response=-Phi_xt/bg['Phi_rhorho'],
                  active_contact_response=-Phi_xt/(bg['Phi_rhorho']+f.kappa)))
    # Independent quadrature-order check at one representative equality point.
    representative=cases[-1]
    recheck=equal_value_case(m,representative['delta'],representative['width'],representative['contact'],order=24)
    qcheck=dict(delta=representative['delta'],width=representative['width'],
                t_equal_difference=recheck['t_equal']-representative['t_equal'],
                barrier_relative_difference=abs(recheck['barrier']/representative['barrier']-1))
    result=dict(description=__doc__,versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__),
         unchanged_Newton_model=dict(s=m.s,u_star=m.u,K=m.K,W=m.W,beta_star=m.beta,E_star=m.E),
         coefficients=co,asymptotic_limits=dict(equal_contact_ratio=.25,jump_over_delta=1.5,
                     barrier_over_delta3=-m.B/12,beta_jump_over_delta=-1.5*m.L),
         cases=cases,shape_difference=shape,negative_offsets=negative,quadrature_check=qcheck,
         limitations=['Finite-cell static model only','Same deliberately constructed Newton critical model as preceding audit',
                      'No kinetic-energy retuning in this unfolding','Comparisons are local minima, not global equilibrium certification',
                      'No Vlasov dynamics, switching times or physical thermal-phase identification',
                      'No interval arithmetic or continuum/cell refinement experiment'])
    (out/'results.json').write_text(json.dumps(serial(result),ensure_ascii=False,indent=2)+'\n')
    summary=dict(coefficients=co,limits=result['asymptotic_limits'],shape=shape,quadrature_check=qcheck,
       cases=[{k:c[k] for k in ['delta','width','gamma0','t_equal','equal_over_contact','density_jump_over_delta','beta_jump_over_delta',
                               'barrier_over_delta3','third_order_error_over_delta4','equal_gap_scaled','envelope_relative_error']} for c in cases],
       max_full_KKT_residual=max(c['active']['full_KKT_residual'] for c in cases),
       max_reduction_error=max(c['hard_reduction_density_error'] for c in cases))
    (out/'summary.json').write_text(json.dumps(serial(summary),ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(serial(summary),ensure_ascii=False,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,default=Path('results'))
    p.add_argument('--quick',action='store_true');a=p.parse_args();main(a.output_dir,a.quick)
