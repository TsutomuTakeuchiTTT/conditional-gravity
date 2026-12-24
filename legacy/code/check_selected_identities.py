#!/usr/bin/env python3
"""Selected, model-internal algebra checks for Japanese draft v0.3.

This is not a full theorem audit, dynamical test, or rerun of Newton equilibria.
Dependencies: sympy, numpy, scipy.
"""
from pathlib import Path
import json
import sympy as sp
import numpy as np
from scipy.optimize import root
from scipy.special import softmax


def check() -> dict:
    # 1. Capacity coefficient from the binary moment Hessian, independently
    #    subtracting the BG second derivative at the contact density.
    s, g, c, a = sp.symbols('s g c a', positive=True)
    mu = g*c
    v = (s/g)*(1-s/g)
    G = mu*v*sp.Matrix([[g*a, g], [g, mu]])
    eq_curvature = s*s*G.inv()[1,1]
    bg_curvature = s/(mu*c) + s*s/(mu*(mu-s*c))
    kappa = s/(c*(c*a-1)*(mu-s*c))
    cap_residual = sp.factor(eq_curvature-bg_curvature-kappa)
    assert cap_residual == 0

    # 2. Recompute the equal-cost expansion from the stationary points of
    #    L t x + B x^3/6 + D t x^2/2 + C4 x^4/24 + k/2 (x-delta)^2
    #    on the active side. No coefficient from the manuscript is used
    #    to select the stationary-point corrections.
    delta, L, B, D, C4, k = sp.symbols('delta L B D C4 k', nonzero=True)
    a2, a3, xf2, xa2 = sp.symbols('a2 a3 xf2 xa2')
    t, x = sp.symbols('t x')
    phi = L*t*x+B*x**3/6+D*t*x*x/2+C4*x**4/24
    xf = -delta/2+xf2*delta**2
    xa = delta+xa2*delta**2
    tt = a2*delta**2+a3*delta**3
    eqF2 = sp.expand(sp.diff(phi,x).subs({t:tt,x:xf})).coeff(delta,2)
    a2_value = sp.solve(eqF2,a2)[0]
    eqA2 = sp.expand((sp.diff(phi,x)+k*(x-delta)).subs({t:tt,x:xa})).coeff(delta,2)
    xa2_value = sp.solve(eqA2.subs(a2,a2_value),xa2)[0]
    gap = sp.expand(phi.subs({t:tt,x:xa})+k*(xa-delta)**2/2-phi.subs({t:tt,x:xf}))
    gap3 = sp.simplify(gap.coeff(delta,3).subs(a2,a2_value))
    gap4 = sp.factor(gap.coeff(delta,4).subs({a2:a2_value,xa2:xa2_value}))
    a3_value = sp.factor(sp.solve(gap4,a3)[0])
    a3_manuscript = B*D/(32*L**2)-5*C4/(192*L)+3*B**2/(64*k*L)
    a3_residual = sp.factor(a3_value-a3_manuscript)
    assert gap3 == 0 and a3_residual == 0
    assert xf2 not in gap4.free_symbols

    # 3. A genuine disjoint-support mixed Hessian witness, in the existing
    #    finite V kernel setup. This is not a gravitational equilibrium.
    ss = np.array([.12,.23,.31,.34])
    ee = np.array([0.,1.,2.7,4.2])
    gg = np.array([.35,.18,.25,.22])
    theta = np.array([.45,-.2,.1,0.])
    def kernel(lam):
        return softmax(np.log(ss)[None,:]+lam[None,:]+ee[:,None]*theta[None,:],axis=1)
    sol=root(lambda z: (gg@kernel(np.r_[z,0.])-ss)[:-1], np.zeros(3),tol=1e-12)
    kk=kernel(np.r_[sol.x,0.])
    residual=float(np.max(np.abs(gg@kk-ss)))
    if residual>1e-11:
        raise RuntimeError(f'Volume constraints failed: {residual}')
    cov=lambda p: np.diag(p)-np.outer(p,p)
    blocks=[sum(ga*ev**r*cov(ka)[:-1,:-1] for ga,ev,ka in zip(gg,ee,kk)) for r in range(3)]
    S=blocks[2]-blocks[1]@np.linalg.solve(blocks[0],blocks[1])
    H=np.diag(ss[:-1])@np.linalg.solve(S,np.diag(ss[:-1]))
    T=np.zeros((4,3)); T[:3]=np.eye(3); T[3]=-ss[:3]/ss[3]
    dc=np.array([1.,-ss[0]/ss[1],0.]); ec=np.array([0.,0.,1.])
    df=T@dc; ef=T@ec
    mixed=float(dc@H@ec)
    cosine=mixed/float(np.sqrt((dc@H@dc)*(ec@H@ec)))
    # Independent finite differences of the minimized nonlinear KL values.
    mu_num = float(gg@ee)
    base_u = (gg*ee)@kk/ss
    y0=np.r_[sol.x,theta[:-1]]
    def value_at(u):
        def equations(y):
            kval=softmax(np.log(ss)[None,:]+np.r_[y[:3],0.][None,:]
                         +ee[:,None]*np.r_[y[3:],0.][None,:],axis=1)
            return np.r_[(gg@kval-ss)[:3],(((gg*ee)@kval)-ss*u)[:3]]
        solved=root(equations,y0,tol=1e-12)
        if np.max(np.abs(equations(solved.x)))>2e-12:
            raise RuntimeError('Mixed-difference KKT solve failed')
        kval=softmax(np.log(ss)[None,:]+np.r_[solved.x[:3],0.][None,:]
                     +ee[:,None]*np.r_[solved.x[3:],0.][None,:],axis=1)
        return float(np.sum(gg[:,None]*kval*np.log(kval/ss)))
    fd=[]
    for h in [.004,.002,.001]:
        vals={(i,j):value_at(base_u+h*(i*df+j*ef)) for i in [-1,1] for j in [-1,1]}
        mix_fd=(vals[1,1]-vals[1,-1]-vals[-1,1]+vals[-1,-1])/(4*h*h)
        fd.append({'h':h,'mixed_difference':mix_fd,'absolute_error':abs(mix_fd-mixed)})
    assert np.max(np.abs(df*ef))<1e-14
    assert np.max(np.abs([ss@df,ss@ef]))<1e-14
    return {
        'scope':'Selected algebraic identities and one finite conditional V-kernel check. Not a full proof audit, Newton equilibrium rerun, or dynamical validation.',
        'capacity_kappa_symbolic_residual':str(cap_residual),
        'equal_cost_leading_coefficient':str(a2_value),
        'equal_cost_cubic_coefficient':str(a3_value),
        'equal_cost_cubic_formula_residual':str(a3_residual),
        'equal_cost_order_delta3_cost_difference':str(gap3),
        'disjoint_mixed_fisher':{
            's':ss.tolist(),'e':ee.tolist(),'gamma':gg.tolist(),
            'theta':theta.tolist(),'lambda':np.r_[sol.x,0.].tolist(),
            'u':((gg*ee)@kk/ss).tolist(),
            'density_direction_d':df.tolist(),'density_direction_e':ef.tolist(),
            'volume_constraint_residual':residual,
            'mixed_hessian':mixed,'normalized_mixed_hessian':cosine,
            'nonlinear_value_cross_difference':fd,
            'interpretation':'A nonzero mixed Hessian between disjoint-supported mass-preserving density directions cannot be generated by a cell-separable trace-form on that mass hyperplane.'
        }
    }

if __name__=='__main__':
    report=check()
    path=Path(__file__).with_name('selected_identity_results.json')
    path.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2,ensure_ascii=False))
