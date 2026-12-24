"""Newtonian finite cells. Use mp.dps >= 45 and decimal strings for inputs.
Units G=M=R=mu=1. Cell indices are zero based.
"""
from mpmath import mp as m
import numpy as np
from scipy.linalg import null_space

vec = m.matrix
dot = m.fdot


def newton(system, y, iterations=28):
    """Solve a square system with analytic Jacobian near a supplied branch."""
    y = vec(y)
    for _ in range(iterations):
        f, jac = system(y)
        if m.norm(f, m.inf) < m.eps**m.mpf('.80'):
            return y
        y -= m.lu_solve(jac, f)
    raise ArithmeticError("Local Newton iteration failed")


def shells(edges):
    r = list(map(m.mpf, edges))
    if r[0] != 0 or any(b <= a for a,b in zip(r, r[1:])):
        raise ValueError("Use increasing edges starting at zero")
    n = len(r)-1
    W, vol = m.zeros(n), m.zeros(n,1)
    for i,(a,b) in enumerate(zip(r, r[1:])):
        v = b**3-a**3
        vol[i] = v/r[-1]**3
        W[i,i] = -6*((b**5-a**5)/5-a**3*(b*b-a*a)/2)/v**2
        for j in range(i):
            W[i,j] = W[j,i] = -3*(b*b-a*a)/(2*v)
    return vol, W


def product_grid(r, v):
    """Spherical position and speed cells. Speed index runs fastest."""
    s,W = shells(r)
    v = list(map(m.mpf, v))
    q,_ = shells(v)
    K = [m.mpf('.3')*(b**5-a**5)/(b**3-a**3) for a,b in zip(v,v[1:])]
    n = len(q)
    return Model(vec([a*b for a in s for b in q]),
                 vec(K*len(s)), vec(np.repeat(np.repeat(W.tolist(),n,0),n,1).tolist()))


def levels(c,d):
    e = vec([c-d,c,c+d])
    if c <= 1 or c <= d or d <= 0:
        raise ValueError('Positive levels and a nonzero empty fraction required')
    w = vec([x*y/(4*c) for x,y in zip(e,[1,2,1])])
    return e,w


def curvature(s,c,d):
    e,w = levels(c,d)
    chi = c*c*sum(wi/ei**2 for ei,wi in zip(e,w))-1
    return s/(c*chi*(1-s*c))


def pool(z, e, w):
    """Active masses and volumes, their Jacobian, and active kernels.
    z contains intercepts followed by coefficients of 1/e.
    The reference class pools all inactive cells.
    """
    k = len(z)//2
    y,J,Q = m.zeros(2*k,1),m.zeros(2*k),m.zeros(k,len(e))
    for a,ea in enumerate(e):
        v = vec([m.exp(z[i]+z[k+i]/ea) for i in range(k)])
        v /= 1+sum(v)
        Q[:,a] = v
        B = w[a]*(m.diag(list(v))-v*v.T)
        for i in [0,1]:
            y[i*k:(i+1)*k,:] += w[a]*v/ea**i
            for j in [0,1]:
                J[i*k:(i+1)*k,j*k:(j+1)*k] += B/ea**(i+j)
    return y,J,Q


class Model:
    """Dense local solver. Supply a fixed active set and a nearby seed."""
    def __init__(self,s,K,W):
        self.s,self.K,self.W = vec(s),vec(K),vec(W)
        self.n = len(self.s)
        if abs(sum(self.s)-1)>m.sqrt(m.eps) or min(self.s)<=0:
            raise ValueError("Cell volume weights must sum to unity")

    def energy(self,p):
        return dot(p,self.K+self.W*p/2)

    def system(self,y,E=None,active=(),law=None,fix=None):
        """Unknowns are p, alpha, beta, optional pool logits or Phi_x.
        fix=(cell, density) with E=None parametrizes the BG branch.
        With E supplied it gives the doubly constrained BG minimum.
        """
        n,s,W = self.n,self.s,self.W
        k = len(active)
        p,alpha,beta = y[:n],y[n],y[n+1]
        h = self.K+W*p
        if min(p)<=0 or (k and fix is not None):
            raise ValueError('Positive masses required. Use fix on the BG map only.')
        f,J = m.zeros(len(y),1),m.zeros(len(y))
        f[:n,:] = vec([m.log(p[i]/s[i])+alpha for i in range(n)])+beta*h
        J[:n,:n] = m.diag([1/pi for pi in p])+beta*W
        f[n] = sum(p)-1
        for i in range(n):
            J[i,n] = J[n,i] = 1
            J[i,n+1] = h[i]
            J[n+1,i] = h[i] if E is not None else 0
        if E is not None:
            f[n+1] = self.energy(p)-E
        if fix is not None:
            j,u = fix
            f[len(y)-1] = p[j]/s[j]-u
            J[len(y)-1,j] = 1/s[j]
            if E is not None:
                f[j] -= y[len(y)-1]/s[j]
                J[j,len(y)-1] = -1/s[j]
        if k:
            a = n+2
            z = y[a:]
            v,B,_ = pool(z,*law)
            pf = 1-sum(p[i] for i in active)
            J[a:,a:] = B
            for l,i in enumerate(active):
                f[i] += z[l]-m.log(p[i]/pf)
                J[i,i] -= 1/p[i]
                for j in active:
                    J[i,j] -= 1/pf
                J[i,a+l] = 1
                f[a+l],f[a+k+l] = v[l]-p[i],v[k+l]-s[i]
                J[a+l,i] = -1
        return f,J

    def seed(self,y,active):
        pf = 1-sum(y[i] for i in active)
        return vec(list(y[:self.n+2])+[m.log(y[i]/pf) for i in active]+[0]*len(active))

    def solve(self,y,**kwargs):
        return newton(lambda q:self.system(q,**kwargs),y)

    def cost(self,y,active=(),law=None):
        """Full conditional KL evaluated directly in the joint kernel."""
        p,s,n = y[:self.n],self.s,self.n
        if not active:
            return sum(a*m.log(a/b) for a,b in zip(p,s))
        Q = self.kernel(y,active,law)
        return sum(law[1][j]*Q[i,j]*m.log(Q[i,j]/s[i])
                   for i in range(n) for j in range(Q.cols))

    def kernel(self,y,active,law):
        e,w = law
        n = self.n
        Q = m.zeros(n,len(e))
        if active:
            qa = pool(y[n+2:],e,w)[2]
            for l,i in enumerate(active):
                Q[i,:] = qa[l,:]
        pf = 1-sum(y[i] for i in active)
        for j in range(len(e)):
            rest = 1-sum(Q[:,j])
            for i in range(n):
                if i not in active:
                    Q[i,j] = rest*y[i]/pf
        return Q

    def diagnostics(self,y,E,active,law):
        """Check feasibility, stationarity and Hessian in density coordinates."""
        n,s = self.n,self.s
        f,J = self.system(y,E,active,law)
        H = J[:n,:n]
        if active:
            a = n+2
            H -= J[:n,a:]*m.inverse(J[a:,a:])*J[a:,:n]
        S = m.diag(list(s))
        H = S*H*S
        tangent = np.array([list(s),list(S*(self.K+self.W*y[:n]))],float)
        def spectrum(A):
            T = null_space(A)
            return np.linalg.eigvalsh(T.T@np.array(H.tolist(),float)@T)
        e,w = law
        Q = self.kernel(y,active,law)
        empty = s-Q*vec([a/b for a,b in zip(w,e)])
        err = max(m.norm(f,m.inf),m.norm(Q*w-y[:n],m.inf),
                  abs(sum(empty)-1+sum(a/b for a,b in zip(w,e))),
                  max(abs(sum(Q[:,j])-1) for j in range(len(e))),
                  max([abs(empty[i]) for i in active]+[0]))
        slack = min(empty[i]/s[i] for i in range(n) if i not in active)
        if slack < -m.sqrt(m.eps) or (active and max(y[n+2+len(active):])>m.sqrt(m.eps)):
            raise ValueError("Inconsistent capacity set")
        return err,slack,spectrum(tangent),spectrum(tangent[:1])
