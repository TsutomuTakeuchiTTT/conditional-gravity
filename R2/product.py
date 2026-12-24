"""Spherical product cells. The exponential tilt acts on cell (0,0) only."""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='1'
from mpmath import mp as m
from model import shells,levels,newton
from types import SimpleNamespace
import numpy as np
from scipy.linalg import null_space
M=m.mpf
def logit(p):return m.log(p/(1-p))

class Grid:
    def __init__(self,n,v,V):
        self.n,self.v,self.V=n,v,M(str(V))
        r=[M(i)/n for i in range(n+1)]
        s,W=shells(r)
        self.s=list(s)
        self.W=W
        self.B=[3*(b*b-a*a)/(2*(b**3-a**3)) for a,b in zip(r,r[1:])]
        self.D=[-W[i,i] for i in range(n)]
        self.w=[M((i+1)**3-i**3)/v**3 for i in range(v)]
        self.k=[M('.3')*(self.V/v)**2*((i+1)**5-i**5)/((i+1)**3-i**3) for i in range(v)]
        self.S=s[0]*self.w[0]
        self.vol=np.outer(np.array(self.s,float),np.array(self.w,float)).ravel()
        self.Wfull=np.repeat(np.repeat(np.array(W.tolist(),float),v,0),v,1)

    def state(self,a,b=0):
        # a=log(beta*rho_0), b=log of the central velocity normalization relative to BG
        B,D,s=self.B,self.D,self.s
        y=[s[0]*m.exp(a)]
        ya,yb=[y[0]],[M(0)]
        cum=ca=cb=M(0)
        for i in range(1,self.n):
            j=i-1
            H,G,T=B[j]-B[i],D[j]-B[i],B[i]-D[i]
            A=s[i]/s[j]*y[j]*m.exp(-cum*H-y[j]*G-(b if j==0 else 0))
            yi=m.lambertw(A*T).real/T
            fac=yi/(1+yi*T)
            ya.append(fac*((1/y[j]-G)*ya[j]-H*ca))
            yb.append(fac*((1/y[j]-G)*yb[j]-H*cb-(1 if j==0 else 0)))
            cum+=y[j];ca+=ya[j];cb+=yb[j]
            y.append(yi)
        beta=sum(y);bp=[sum(ya),sum(yb)]
        P=[u/beta for u in y]
        Z=[t*m.exp(-beta*k) for t,k in zip(self.w,self.k)]
        norm=sum(Z); z=[u/norm for u in Z]
        f=m.exp(b)
        r=1-(1-z[0])/f
        if r<=0:raise ArithmeticError('Nonpositive central velocity probability')
        p=P[0]*r
        eta=m.log(z[0]/(r*f))
        mean=m.fdot(z,self.k)
        var=sum(u*(k-mean)**2 for u,k in zip(z,self.k))
        potential=[];cum=M(0);outer=m.fdot(B,P)
        for i,t in enumerate(P):
            outer-=B[i]*t
            potential.append(-B[i]*cum-D[i]*t-outer)
            cum+=t
        g=m.fdot(P,potential)
        E=g/2+mean+P[0]*(1-1/f)*(self.k[0]-mean)
        dE=[];dp=[];de=[]
        for j,der in enumerate((ya,yb)):
            dz=z[0]*(mean-self.k[0])*bp[j]
            dr=dz/f+j*(1-r)
            dP=(der[0]-bp[j]*P[0])/beta
            dp.append(dP*r+P[0]*dr)
            de.append(dz/z[0]-dr/r-j)
            dE.append((m.fdot(der,potential)-bp[j]*g)/beta
                      -var*bp[j]*(1-P[0]*(1-1/f))+(dP*(1-1/f)+P[0]*j/f)*(self.k[0]-mean))
        alpha=-m.log(p/self.S)-beta*(potential[0]+self.k[0])-eta
        # BG cost by summing the log stationarity relation
        cost=-alpha-beta*(E+g/2)-p*eta
        return SimpleNamespace(a=a,b=b,p=p,P=P,r=r,z=z,eta=eta,alpha=alpha,beta=beta,
          phi=potential,E=E,u=p/self.S,cost=cost,dE=dE,dp=dp,de=de,bp=bp)

    def fold(self,start):
        a=m.findroot(lambda x:self.state(x).dE[0],(M(str(start))-.002,M(str(start))+.002),tol=m.eps**M('.85'))
        F=self.state(a)
        F.xp=F.dp[0]/self.S
        F.Epp=m.diff(lambda t:self.state(t).dE[0],a)
        F.L=-F.bp[0]/F.xp
        F.B3=-F.L*F.Epp/F.xp**2
        assert F.xp>0 and F.L>0 and F.Epp>0
        self.F=F
        return F

    def bg_at(self,x,energy=None):
        F=self.F
        def ev(y):
            t=self.state(y[0])
            return (m.matrix([t.u-F.u-x]),m.matrix([[t.dp[0]/self.S]])) if energy is None else (m.matrix([t.E-energy]),m.matrix([[t.dE[0]]]))
        return self.state(newton(ev,[F.a+x/F.xp])[0])

    def pair(self,c,d,E,seed=None):
        F=self.F
        delta=c-F.u
        e,w=levels(c,d)
        def ev(x,output=False):
            f=self.state(x[0]); a=self.state(x[1],x[2])
            z,h=x[3],x[4]
            p=a.p
            Q=[1/(1+m.exp(-z-h/t)) for t in e]
            ia,ib,ic=[sum(wi*q*(1-q)/t**j for t,wi,q in zip(e,w,Q)) for j in range(3)]
            corr=z*p+h*self.S+sum(wi*m.log(1-q) for wi,q in zip(w,Q))-p*m.log(p)-(1-p)*m.log(1-p)
            R=[f.E-a.E,a.eta-z+logit(p),m.fdot(Q,w)-p,sum(q*wi/t for q,wi,t in zip(Q,w,e))-self.S]
            R.append(a.cost+corr-f.cost if E is None else f.E-E)
            if output:
                a.zeta,a.h,a.corr,a.curv=z,h,corr,ic/(ia*ic-ib**2)-1/(p*(1-p))
                return f,a,max(map(abs,R)),x
            J=m.zeros(5)
            J[0,0]=f.dE[0]
            J[1,3]=-1
            J[2,3]=ia;J[2,4]=J[3,3]=ib;J[3,4]=ic
            for j in range(2):
                J[0,j+1]=-a.dE[j]
                J[1,j+1]=a.de[j]+a.dp[j]/(p*(1-p))
                J[2,j+1]=-a.dp[j]
                J[4,j+1]=-a.beta*a.dE[j]-R[1]*a.dp[j]
            J[4,0]=f.beta*f.dE[0]
            J[4,3]=-R[2]; J[4,4]=-R[3]
            if E is not None:
                J[4,:]=m.zeros(1,5);J[4,0]=f.dE[0]
            return m.matrix(R),J
        if seed is None:
            seed=[F.a-delta/(2*F.xp),F.a+delta/F.xp,0,logit(c*self.S),0]
        x=newton(ev,seed)
        f,a,res,x=ev(x,True)
        s=self.bg_at(delta/2,energy=f.E)
        assert f.u<F.u<s.u<c<a.u and a.h<0
        return f,s,a,res,x

    def masses(self,o):
        p=[P*z for P in o.P for z in o.z]
        for j in range(self.v):p[j]*=m.exp(-o.b)
        p[0]=o.p
        return p

    def spectrum(self,o):
        p=np.array(self.masses(o),float)
        e=np.repeat(np.array(o.phi,float),self.v)+np.tile(np.array(self.k,float),self.n)
        q=np.sqrt(p)
        T=null_space(np.array([q,q*e]))
        H=np.eye(len(p))+float(o.beta)*np.outer(q,q)*self.Wfull
        H[0,0]+=p[0]*float(getattr(o,'curv',0))
        return np.linalg.eigvalsh(T.T@H@T)

if __name__=='__main__':
    m.dps=42
    G=Grid(24,4,1.5)
    F=G.fold(6.98)
    print(F.u,F.E,F.L,F.B3,G.spectrum(F)[:3])
    for eps in ['.001','.01']:
        c=F.u*(1+M(eps))
        C=G.bg_at(c-F.u)
        for r in ('.25','.6'):
            f,s,a,res,x=G.pair(c,c*M(r),None)
            print(eps,r,float((f.E-F.E)/(C.E-F.E)),float((a.u-f.u)/(c-F.u)),float(a.h),float(res),[G.spectrum(o)[0] for o in (f,s,a)])
