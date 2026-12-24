"""Dual equations for the joint particle probabilities. No expanded phase-space Hessian."""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import numpy as np
from scipy.linalg import eigvalsh,solve,solve_banded
from scipy.special import logsumexp,lambertw
from types import SimpleNamespace as NS

class Grid:
    def __init__(self,n,v,c=1720,d=430,V=1.5):
        self.n,self.v,self.V,self.c,self.d=n,v,V,c,d
        r=np.arange(n+1,dtype=np.longdouble)/n
        a,r=r[:-1],r[1:];s=r**3-a**3
        B=1.5*(r*r-a*a)/s;D=6*((r**5-a**5)/5-a**3*(r*r-a*a)/2)/s**2
        self.B,self.D,self.s=map(lambda x:np.asarray(x,float),(B,D,s))
        self.W=-np.minimum.outer(self.B,self.B)
        np.fill_diagonal(self.W,-self.D)
        j=np.arange(v+1,dtype=float)
        self.t=np.diff(j**3)/v**3;self.K=0.3*(V/v)**2*np.diff(j**5)/np.diff(j**3)
        self.S=np.outer(self.s,self.t)
        self.e=c+np.array([-d,0,d],float)
        self.gamma=np.array([.25,.5,.25])/c
        self.w=self.gamma*self.e;self.u=c/self.e
        self.nx=n+4
        self.chol=np.linalg.cholesky(-self.W)
    def bg(self,a):
        y=np.empty(self.n);y[0]=self.s[0]*np.exp(a)
        cum=0.
        for i in range(1,self.n):
            A=y[i-1]*self.s[i]/self.s[i-1]*np.exp(-(self.B[i-1]-self.B[i])*cum-(self.D[i-1]-self.B[i])*y[i-1])
            T=self.B[i]-self.D[i]
            y[i]=lambertw(T*A).real/T;cum+=y[i-1]
        b=sum(y);phi=self.W@(y/b)
        l=np.log(y[0]/(b*self.s[0]))+b*phi[0]-np.log(self.t@np.exp(-b*self.K))
        return np.r_[-b*phi,np.full(3,l),b]
    def evaluate(self,x,control='theta',target=0.,details=False):
        n=self.n;g=x[:n];l=x[n:n+3];b=x[-1]
        # relative unconstrained filling; active cells solve for H>=0
        logu=g[:,None]-b*self.K
        L=np.log(self.gamma)+l;L0=logsumexp(L)
        theta=logu+L0;mask=theta>0
        R=np.exp(logu[:,:,None]+l)
        mu=self.S[:,:,None]*R*self.w
        T=np.zeros_like(mu);H=np.empty(0)
        if mask.any():
            a=theta[mask]
            H=a/(self.u@np.exp(L-L0))
            for _ in range(20):
                q=np.exp(a[:,None]+(L-L0)-H[:,None]*self.u)
                t=q.sum(1)
                step=np.log(t)*t/(q@self.u)
                H+=step
                if np.max(abs(step)/(1+abs(H)))<2e-15:break
            R[mask]=q/self.gamma
            m=self.S[mask,None]*q*self.e
            mu[mask]=m
            z=m*self.u
            T[mask]=z/np.sqrt(z@self.u)[:,None]
        P=mu.sum((1,2));phi=self.W@P;en=phi[:,None]+self.K
        E=P@phi/2+mu.sum((0,2))@self.K
        # T is the normalized column removed by each active volume equation
        Tsum=T.sum(2)
        U=mu-T*Tsum[:,:,None]; A=U.sum(2)
        D=U.sum(1);C=np.diag(mu.sum((0,1)))-T[mask].T@T[mask]
        J=np.empty((n+4,n+4))
        J[:n,:n]=b*self.W*A.sum(1)[None,:]+np.eye(n)
        J[:n,n:n+3]=b*self.W@D
        J[:n,-1]=phi-b*self.W@(A@self.K)
        J[n:n+3,:n]=D.T;J[n:n+3,n:n+3]=C
        J[n:n+3,-1]=-self.K@U.sum(0)
        J[n:n+3]/=self.w[:,None]
        F=np.r_[g+b*phi,mu.sum((0,1))/self.w-1,0.]
        if control=='theta':
            J[-1]=0;J[-1,0]=1;J[-1,n:n+3]=np.exp(L-L0);J[-1,-1]=-self.K[0]
            F[-1]=theta[0,0]-target
        elif control=='E':
            F[-1]=E-target
            J[-1,:n]=(en*A).sum(1)
            J[-1,n:n+3]=np.einsum('ij,ijk->k',en,U)
            J[-1,-1]=-np.sum(en*A*self.K)
        else:raise ValueError(control)
        if not details:return F,J
        cost=np.sum(mu*np.log(R))
        M=mu.sum(2);p=M/self.S
        return NS(**locals())
    def system(self,x,control,target):
        # Free table is separable, so only active entries must be expanded.
        n=self.n;g=x[:n];l=x[n:n+3];b=x[-1]
        L=np.log(self.gamma)+l;L0=logsumexp(L)
        t0=g+L0
        row=np.flatnonzero(t0>b*self.K[0])
        ii,jj=np.where(t0[row,None]>b*self.K)
        i=row[ii];j=jj
        a=t0[i]-b*self.K[j]
        Z=self.t*np.exp(-b*self.K); X=self.s*np.exp(g)
        w=self.w*np.exp(l);sw=sum(w)
        D=X[:,None]*((Z.sum())*w)
        Av=D.sum(1);P=Av.copy()
        Kmean=Z@self.K;K2=Z@(self.K**2)
        AK=X*sw*Kmean
        MK=AK.copy();CK=X.sum()*Kmean*w
        AK2=X.sum()*K2*sw
        C=np.zeros((3,3));level=X.sum()*sum(Z)*w
        if len(a):
            H=a/(self.u@np.exp(L-L0))
            for _ in range(20):
                q=np.exp(a[:,None]+(L-L0)-H[:,None]*self.u)
                t=q.sum(1)
                step=np.log(t)*t/(q@self.u)
                H+=step
                if np.max(abs(step)/(1+abs(H)))<2e-15:break
            m=self.S[i,j,None]*q*self.e
            z=m*self.u
            T=z/np.sqrt(z@self.u)[:,None]
            dm=m-(X[i]*Z[j])[:,None]*w
            level+=dm.sum(0)
            C-=T.T@T
            U=dm-T*T.sum(1)[:,None]
            A=U.sum(1)
            pk=dm.sum(1);K=self.K[j]
            def agg(v):return np.bincount(i,v,minlength=n)
            P+=agg(pk);MK+=agg(pk*K)
            Av+=agg(A);AK+=agg(A*K)
            for h in range(3):D[:,h]+=agg(U[:,h])
            CK+=K@U;AK2+=(K*K)@A
        C+=np.diag(level)
        def grav(y):
            if y.ndim==1:return -self.B*(np.cumsum(y)-y)-np.cumsum((self.B*y)[::-1])[::-1]+(self.B-self.D)*y
            return np.stack([grav(t) for t in y.T],axis=1)
        phi=grav(P);E=MK.sum()+P@phi/2
        J0=np.c_[b*grav(D),phi-b*grav(AK)]
        J1=np.empty((4,n+4))
        J1[:3,:n]=D.T;J1[:3,n:n+3]=C;J1[:3,-1]=-CK;J1[:3]/=self.w[:,None]
        F=np.r_[g+b*phi,level/self.w-1,0.]
        if control=='theta':
            J1[-1]=0;J1[-1,0]=1;J1[-1,n:n+3]=np.exp(L-L0);J1[-1,-1]=-self.K[0]
            F[-1]=t0[0]-b*self.K[0]-target
        elif control=='E':
            F[-1]=E-target
            J1[-1,:n]=Av*phi+AK;J1[-1,n:n+3]=phi@D+CK;J1[-1,-1]=-phi@AK-AK2
        else:raise ValueError(control)
        return F,(Av,b,J0,J1),E
    def lin(self,J,rhs):
        Av,b,J0,J1=J;n=self.n
        if n<=128:
            return solve(np.vstack([np.c_[np.eye(n)+b*self.W*Av,J0],J1]),rhs,check_finite=False)
        # -W=Q-diag(B-D), Q_ij=min(B_i,B_j); premultiply with tridiagonal inverse.
        U=1+b*(self.B-self.D)*Av
        h=1/(self.B-np.r_[self.B[1:],0.])
        diag=h+np.r_[0.,h[:-1]]
        v=np.c_[rhs[:n],J0]
        d=diag[:,None]*v
        d[1:]-=h[:-1,None]*v[:-1];d[:-1]-=h[:-1,None]*v[1:]
        band=np.zeros((3,n));band[1]=diag*U-b*Av
        band[0,1:]=-h[:-1]*U[1:];band[2,:-1]=-h[:-1]*U[:-1]
        z=solve_banded((1,1),band,d,check_finite=False)
        T=J1[:,:n]@z
        dl=solve(J1[:,n:]-T[:,1:],rhs[n:]-T[:,0],check_finite=False)
        return np.r_[z[:,0]-z[:,1:]@dl,dl]
    def solve(self,x,target,control='theta',tol=6e-13):
        x=x.copy()
        F,J,_=self.system(x,control,target)
        for step in range(32):
            err=max(abs(F))
            if err<tol:return x
            dx=self.lin(J,F)
            for k in range(14):
                y=x-dx*.5**k
                if y[-1]>0 and np.max(abs(y[:-1]))<600:
                    new=self.system(y,control,target)
                    if max(abs(new[0]))<err:break
            else:raise ArithmeticError(('stalled',err,target))
            x=y;F,J,_=new
        raise ArithmeticError(('iterations',err,target))
    def diagnostics(self,x):
        o=self.evaluate(x,details=True)
        C=np.zeros((4,4));C[:3,:3]=o.C
        C[:3,3]=C[3,:3]=np.einsum('ijk,ij->k',o.U,o.en)
        C[3,3]=np.sum(o.A*o.en**2)
        B=np.c_[o.D,(o.A*o.en).sum(1)]
        L=np.sqrt(o.b)*self.chol
        def ev(j):
            T=np.diag(o.A.sum(1))-B[:,:j]@solve(C[:j,:j],B[:,:j].T,assume_a='pos')
            return 1-eigvalsh(L.T@T@L,subset_by_index=[self.n-4,self.n-1])[::-1]
        vals=ev(4);free=~o.mask
        err=max(max(abs(o.F[:-1])),max(abs(np.einsum('ijk,k->ij',o.R,self.gamma)[o.mask]-1),default=0))
        return dict(theta=o.theta[0,0],E=o.E,beta=o.b,cost=o.cost,peak=o.p[0,0],count=int(o.mask.sum()),
                  volume=self.S[o.mask].sum(),mass=o.M[o.mask].sum(),shells=int(o.mask.any(1).sum()),speeds=int(o.mask.any(0).sum()),
                  edge=o.theta[free].max(),minH=min(o.H,default=0.),err=err,
                  ev=vals[0],ev2=vals[1],negative=int(sum(vals<0)),canonical=ev(3)[0])
    def theta(self,x):
        return x[0]-x[-1]*self.K[0]+logsumexp(x[self.n:-1]+np.log(self.gamma))
    def cost(self,x):
        # Moment form at a solution with normalized level columns
        b=x[-1];g=x[:self.n];l=x[self.n:-1]
        L=np.log(self.gamma)+l;L0=logsumexp(L)
        a=g[:,None]-b*self.K+L0
        mask=a>0
        h=a[mask].copy()
        for _ in range(14):
            q=np.exp(a[mask,None]+(L-L0)-h[:,None]*self.u)
            t=q.sum(1)
            dh=np.log(t)*t/(q@self.u)
            h+=dh
            if max(abs(dh),default=0)<5e-15:break
        p=self.S*np.exp(a-L0)*(self.w@np.exp(l))
        p[mask]=self.S[mask]*(q@self.e)
        return np.sum(p*(a-L0))+self.w@l-self.c*(self.S[mask]@h)
