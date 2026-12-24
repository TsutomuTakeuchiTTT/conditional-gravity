"""Phase R0. Numerical reconstruction of the four-cell benchmark."""
from pathlib import Path
import csv
from model import m, vec, dot, Model, shells, levels, curvature, pool, newton

OUT = Path('results')
OUT.mkdir(exist_ok=True)
num = m.mpf
A = (0,)


def save(name, rows):
    with (OUT/(name+'.csv')).open('w', newline='') as f:
        out = csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        for row in rows:
            out.writerow({k:m.nstr(v,32) if isinstance(v,num) else v for k,v in row.items()})


def setup():
    s = vec(list(map(num,['.12','.23','.31','.34'])))
    _,W = shells([0]+[m.root(sum(s[:i]),3) for i in range(1,5)])
    u = vec([num('1.2'),num('1.04'),num('.95'),0])
    u[3] = (1-dot(s,u))/s[3]
    p = m.diag(list(s))*u
    logs = u.apply(m.log)
    # Tangent in mass coordinates. Eliminate the last two components.
    T = m.zeros(4,2)
    for i in range(2):
        T[i,i] = 1
        T[2,i] = (logs[3]-logs[i])/(logs[2]-logs[3])
        T[3,i] = -1-T[2,i]
    R = m.inverse(m.cholesky(-T.T*W*T))
    beta = m.eigsy(R*T.T*m.diag([1/x for x in p])*T*R.T,eigvals_only=True)[0]
    K = -logs/beta-W*p
    C = num('.3')-min(K)
    K = vec([k+C for k in K])
    return Model(s,K,W),vec(list(p)+[-beta*C,beta])


def derivatives(M,y):
    """Implicit derivatives of the doubly constrained equations."""
    n = M.n
    p = y[:n]
    E = M.energy(p)
    _,J = M.system(vec(list(y)+[0]),E,fix=(0,p[0]/M.s[0]))
    I = m.eye(n+3)
    X,U = [m.lu_solve(J,I[:,i]) for i in (n+2,n+1)]
    def second(v,w):
        a,b = v[:n],w[:n]
        g = vec([-a[i]*b[i]/p[i]**2 for i in range(n)])+M.W*(v[n+1]*b+w[n+1]*a)
        return vec(list(g)+[0,dot(a,M.W*b),0])
    XX = m.lu_solve(J,-second(X,X))
    XT = m.lu_solve(J,-second(X,U))
    third = vec([2*(X[i]/p[i])**3 for i in range(n)]+[0,0,0])
    XXX = m.lu_solve(J,-third-3*second(X,XX))
    return X[:n+2],U[n+2],XX[n+2],XT[n+2],XXX[n+2]


def record(M,y,E,law,branch,d,delta):
    active = A if branch=='A' else ()
    err,slack,ev,mb = M.diagnostics(y,E,active,law)
    row = dict(d=d,delta=delta,branch=branch,E=E,beta=y[M.n+1],
               cost=M.cost(y,active,law),residual=err,free_slack=slack,
               lambda1=ev[0],lambda2=ev[1],negative_E=int(sum(ev<0)),
               negative_beta=int(sum(mb<0)),alpha=y[M.n],
               z=y[M.n+2] if active else '',h=y[M.n+3] if active else '')
    for i in range(M.n):
        row['u'+str(i+1)] = y[i]/M.s[i]
    return row


class Fold:
    def __init__(self):
        self.M,self.y = setup()
        self.s = self.M.s[0]
        self.c = self.y[0]/self.s
        self.E = self.M.energy(self.y[:4])
        self.X,self.L,self.B,self.D,self.C = derivatives(self.M,self.y)
        self.a2 = -self.B/(8*self.L)

    def a3(self,d):
        L,B = self.L,self.B
        k = curvature(self.s,self.c,d)
        return B*self.D/(32*L**2)-5*self.C/(192*L)+3*B**2/(64*k*L)

    def contact(self,delta):
        y = self.M.solve(self.y+delta*self.X,fix=(0,self.c+delta))
        return self.M.energy(y[:4])-self.E,y

    def at(self,d,delta,t,branch):
        x = delta if branch=='A' else (-1 if branch=='F' else 1)*m.sqrt(-2*self.L*t/self.B)
        seed = self.y+x*self.X
        if branch=='A':
            return self.M.solve(self.M.seed(seed,A),E=self.E+t,
                                active=A,law=levels(self.c+delta,d))
        return self.M.solve(seed,E=self.E+t)

    def coexist(self,d,delta):
        tc,_ = self.contact(delta)
        law = levels(self.c+delta,d)
        t = tc/4
        for _ in range(12):
            f,a = [self.at(d,delta,t,q) for q in ('F','A')]
            diff = self.M.cost(a,A,law)-self.M.cost(f)
            if abs(diff)<m.eps**num('.68'):
                break
            t -= diff/(f[5]-a[5])
        else:
            raise ArithmeticError('Cost equality did not converge')
        saddle = self.at(d,delta,t,'S')
        states = [record(self.M,y,self.E+t,law,b,d,delta)
                  for b,y in zip('FSA',[f,saddle,a])]
        assert [r['negative_E'] for r in states]==[0,1,0]
        xf,xs,xa = [r['u1']-self.c for r in states]
        assert xf<0<xs<delta<xa and 0<t/tc<1
        barrier = self.M.cost(saddle)-self.M.cost(f)
        row = dict(d=d,delta=delta,tc=tc,tM=t,ratio=t/tc,gap=(xa-xf)/delta,
                   barrier=barrier/delta**3,absolute_barrier=barrier,
                   cubic=(t-self.a2*delta**2)/delta**3,predicted_cubic=self.a3(d),
                   xF=xf,xS=xs,xA=xa,cost_difference=diff)
        return row,states

    def reduced(self,x,t):
        """Return Phi_x, Phi, fitted state at fixed x and energy."""
        q = self.M.solve(vec(list(self.y+x*self.X)+[0]),E=self.E+t,fix=(0,self.c+x))
        return q[6],self.M.cost(q),q[:6]

    def correction(self,x,delta,d):
        p = self.s*(self.c+x)
        law = levels(self.c+delta,d)
        logit = m.log(p/(1-p))
        def eq(z):
            v,B,_ = pool(z,*law)
            return v-vec([p,self.s]),B
        z = newton(eq,[logit,0])
        q = pool(z,*law)[2]
        j = sum(w*(a*m.log(a/p)+(1-a)*m.log((1-a)/(1-p))) for a,w in zip(q,law[1]))
        return self.s*(z[0]-logit),j


if __name__=='__main__':
    m.dps=55
    F=Fold()
    print(F.L,F.B,F.D,F.C,flush=True)
    print(F.coexist(num('.7'),num('.001'))[0])
