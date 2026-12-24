from multi import *
from scipy.optimize import brentq,minimize_scalar
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv,sys,time
OUT=Path('results');OUT.mkdir(exist_ok=True)
def save(name,rows):
    with open(OUT/(name+'.csv'),'w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
def read(name):
    with open(OUT/(name+'.csv')) as f:return list(csv.DictReader(f))
def curve(G,th):
    x=G.bg(6.95)
    path=[];xx=[]
    for t in th:
        x=G.solve(x,t,tol=2e-13)
        F,J,E=G.system(x,'theta',t)
        v=G.lin(J,np.eye(1,len(x),len(x)-1)[0])
        Et=G.system(x,'E',E)[1][-1][-1]@v
        b=x[-1]
        nt=(x[:G.n,None]-x[0]+t-b*(G.K-G.K[0])>1e-12)
        path.append(dict(theta=t,E=E,beta=b,dE=Et,count=nt.sum(),volume=G.S[nt].sum()))
        xx.append(x)
    return path,np.array(xx)

class Track:
    def __init__(self,G,th):
        self.G=G
        self.path,self.xx=curve(G,th)
        self.th=np.array(th)
        self.ee=np.array([a['E'] for a in self.path])
        self.bnd=np.diff(self.ee)
    def at(self,t):
        i=np.argmin(abs(self.th-t))
        x=self.G.solve(self.xx[i],t,tol=1e-13)
        return x,self.G.system(x,'theta',t)[-1]
    def roots(self,E):
        g=self.G
        idx=np.where(np.diff(self.ee>E))[0]
        out=[]
        for i in idx:
            xl,xh=self.xx[i:i+2]
            lo,hi=self.th[i:i+2]
            x=xl+(xh-xl)*((E-self.ee[i])/(self.ee[i+1]-self.ee[i]))
            try:
                x=g.solve(x,E,'E',tol=6e-14)
                if not lo-1e-9<g.theta(x)<hi+1e-9:raise ArithmeticError()
            except ArithmeticError:
                rt=brentq(lambda t:self.at(t)[1]-E,lo,hi,xtol=5e-13)
                x=self.at(rt)[0]
            out.append(x)
        return out
    def extrema(self):
        changes=np.where(np.diff(np.sign(self.bnd)))[0]+1
        out=[]
        for i in changes:
            sg=np.sign(self.bnd[i])
            res=minimize_scalar(lambda t:sg*self.at(t)[1],bounds=(self.th[i-1],self.th[i+1]),method='bounded',options={'xatol':1e-10})
            x,E=self.at(res.x)
            out.append(dict(theta=res.x,E=E,beta=x[-1],kind='min' if sg>0 else 'max'))
        return out
    def equal(self,l,h):
        g=self.G;E=(l+h)/2
        for _ in range(12):
            roots=self.roots(E)
            if len(roots)!=3:raise ValueError((E,len(roots)))
            f,s,a=roots
            diff=g.cost(a)-g.cost(f)
            if abs(diff)<1e-13:return E,roots
            E-=diff/(f[-1]-a[-1])
            assert l<E<h
        raise ValueError('cost')
