"""Checks of Sections 2--6 and Appendices A--G, independent of the benchmark implementation."""
import csv
import mpmath as mp
import numpy as np
from scipy.optimize import root
from scipy.special import softmax
from scipy.linalg import null_space
from pathlib import Path
mp.mp.dps=75
f=mp.mpf; log=mp.log
out=[]
def test(name,val,ref,tol):
    err=abs(f(str(val))-f(str(ref)))
    print(name,mp.nstr(val,17),mp.nstr(err,6),flush=True)
    out.append([name,mp.nstr(val,31),str(ref),mp.nstr(err,10),str(tol)])
    assert err<f(str(tol)),name
# Fisher metric in the joint volume coordinates. Whiten before imposing constraints.
s=np.array([.12,.23,.31,.34]);e=np.array([0.,1.,2.7,4.2]);g=np.array([.35,.18,.25,.22])
def volume(z):
    return g*softmax((np.r_[z,0]+np.log(s))[:,None]+np.outer([.45,-.2,.1,0],e),axis=0)
Q=volume(root(lambda z:(volume(z).sum(1)-s)[:3],[0,0,0],tol=1.e-13).x)
M=np.vstack((np.kron(np.eye(4),np.ones(4)),np.tile(np.eye(4),(1,4)),np.kron(np.eye(4),e)))*np.sqrt(Q.ravel())
rhs=np.zeros((12,2));rhs[-4:,0]=[.12,-.12,0,0];rhs[-4:,1]=[0,0,.31,-.31]
z=np.linalg.lstsq(M,rhs,rcond=1e-12)[0]
test('mixed Hessian',z[:,0]@z[:,1],'.001248609335474523',1e-14)
# Direct one-dimensional primal minimization at fixed first cell mass, mu != 1.
S=f('.12');mu=f('.83');c=f('1.2');omega=[f('.25'),f('.5'),f('.25')]
gamma=[mu*w/c for w in omega]
def pooled(u,d):
    e=[c-d,c,c+d];r=(u-c)/d
    v=[1,-2,1]
    def q(y):return [S*b/g for b,g in zip([y,1-2*y-r,y+r],gamma)]
    def eq(y):return sum(a*b*log(t/(1-t)) for a,b,t in zip(e,v,q(y)))
    a=mp.findroot(eq,(f('.19'),f('.26')),tol=f('1e-65'))
    b=q(a)
    cost=sum(ee*g/mu*(p*log(p/S)+(1-p)*log((1-p)/(1-S))) for ee,g,p in zip(e,gamma,b))
    zeta=log((1-b[0])/b[0]*b[2]/(1-b[2]))/(1/e[0]-1/e[2])
    intercept=log(b[0]/(1-b[0]))+zeta/e[0]
    def integrand(t):
        y=1/(1+mp.exp(zeta/t-intercept))
        return y*(1-y)*zeta**2/t**3
    return cost,-mp.quad(integrand,[e[0],e[2]])/(4*c)
h=f('1e-12')
for d in [f('.3'),f('.7')]:
    u=c+f('.03')
    dc=(pooled(u,d+h)[0]-pooled(u,d-h)[0])/(2*h)
    test('variance identity '+str(d),dc,pooled(u,d)[1],1e-21)
    def J(t):
        p=S*t/mu
        return pooled(t,d)[0]-p*log(p/S)-(1-p)*log((1-p)/(1-S))
    kap=S/(c*(d**2/(2*(c*c-d*d)))*(mu-S*c))
    test('curvature '+str(d),(16*J(c+h)-2*J(c+2*h))/(4*h**2),kap,1e-20)
# Direct active family, with fixed local activities, for Appendix G.
def family(a):
    e=[c-f('.51'),c,c+f('.51')]
    b=mp.findroot(lambda b:sum(w*mp.exp(a+b/t) for w,t in zip(omega,e))-1,-a)
    pi=[w*mp.exp(a+b/t) for w,t in zip(omega,e)]
    return [sum(p*t**k for p,t in zip(pi,e)) for k in (1,-1,-2)]
a=f('.8');u,A,D=family(a);U=lambda x:family(x)[0]
index=2-u*mp.diff(U,a,2)/mp.diff(U,a)**2
test('active local index',index,2+u*(D-u*A**3)/(A*(u*A-1)**2),1e-50)
# Gravity via integration, with independent generalized eigenvalue construction.
s=list(map(f,['.12','.23','.31','.34']))
r=[mp.root(sum(s[:i]),3) for i in range(5)]
def Wentry(i,j):
    if i<j:return Wentry(j,i)
    if i>j:return -mp.quad(lambda a:3*a/s[i],[r[i],r[i+1]])
    return -2*mp.quad(lambda a:3*a*(a**3-r[i]**3)/s[i]**2,[r[i],r[i+1]])
W=mp.matrix(4,4)
for i in range(4):
    for j in range(4):W[i,j]=Wentry(i,j)
p=mp.matrix([s[i]*f(y) for i,y in enumerate(['1.2','1.04','.95'])]+[0]);p[3]=1-sum(p)
z=mp.matrix([log(y/t) for y,t in zip(p,s)])
L=mp.matrix([[1,0],[0,1],[0,0],[0,0]])
for i in range(2):
    L[2,i]=-(z[i]-z[3])/(z[2]-z[3]);L[3,i]=-1-L[2,i]
G=L.T*mp.diag([1/q for q in p])*L;V=L.T*W*L
b=mp.findroot(lambda x:mp.det(G+x*V),(24,27))
test('critical beta',b,'26.55133465104597896',1e-16)
K=-z/b-W*p
K=K+mp.ones(4,1)*(f('.3')-min(K))
epsilon=K+W*p
# Fix p1 and p2, solve exactly for p3 from the quadratic energy equation.
# Find the p2 extremum by differentiating entropy on that curve only.
v=mp.matrix([0,0,1,-1]);aa=mp.fdot(v,W*v)/2
def phi(x,t):
    def point(h):
        delta=mp.matrix([s[0]*x,h,0,-s[0]*x-h]);grad=epsilon+W*delta
        bb=mp.fdot(grad,v);cc=mp.fdot(epsilon+W*delta/2,delta)-t
        k=-2*cc/(bb+mp.sign(bb)*mp.sqrt(bb**2-4*aa*cc))
        return p+delta+k*v
    def stat(h):
        P=point(h);l=[log(y/g) for y,g in zip(P,s)]
        E=K+W*P
        return (l[1]-l[3])*(E[2]-E[3])-(l[2]-l[3])*(E[1]-E[3])
    h=mp.findroot(stat,(-f('1e-7'),f('1e-7')),tol=f('1e-64'))
    P=point(h)
    return sum(y*log(y/g) for y,g in zip(P,s))
grid=list(range(-4,5))
def weights(k):
    m=mp.matrix([[mp.mpf(i)**j for i in grid] for j in range(9)])
    return mp.lu_solve(m,mp.matrix([mp.factorial(k) if i==k else 0 for i in range(9)]))
dx=f('1e-8');dt=f('1e-11')
P=mp.matrix([[phi(i*dx,j*dt) for j in grid] for i in grid])
def drv(a,b):return (weights(a).T*P*weights(b))[0]/dx**a/dt**b
l,B,D,F=drv(1,1),drv(3,0),drv(2,1),drv(4,0)
ref=list(csv.DictReader(open('../R1/R0/results/critical.csv')))[0]
for a,val in [('L',l),('B3',B),('D',D),('C4',F)]:test('critical '+a,val,ref[a],1e-16)
# At regular contact, solve the unconstrained BG equations in mass coordinates.
def bg(p2,p3,beta):
    p1=S*10/9
    P=mp.matrix([p1,p2,p3,1-p1-p2-p3]);g=W*P
    return tuple(log(P[i]/s[i]*s[3]/P[3])+beta*(g[i]-g[3]) for i in range(3))
q,r2,b=mp.findroot(bg,(.24,.31,.44))
P=mp.matrix([S*10/9,q,r2,1-S*10/9-q-r2])
J=mp.matrix(6);J[:4,:4]=mp.diag([1/t for t in P])+b*W
J[:4,4]=mp.ones(4,1);J[:4,5]=W*P;J[4:,:4]=J[:4,4:].T
eta=(J**-1)[0,5]/S
for dd in ('.35','.75'):
    d=f(dd);c=f(10)/9;Z=J.copy();Z[0,0]+=2*(c*c-d*d)/(S*c*d*d*(1-S*c))
    test('regular ratio '+dd,(Z**-1)[0,5]/(S*eta),next(row['ratio'] for row in csv.DictReader(open('../R1/R0/results/regular.csv')) if row['d']=='0'+dd),1e-28)
# Compare the normal form coefficients by eliminating the active displacement symbolically.
import sympy as sy
x,b,L,k,D,C,h,Q=sy.symbols('x b L k D C h Q',nonzero=True)
t=b*h**2/(8*L)+Q*h**3
cost=L*x*t-b*x**3/6+D*t*x*x/2+C*x**4/24
free=cost.subs(x,-h/2)
active=cost.subs(x,h+3*b*h*h/(8*k))+k/2*(3*b*h*h/(8*k))**2
assert sy.expand(active-free).coeff(h,3)==0
assert sy.expand(cost.subs(x,h/2)-free).coeff(h,3)==b/12
a3=sy.solve(sy.expand(active-free).coeff(h,4),Q)[0]
assert sy.simplify(a3-(-b*D/(32*L**2)-5*C/(192*L)+3*b**2/(64*L*k)))==0
with open('results/local.csv','w',newline='') as f0:
    w=csv.writer(f0);w.writerow(['test','evaluated','reference','abs_diff','tolerance']);w.writerows(out)
print('Symbolic coefficients verified.')
