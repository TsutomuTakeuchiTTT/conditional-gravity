"""Continue a pair of equal-cost stationary states using -h as parameter.
This avoids assigning physical significance to the convergence radius of a Newton seed.
"""
from run_r1 import *
from benchmark import record
m.dps=55
def trace(qint,d):
    F,_=construct(('Q'+str(qint),'profile',qint))
    M=F.M
    delta=num('.001')
    t=F.coexist(d,delta)[0]['tM']
    f,s,a=[F.at(d,delta,t,b) for b in 'FSA']
    z=vec(list(f)+list(a)+[F.E+t,F.c+delta])
    def residual(z,x):
        f,a,E,c=z[:6],z[6:14],z[14],z[15]
        law=levels(c,d)
        rf,Jf=M.system(f,E)
        ra,Ja=M.system(a,E,A,law)
        g=M.cost(a,A,law)-M.cost(f)
        R=vec(list(rf)+list(ra)+[g,-a[7]-x])
        J=m.zeros(16)
        J[:6,:6]=Jf
        J[6:14,6:14]=Ja
        J[5,14]=J[11,14]=-1
        # The two filling equations depend explicitly on the threshold.
        p=a[0]
        P=[1/(1+m.exp(-a[6]-a[7]/e)) for e in law[0]]
        for e,w,y in zip(*law,P):
            yp=-y*(1-y)*a[7]/e**2
            wp=w*(1/e-1/c)
            J[12,15]+=wp*y+w*yp
            J[13,15]+=w/e*(yp-y/c)
            l=m.log(y/M.s[0])
            rest=sum(a[i]*m.log((1-y)*a[i]/M.s[i]/(1-p)) for i in range(1,4))/(1-p)
            J[14,15]+=wp*(y*l+(1-y)*rest)+w*yp*(l-rest+1-sum(a[1:4])/(1-p))
            J[14,12]+=w*y*(1-y)*(l-rest+1-sum(a[1:4])/(1-p))
            J[14,13]+=w*y*(1-y)*(l-rest+1-sum(a[1:4])/(1-p))/e
            J[14,6]+=w*(1-y)*(rest+sum(a[1:4])/(1-p))/(1-p)
            for i in range(1,4):
                J[14,6+i]+=w*(1-y)*(1+m.log(a[i]*(1-y)/M.s[i]/(1-p)))/(1-p)
        for i in range(4):
            J[14,i]=-1-m.log(f[i]/M.s[i])
        J[15,13]=-1
        return R,J
    out=[]
    def sample(z,x,s):
        z=newton(lambda y:residual(y,x),z)
        r,J=residual(z,x)
        dz=m.lu_solve(J,m.eye(16)[:,15])
        f,a,E,c=z[:6],z[6:14],z[14],z[15]
        s=M.solve(s,E=E)
        law=levels(c,d)
        rr=[record(M,y,E,law,b,d,c-F.c) for b,y in zip('FSA',[f,s,a])]
        assert rr[0]['lambda1']>0>rr[1]['lambda1'] and rr[2]['lambda2']>0 and a[7]<0
        assert f[0]/F.s<F.c<s[0]/F.s<c<a[0]/F.s
        out.append(dict(q=num(qint)/10000,d=d,xA=a[0]/F.s-F.c,minus_h=x,delta=c-F.c,c=c,dc_dminush=dz[15],E=E,
                       lambdaA=rr[2]['lambda1'],lambdaF=rr[0]['lambda1'],lambdaS=rr[1]['lambda1'],
                       residual=max(m.norm(r,m.inf),max(b['residual'] for b in rr)),
                       difference=r[14],barrier=rr[1]['cost']-rr[0]['cost']))
        return z,s
    step=-a[7]*5
    for j in range(1,501):
        x=step*j
        z,s=sample(z,x,s)
        if j%10==0:print(j,*[float(out[-1][key]) for key in ["delta","dc_dminush","lambdaA"]],flush=True)
        if out[-1]["lambdaA"]<0:
            assert out[-1]['lambdaA']<0
            lo,hi=x-step,x
            for _ in range(22):
                mid=(lo+hi)/2
                z,s=sample(z,mid,s)
                if out[-1]["lambdaA"]>0: lo=mid
                else: hi=mid
            break
    return out
if __name__=='__main__':
    rows=[]
    for i in [5500,5450]:
        group=trace(i,num('.7'))
        rows+=group
        print(i,group[-1],flush=True)
        save('extent',rows)
