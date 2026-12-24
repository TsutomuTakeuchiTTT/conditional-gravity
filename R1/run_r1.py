"""Fixed-input four-shell folds. Run from this directory. No input from R0 output tables."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
from itertools import product
from concurrent.futures import ProcessPoolExecutor
import argparse
from benchmark import Fold, m, num, vec, dot, Model, shells, levels, newton, derivatives, save, A

def augmented(M,z):
    # G(p,alpha,beta,E)=0, G_y v=0 and v_p1=s1. Eliminate E=H(p).
    y,v=z[:6],z[6:]
    p,beta=y[:4],y[5]
    f,J=M.system(y,M.energy(p))
    F=vec(list(f[:5])+list(J*v)+[v[0]-M.s[0]])
    D=m.zeros(12)
    D[:5,:6]=J[:5,:]
    D[5:11,6:]=J
    D[5:9,:4]=m.diag([-v[i]/p[i]**2 for i in range(4)])+v[5]*M.W
    w=M.W*v[:4]
    D[5:9,5]=w
    D[10,:4]=w.T
    D[11,6]=1
    return F,D

def solve(M,z):
    return newton(lambda x:augmented(M,x),z)

def smooth(q):
    r=vec([0,1,2,3,4])/4
    s,W=shells(r)
    K=[num('.3')+q*(1-num('.6')*(b**5-a**5)/(b**3-a**3)) for a,b in zip(r,r[1:])]
    return r,Model(s,K,W)

def perturb(base,dk,dr):
    r=vec([0]+[m.root(sum(base.M.s[:i]),3)+dr[i-1] for i in range(1,4)]+[1])
    s,W=shells(r)
    return r,Model(s,base.M.K+vec(list(dk)+[0]),W)

def designs():
    for j in range(6):
        for sg in (-1,1):
            yield ('K' if j<3 else 'R')+str(j%3+1)+('+' if sg>0 else '-'),'axis',tuple(sg*int(i==j) for i in range(6))
    for a in product((-1,1),repeat=6):
        yield 'M'+''.join('+' if i>0 else '-' for i in a),'mixed',a
    for i in range(5100,5701,50):
        yield 'Q'+str(i),'profile',i
    for i in (5499,5501):
        yield 'Q'+str(i),'profile',i

class Tracked(Fold):
    def __init__(self,M,z):
        self.M,self.y=M,z[:6]
        self.s=M.s[0]
        self.c=self.y[0]/self.s
        self.E=M.energy(self.y[:4])
        self.X,self.L,self.B,self.D,self.C=derivatives(M,self.y)
        self.a2=-self.B/(8*self.L)
        assert self.B<0 and self.L<0 and self.c>1 and self.y[5]>0
        assert m.norm(self.X-z[6:],m.inf)<m.sqrt(m.eps)

def construct(case):
    name,kind,params=case
    q=''
    if kind=='profile':
        # Approximate solver seed only. The profile determines all K_i.
        z=vec(list(map(num,['.039','.143','.266','.552','8.2','11.8',
                    '.015625','-.066','-.094','.144','7.96','12.03'])))
        q=num(params)/10000
        steps=max(1,abs(params-5500)//50)
        for j in range(steps+1):
            r,M=smooth(num('.55')+(q-num('.55'))*j/steps)
            z=solve(M,z)
    else:
        base=Fold()
        z=vec(list(base.y)+list(base.X))
        amp=('5e-6','1e-5') if kind=='axis' else ('1e-6','2e-6')
        dk=vec(params[:3])*num(amp[0])
        dr=vec(params[3:])*num(amp[1])
        r,M=perturb(base,dk,dr)
        z=solve(M,z)
    F=Tracked(M,z)
    res,J=augmented(M,z)
    norm=m.norm(res,m.inf)
    assert norm<m.eps**num('.75')
    law=levels(F.c,num('.7'))
    _,_,ev,_=M.diagnostics(F.y,F.E,(),law)
    _,_,ea,_=M.diagnostics(M.seed(F.y,A),F.E,A,law)
    margin=F.c-max(z[i]/M.s[i] for i in range(1,4))
    assert margin>0 and abs(ev[0])<1e-10 and ev[1]>0 and ea[0]>0
    data=dict(case=name,family=kind,q=q,cstar=F.c,Estar=F.E,beta=z[5],alpha=z[4],
              L=F.L,B3=F.B,D=F.D,C4=F.C,a2=F.a2,margin=margin,fold_residual=norm,
              BG_zero=ev[0],BG_other=ev[1],active_min_d07=ea[0],det_aug=m.det(J))
    for field,vals in [('K',M.K),('r',r[1:]),('s',M.s),('u',[z[i]/M.s[i] for i in range(4)]),('v',z[6:])]:
        data.update({field+str(i+1):x for i,x in enumerate(vals)})
    return F,data

def task(args):
    case,dps=args
    m.dps=dps
    F,data=construct(case)
    name,kind,params=case
    offsets=[('relative',i,num('.001')/2**i) for i in ([0,7] if kind=='mixed' else range(8))]
    if kind!='profile' or params in (5499,5500,5501):
        c=num('1.202') if kind!='profile' else num('2.51')
        offsets.append(('fixed',-1,c-F.c))
    comp,st,shifts=[],[],[]
    for mode,i,delta in offsets:
        assert delta>0
        meta=dict(case=name,family=kind,mode=mode,k=i,c=F.c+delta)
        for d in [num('.3'),num('.7')]:
            row,states=F.coexist(d,delta)
            assert row['absolute_barrier']>0 and states[2]['h']<0 and all(x['free_slack']>0 and x['lambda2']>0 for x in states)
            comp.append(dict(**meta,**row,barrier_limit=-F.B/12))
            for x in states:
                st.append(dict(**meta,**x))
        shift=(comp[-2]['tM']-comp[-1]['tM'])/delta**3
        pred=comp[-2]['predicted_cubic']-comp[-1]['predicted_cubic']
        shifts.append(dict(**meta,delta=delta,shift=shift,limit=pred,relative_error=abs(shift/pred-1)))
    return data,comp,st,shifts

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--jobs',type=int,default=4)
    parser.add_argument('--precision',type=int,default=55)
    args=parser.parse_args()
    cases=list(designs())
    tables=[[],[],[],[]]
    with ProcessPoolExecutor(args.jobs) as pool:
        for result in pool.map(task,[(case,args.precision) for case in cases]):
            print(result[0]['case'],m.nstr(result[0]['cstar'],10),len(result[1]),flush=True)
            for table,rows in zip(tables,result):
                table.extend(rows if isinstance(rows,list) else [rows])
    for name,rows in zip(['folds','comparisons','states','shifts'],tables):
        save(name,rows)
