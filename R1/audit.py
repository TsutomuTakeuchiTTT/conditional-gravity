"""Reconstruct the tabulated equilibria and check inertia by 2x2 minors in mass coordinates."""
from run_r1 import *
from stats import read
from pathlib import Path
import csv
m.dps=60

def number(x): return num(x)
def fields(r,key): return vec([num(r[key+str(i)]) for i in range(1,5)])
def check_model(row):
    r=[0]+list(fields(row,'r'))
    s,W=shells(r)
    assert m.norm(s-fields(row,'s'),m.inf)<num('1e-29')
    M=Model(s,fields(row,'K'),W)
    assert min(M.K)>=num('.3')
    p=m.diag(list(s))*fields(row,'u')
    z=vec(list(p)+[num(row[x]) for x in ['alpha','beta']]+[num(row['v'+str(i)]) for i in range(1,7)])
    res,J=augmented(M,z)
    assert m.norm(res,m.inf)<num('1e-26') and abs(m.det(J))>num('1e-5')
    assert abs(M.energy(p)-num(row['Estar']))<num('1e-29')
    assert abs(float(row['BG_zero']))<2e-13 and float(row['BG_other'])>0
    return M

def inertia(M,r):
    s=M.s
    p=m.diag(list(s))*fields(r,'u')
    b=num(r['beta'])
    E=num(r['E'])
    act=r['branch']=='A'
    law=levels(num(r['c']),num(r['d']))
    y=vec(list(p)+[num(r['alpha']),b]+([num(r['z']),num(r['h'])] if act else []))
    res,_=M.system(y,E,A if act else (),law)
    err=max(m.norm(res,m.inf),abs(M.cost(y,A if act else (),law)-num(r['cost'])))
    assert err<num('1e-27')
    H=m.diag([1/x for x in p])+b*M.W
    if act:
        assert y[7]<0
        e,w=law
        Q=[1/(1+m.exp(-y[6]-y[7]/x)) for x in e]
        a0,a1,a2=[sum(wi*t*(1-t)/x**j for wi,t,x in zip(w,Q,e)) for j in range(3)]
        H[0,0]+=a2/(a0*a2-a1*a1)-1/(p[0]*(1-p[0]))
    g=M.K+M.W*p
    l,h=sorted(range(4),key=lambda i:g[i])[::3]
    T=m.zeros(4,2)
    for j,i in enumerate(k for k in range(4) if k not in (l,h)):
        T[i,j]=1
        T[l,j]=(g[i]-g[h])/(g[h]-g[l])
        T[h,j]=-1-T[l,j]
    U=T.T*H*T
    det=U[0,0]*U[1,1]-U[0,1]**2
    saddle=r['branch']=='S'
    assert (det<0 if saddle else det>0 and U[0,0]>0)
    assert (float(r['lambda1'])<0)==saddle and float(r['lambda2'])>0
    return err

def validate():
    folds=read('folds')
    models={r['case']:check_model(r) for r in folds}
    states=read('states')
    c=read('comparisons')
    w=read('switch')
    assert list(models)==[case[0] for case in designs()]
    assert (len(folds),len(c),len(states),len(w))==(91,846,2538,174)
    worst=0
    for j,x in enumerate(c):
        triplet=states[3*j:3*j+3]
        assert ''.join(r['branch'] for r in triplet)=='FSA'
        for r in triplet:
            assert all(r[k]==x[k] for k in ('case','mode','k','c','d'))
            assert r['E']==triplet[0]['E'] and float(r['free_slack'])>0
            worst=max(worst,inertia(models[r['case']],r))
        f,s,a=[num(r['cost']) for r in triplet]
        assert abs(a-f)<num('1e-30') and abs(s-f-num(x['absolute_barrier']))<num('1e-30') and s>max(a,f)
        assert abs(num(x['cost_difference'])/num(x['absolute_barrier']))<num('1e-22')
        if x['k']=='7':
            assert abs(float(x['ratio'])-.25)<.00044 and abs(float(x['gap'])-1.5)<.00046
    count=0
    for a,b in zip(w[::2],w[1::2]):
        assert a['case']==b['case'] and a['E']==b['E'] and a['c']==b['c']
        if a['step']=='0':
            count+=1
            assert num(a['difference'])>0>num(b['difference'])
            assert abs(num(a['u1_F'])-num(b['u1_F']))<num('1e-29')
        for row in [a,b]:
            for branch in 'FSA':
                r={key[:-2]:v for key,v in row.items() if key.endswith('_'+branch)}
                r.update(branch=branch,**{k:row[k] for k in ['E','c','d']})
                worst=max(worst,inertia(models[row['case']],r))
            assert abs(num(row['cost_A'])-num(row['cost_F'])-num(row['difference']))<num('1e-30')
    assert count==79
    print('91 folds, 846 equal-cost and 174 common-energy triplets passed. Max reread residual',m.nstr(worst,7))

def compare(high):
    summary=[]
    for t,keys in [('folds','cstar Estar beta L B3'),('comparisons','ratio gap barrier'),('shifts','shift'),('switch','difference u1_F u1_A')]:
        a=read(t)
        with open(Path(high)/'results'/(t+'.csv')) as f: b=list(csv.DictReader(f))
        assert len(a)==len(b)
        for x,y in zip(a,b):
            assert all(x.get(k)==y.get(k) for k in ['case','mode','k','d','step'])
        for k in keys.split():
            err=max(abs(num(x[k])-num(y[k])) for x,y in zip(a,b))
            print(t,k,m.nstr(err,8))
            summary.append(dict(table=t,quantity=k,rows=len(a),max_abs_difference=err))
    save('precision',summary)

if __name__=='__main__':
    if not __debug__: raise RuntimeError('Enable assertions')
    p=argparse.ArgumentParser()
    p.add_argument('--high')
    args=p.parse_args()
    if args.high: compare(args.high)
    validate()
