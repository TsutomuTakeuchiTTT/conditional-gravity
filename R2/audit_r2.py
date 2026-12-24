from product import *
import csv
from pathlib import Path
from functools import lru_cache

def read(name,dps=50):
    with open('results%d/%s.csv'%(dps,name)) as f:return list(csv.DictReader(f))
def write(name,rows):
    with open(name+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
@lru_cache(None)
def grid(n,v,V):return Grid(n,v,V)
def inertia(r):
    # Compress the gravitational term onto radial shell sums + the first cell.
    n,v,V=int(r['nr']),int(r['nv']),float(r['V'])
    G=grid(n,v,V)
    a=G.state(M(r['a']),M(r['b']))
    p=np.array(G.masses(a),float)
    e=np.repeat(np.array(a.phi,float),v)+np.tile(np.array(G.k,float),n)
    root=np.sqrt(p)
    U=np.zeros((n*v,n+1))
    U[np.arange(n*v),np.arange(n*v)//v]=root
    U[0,n]=root[0]
    U-=(root@U)[None,:]*root[:,None]
    h=root*(e-p@e);h/=np.linalg.norm(h)
    U-=(h@U)[None,:]*h[:,None]
    B=np.zeros((n+1,n+1))
    B[:n,:n]=float(r['beta'])*np.array(G.W.tolist(),float)
    if r['branch']=='A':
        c=M(r['c']);ex,w=levels(c,M(r['frac'])*c)
        Q=[1/(1+m.exp(-M(r['z'])-M(r['h'])/ei)) for ei in ex]
        q=[wi*qi*(1-qi) for qi,wi in zip(Q,w)]
        t=m.fdot(q,[1/u for u in ex])/sum(q)
        s=sum(qi*(1/u-t)**2 for qi,u in zip(q,ex))
        B[n,n]=float(1/sum(q)+t*t/s-1/(a.p*(1-a.p)))
    R=np.linalg.qr(U,mode='r')
    vals=np.linalg.eigvalsh(np.eye(n+1)+R@B@R.T)
    assert sum(vals<0)==int(r['negative'])==int(r['branch']=='S')
    return abs(min(1.,vals[0])-float(r['ev1']))

def diagnostic():
    rows=[]
    for r in read('limits')+read('extra_limits'):
        v=int(r['nv']);F=grid(24,v,1.5).fold(6.98)
        c=F.u;l=M(r['frac']);chi=l*l/(2*(1-l*l));s=M(1)/(24*v)**3
        lam=s/(c*(1+chi))
        X=(M(r['c'])-c)*abs(F.B3)/lam
        Y=(M(r['E'])-F.E)*F.L*abs(F.B3)/lam**2
        rows.append(dict(nv=v,frac=l,cstar=c,Estar=F.E,L=F.L,B3=F.B3,lambda_eff=lam,
               cend=r['c'],eps=r['eps'],scaled_eps=M(r['eps'])*v**3,D=X,T=Y,err_D=X*9/5-1,err_T=Y*18-1))
    write('endpoint_scaling',rows)

if __name__=='__main__':
    m.dps=50
    if not __debug__:raise RuntimeError('Enable assertions')
    st=read('states')+read('common_states')
    assert len(st)==642 and len(read('comparisons'))==160 and len(read('failures'))==13
    print('inertia',len(st),max(map(inertia,st)))
    checks=[]
    for t,keys in [('folds','u E L B3'),('comparisons','ratio gap barrier window shift'),('states','u cost'),('common','EM diff uA'),('limits','c E eps'),('extra_limits','c E eps'),('nr32_limits','c E eps')]:
        a,b=read(t),read(t,75)
        assert len(a)==len(b)
        for x,y in zip(a,b):
            assert all(x.get(k)==y.get(k) for k in ('nr','nv','V','k','frac','branch','mode'))
        for k in keys.split():
            err=max(abs(M(x[k])-M(y[k])) for x,y in zip(a,b))
            print(t,k,m.nstr(err,5))
            checks.append(dict(table=t,quantity=k,max_abs_difference=err))
    write('precision',checks)
    diagnostic()
    for x in read('comparisons'):
        if x['mid_difference']:
            assert (M(x['mid_difference'])>0)==(M(x['frac'])<M('.5'))
    assert all(M(x['c'])<1740 for x in read('limits') if int(x['nv'])>=8)
    print('OK')
    lim=read('limits')+read('nr32_limits')
    for row in read('failures'):
        r=next(t for t in lim if t['nr']==row['nr'] and t['nv']==row['nv'] and t['frac']=='0.6')
        assert M(row['eps'])>M(r['eps'])
    print('Every unsuccessful two-width comparison exceeds the broad-width endpoint.')
