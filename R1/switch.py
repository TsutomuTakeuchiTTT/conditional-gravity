"""Compare both widths at the SAME mass, energy, threshold, kinetic profile and partition."""
from run_r1 import *
from benchmark import record
import csv

def switch(args):
    case, pair, dps=args
    m.dps=dps
    F,data=construct(case)
    name,kind,_=case
    c=num(pair[0]['c'])
    delta=c-F.c
    left,right=num(pair[1]['tM']),num(pair[0]['tM'])
    assert left<right<0
    mid=(left+right)/2
    out=[]
    for i in (range(-4,5) if name=='Q5500' else [0]):
        t=mid+i*(right-left)/4
        E=F.E+t
        for d in [num('.3'),num('.7')]:
            law=levels(c,d)
            states=[record(F.M,F.at(d,delta,t,b),E,law,b,d,delta) for b in 'FSA']
            f,s,a=states
            assert [x['negative_E'] for x in states]==[0,1,0]
            assert all(x['lambda2']>0 and x['free_slack']>0 for x in states) and a['h']<0
            assert f['u1']<F.c<s['u1']<c<a['u1']
            diff=a['cost']-f['cost']
            assert s['cost']>max(a['cost'],f['cost'])
            if not i:
                assert (diff>0)==(d<num('.5'))
            out.append(dict(case=name,family=kind,c=c,d=d,step=i,E=E,t=t,width_window=right-left,
                difference=diff,barrier_F=s['cost']-f['cost'],barrier_A=s['cost']-a['cost'],
                slope=f['beta']-a['beta'],residual=max(x['residual'] for x in states),
                **{key+'_'+x['branch']:x[key] for key in ['u1','cost','lambda1','lambda2','beta','u2','u3','u4','alpha','h','z'] for x in states}))
    return out

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--jobs',type=int,default=4)
    parser.add_argument('--precision',type=int,default=55)
    args=parser.parse_args()
    with open('results/comparisons.csv') as f:
        data=[r for r in csv.DictReader(f) if r['mode']=='fixed']
    params=[]
    for case in designs():
        pair=[r for r in data if r['case']==case[0]]
        if pair: params.append((case,pair,args.precision))
    with ProcessPoolExecutor(args.jobs) as pool:
        rows=[r for group in pool.map(switch,params) for r in group]
    save('switch',rows)
    print(len(rows),'comparisons of F, S and A including the profile scan')
