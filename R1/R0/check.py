"""Regression tests and independent working precision check. Run after run.py."""
import csv
from benchmark import m, Fold, num, vec, levels, save
from model import product_grid


def rows(name):
    with open('results/'+name+'.csv') as f:
        return list(csv.DictReader(f))


def test_grid():
    """Smoke tests of the local solver on product grids, including two filled cells."""
    records = []
    for nr,nv in [(2,2),(3,2),(4,4),(5,3)]:
        M = product_grid([num(i)/nr for i in range(nr+1)],
                         [num('1.5')*i/nv for i in range(nv+1)])
        n = M.n
        s = M.s
        assert abs(M.energy(s)-num('.075'))<num('1e-45')
        beta = num('.03')
        def fixed_beta(y):
            f,J = M.system(y,E=0)
            f[n+1] = y[n+1]-beta
            J[n+1,:] = m.eye(n+2)[n+1,:]
            return f,J
        from model import newton
        y = newton(fixed_beta,list(s)+[0,beta])
        E = M.energy(y[:n])
        z = M.solve(vec(list(s)+[0,0]),E=E)
        assert m.norm(y-z,m.inf)<num('1e-38')
        active = ()
        if nr>=3:
            active = (0,nv)
            c = (y[nv]/s[nv]+y[2*nv]/s[2*nv])/2
            law = levels(c,num('.7'))
            z = M.solve(M.seed(y,active),E=E,active=active,law=law)
        else:
            law = levels(num('1.2'),num('.7'))
        err,slack,ev,_ = M.diagnostics(z,E,active,law)
        assert err<num('1e-38') and slack>0 and min(ev)>0
        records.append(dict(nr=nr,nv=nv,E=E,active=len(active),residual=err,
                            min_free_slack=slack,lambda_min=min(ev)))
    save('grid_tests',records)


def test_reference():
    for r in rows('states'):
        assert int(r['negative_E'])==int(r['branch']=='S')
        assert min(abs(float(r[k])) for k in ('lambda1','lambda2'))>1e-6
        for key in ('residual','map_error','cost_error','gradient_error'):
            assert abs(float(r[key]))<1e-38
    assert len(rows('states'))==48
    for r in rows('negative'):
        assert int(r['negative_E'])==0 and float(r['residual'])<1e-38
    for r in rows('quadrature'):
        assert float(r['barrier_relative_error'])<1e-30
        assert float(r['relative_to_barrier'])<1e-28
    for r in rows('critical'):
        for key,val in dict(L=-71.2714412980,B3=-5.7029851144,D=-17014.8208241,
                            C4=-1798.6033369,beta=26.5513346510).items():
            assert abs(float(r[key])-val)<5.01e-8
        assert float(r['fixed_beta_min'])<0<float(r['active_min'])
    for r in rows('regular'):
        assert abs(float(r['ratio'])-({'.35':.0924911700,'.75':.4364227929}[r['d'][1:]]))<5.1e-11
        if float(r['h'])==1e-9:
            assert float(r['relative_error'])<1e-7
    assert abs(float(rows('volume')[-1]['G12'])-.001248609335474523)<1e-15
    for r in rows('scaling'):
        if float(r['h'])==1e-14:
            assert abs(float(r['sqrt_ratio'])-1)<4e-5
            assert abs(float(r['linear_ratio'])-1)<1e-7
    target = [(0.2847093,1.4907626,.4836175,.0444889),
              (.2676745,1.4953638,.4792507,.0427388),
              (.2589261,1.4976788,.4772059,.0419135),
              (.2544865,1.4988388,.4762166,.0415124)]
    for i,vals in enumerate(target):
        r = rows('coexistence')[2*i+1]
        got = [float(r[k]) for k in ('ratio','gap','barrier')]+[float(rows('shift')[i]['shift'])]
        assert max(abs(a-b) for a,b in zip(vals,got))<5.01e-8


def precision():
    allrows = []
    for digits in [55,75]:
        with m.workdps(digits):
            F = Fold()
            group = []
            for i in range(8):
                q = num('.001')/2**i
                pair = [F.coexist(num(d),q)[0] for d in ['.3','.7']]
                shift = (pair[0]['tM']-pair[1]['tM'])/q**3
                for r in pair:
                    group.append(dict(delta=q,d=r['d'],ratio=r['ratio'],gap=r['gap'],
                                      barrier=r['barrier'],shift=shift))
            allrows.append(group)
    diffs = []
    for a,b in zip(*allrows):
        diff = {k:abs(a[k]-b[k]) for k in ('ratio','gap','barrier','shift')}
        assert max(diff.values())<num('1e-20')
        diffs.append(dict(d=a['d'],delta=a['delta'],**diff))
    save('precision',diffs)
    print('Largest absolute difference',max(max(row[k] for k in ('ratio','gap','barrier','shift')) for row in diffs))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Please enable Python assertions')
    m.dps = 55
    test_reference()
    test_grid()
    precision()
    print('Reference, grid and precision checks passed')
