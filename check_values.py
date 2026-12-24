"""Check plotted measurements and paper-level invariants, independent of PDF metadata."""
import sys,json,csv,math
from pathlib import Path
root=Path(__file__).resolve().parent
ref=Path(sys.argv[1]) if len(sys.argv)>1 else root
def rows(s):
    with (root/s).open() as f:return list(csv.DictReader(f))
def data(k,base=root):return json.loads((base/'legacy/data'/(k+'.json')).read_text())
def close(a,b,rtol=1e-6,atol=1e-13):
    if not math.isclose(float(a),float(b),rel_tol=rtol,abs_tol=atol):raise ValueError((a,b))
def check():
    v=data('selected_identity_results_v04')
    assert v['capacity_kappa_symbolic_residual']==v['equal_cost_cubic_formula_residual']=='0'
    close(v['disjoint_mixed_fisher']['mixed_hessian'],.0012486093354745)
    q=data('plot_evaluations')
    for a,b,k in zip(q['capacity'],data('plot_evaluations',ref)['capacity'],[3.5046728972,.4529849323],strict=True):
        close(a['kappa'],k)
        for x,y in zip(a['rows'],b['rows'],strict=True):
            close(x[0],y[0]);close(x[1],y[1])
    r=rows('legacy/data/regular_finite_differences.csv')
    assert len(r)==14
    for a in r:
        target={.35:.09249116998335,.75:.43642279294267}[float(a['width'])]
        close(a['response_ratio_theory'],target)
        close(float(a['response_ratio_fd'])/target-1,float(a['eta_active_fd'])/float(a['eta_active_theory'])-1)
        assert abs(float(a['full_kkt_residual']))<1e-10
    c=data('critical_results');cc=data('critical_results',ref)
    close(c['beta_star'],26.551334651046)
    for a,b in zip([c['free_square_root_checks']]+[e['nonlinear_checks'] for e in c['level_cases']],
                   [cc['free_square_root_checks']]+[e['nonlinear_checks'] for e in cc['level_cases']],strict=True):
        for x,y in zip(a,b,strict=True):
            close(x['t'],y['t']);close(x['rho'],y['rho'],2e-4,5e-11)
    u=data('unfolding_results')
    r0=rows('R1/R0/results/coexistence.csv')
    assert len(u['cases'])==8 and len(r0)==16
    for a in u['cases']:
        b=next(z for z in r0 if float(z['delta'])==a['delta'] and float(z['d'])==a['width'])
        for k,j in [('equal_over_contact','ratio'),('density_jump_over_delta','gap'),('barrier_over_delta3','barrier')]:close(a[k],b[j])
        close(a['contact']['t'],b['tc'],2e-5,1e-16)
        for lab,idx in [('free',0),('saddle',1),('active',0)]:
            assert sum(t<0 for t in a[lab]['energy_eigenvalues'])==idx
    for a,b in zip(u['shape_difference'],rows('R1/R0/results/shift.csv')[:4],strict=True):
        close(a['delta'],b['delta']);close(a['coefficient'],b['shift'],1e-4)
    la=data('landscape_v03')
    assert la['xf']<0<la['xs']<la['delta']<la['xa']
    close(la['barrier_revised'],4.8361748688e-10,1e-6,1e-19)
    assert abs(la['equal_gap_revised'])<1.e-15
    for v,w in zip(la['rows'],data('landscape_v03',ref)['rows'],strict=True):
        close(v[0],w[0],1e-6,1e-10);close(v[1],w[1],2e-5,1e-16)
    for n,d in [(384,908.291341),(768,849.075021),(1024,840.160730),(1536,833.160452)]:
        g=rows('R4/results/match_%s.csv'%n)
        assert [int(s['negative']) for s in g]==[0,1,0]
        close(g[-1]['d'],d,1e-7)
        assert abs(float(g[0]['cost'])-float(g[-1]['cost']))<1e-10
        w=rows('R4/results/width_%s.csv'%n)
        assert len(w)==17 and min(float(s['ev']) for s in w)>.11
        assert all(float(s['slope'])<0 for s in w)
        assert float(w[0]['gap'])>0>float(w[-1]['gap'])
    b=[s for s in rows('R5/results/spheres_check.csv') if s['order']=='26']
    assert len(b)==4
    for s in b:assert abs(float(s['diff_energy']))<1e-7
    print('Key observables and classifications verified.')
if __name__=='__main__':check()
