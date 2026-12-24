"""Reoptimization test for Eqs. (80) and (83). Uses the R3 nonlinear solver."""
import os,sys,csv
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
sys.path.insert(0,'../R3')
from multi import Grid,np
from concurrent.futures import ProcessPoolExecutor
def solve(n):
    ref=list(csv.DictReader(open(f'../R4/results/match_{n}.csv')))
    v=int(ref[0]['v']); d=float(ref[0]['d'])
    z=np.load(f'../R4/results/width_{n}.npz')['triplet'][[0,2]]
    dC=float(ref[2]['slope'])
    slope=-dC/(z[0,-1]-z[1,-1])
    E=-.594
    def at(delta):
        grid=Grid(n,v,1720,d+delta)
        x=z.copy();e=E
        for j in range(7):
            x=np.array([grid.solve(y,e,'E',tol=8e-14) for y in x])
            assert grid.theta(x[0])<0 and grid.theta(x[1])>1
            costs=np.array([grid.cost(y) for y in x])
            if j==0:ca=costs[1]
            gap=costs[1]-costs[0]
            if abs(gap)<2e-14:return ca,e,gap
            e-=gap/(x[0,-1]-x[1,-1])
        raise ArithmeticError((n,delta,gap))
    out=[]
    for h in [.2,.1,.05]:
        a,ea,t=at(h);b,eb,u=at(-h)
        row=dict(n=n,v=v,d=d,h=h,dC=dC,fdC=(a-b)/(2*h),dE=slope,fdE=(ea-eb)/(2*h),Eplus=ea,Eminus=eb,max_gap=max(abs(t),abs(u)))
        print(n,h,row['fdC']/dC-1,row['fdE']/slope-1,flush=True)
        assert abs(row['fdE']/slope-1)<1e-4 and abs(row['fdC']/dC-1)<1e-4
        out.append(row)
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:out=sum(pool.map(solve,[1536,1024,768,384]),[])
    with open('results/crossing.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
