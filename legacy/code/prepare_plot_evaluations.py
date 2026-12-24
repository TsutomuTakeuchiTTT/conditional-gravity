"""Re-evaluate the unchanged KKT model solely for Figures 1 and 5.
This does not repeat the original full experiment grid.
"""
from pathlib import Path
import json, sys, numpy as np
B=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(B/'code'))
from audit_unfolding import CriticalNewton,ShiftedFamily,gauss_integral
m=CriticalNewton(); rec={"provenance":"Additional plotting evaluations of the unchanged archived KKT model, not a new physical simulation.","capacity":[],"landscape":{},"max_hard_residual":0.}
# Smooth one-sided conditional curvature, entirely independent of the Newton field.
for width in [.3,.7]:
 f=ShiftedFamily(m,0.,width); ys=np.r_[0.,np.geomspace(1e-7,1.2e-2,70)]
 rows=[]
 for y in ys:
  sol=f.binary(float(y)); rows.append([float(y),sol['J2'],sol['jp'],sol['residual']])
 rec['capacity'].append(dict(width=width,kappa=f.kappa,columns=['excess','J_second','J_first','binary_residual'],rows=rows))
# Exact reduced cost landscape at the archived equal-value solution.
u=json.loads((B/'data/unfolding_results.json').read_text())
c=next(v for v in u['cases'] if v['width']==.7 and v['delta']==.001)
f=ShiftedFamily(m,c['delta'],c['width']);t=c['t_equal'];xf=c['free']['rho'];xs=c['saddle']['rho'];xa=c['active']['rho'];delta=c['delta']
xx=np.unique(np.r_[np.linspace(-.00092,delta,125),np.linspace(delta,xa+9e-6,60),xf,xs,xa])
y=np.zeros_like(xx)
# Integrate exact reduced gradient separately on each interval; retain constraints at every point.
def grad(x):
 d=m.constrained_bg(float(x),t);rec['max_hard_residual']=max(rec['max_hard_residual'],d['residual'])
 return d['Phi_rho']+(f.binary(float(x-delta))['jp'] if x>delta else 0.)
for j in range(1,len(xx)):y[j]=y[j-1]+gauss_integral(grad,float(xx[j-1]),float(xx[j]),6)
y-=y[np.argmin(abs(xx-xf))]
rec['landscape']=dict(delta=delta,width=.7,t=t,xf=xf,xs=xs,xa=xa,b=-m.B,rows=np.c_[xx,y].tolist(),barrier_archive=c['barrier'],gap_rebuilt=float(y[np.argmin(abs(xx-xa))]),barrier_rebuilt=float(y[np.argmin(abs(xx-xs))]),max_binary_residual=f.max_binary_residual)
(B/'data/plot_evaluations.json').write_text(json.dumps(rec,indent=2))
print(json.dumps({k:v for k,v in rec['landscape'].items() if k!='rows'},indent=2))
print('Max hard residual',rec['max_hard_residual'])
