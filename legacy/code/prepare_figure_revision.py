"""Plot-only re-evaluation of the archived, unchanged Newton/KKT model.
No new equilibrium point or physical parameters are fitted. Adds resolution
around and to the right of the already archived active minimum for Fig. 5.
"""
from pathlib import Path
import json, sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
from audit_unfolding import CriticalNewton,ShiftedFamily,gauss_integral
base=json.loads((ROOT/'data/plot_evaluations.json').read_text())['landscape']
m=CriticalNewton(); f=ShiftedFamily(m,base['delta'],base['width'])
t=base['t'];delta=base['delta'];xf=base['xf'];xa=base['xa'];xs=base['xs']
max_hard=0.
def grad(x):
 global max_hard
 sol=m.constrained_bg(float(x),t)
 max_hard=max(max_hard,sol['residual'])
 return sol['Phi_rho']+(f.binary(float(x-delta))['jp'] if x>delta else 0.)
# Include stationary points exactly; split at the nonsmooth boundary.
xx=np.unique(np.r_[np.asarray(base['rows'])[:,0],
                 np.linspace(.98*delta,delta,41),np.linspace(delta,1.045*delta,151),
                 xf,xs,xa])
y=np.zeros_like(xx)
for i in range(1,len(xx)):
 y[i]=y[i-1]+gauss_integral(grad,float(xx[i-1]),float(xx[i]),6)
y-=y[np.argmin(abs(xx-xf))]
rec={k:v for k,v in base.items() if k!='rows'}
rec.update(rows=np.c_[xx,y].tolist(),
           max_hard_residual=max_hard,max_binary_residual=f.max_binary_residual,
           equal_gap_revised=float(y[np.argmin(abs(xx-xa))]),
           barrier_revised=float(y[np.argmin(abs(xx-xs))]),
           provenance='Plot-only KKT re-evaluation. Original model, delta, width, t, and stationary points are unchanged. Expanded right domain and dense sampling around the capacity boundary.')
(ROOT/'data/landscape_v03.json').write_text(json.dumps(rec,indent=2))
print(json.dumps({k:v for k,v in rec.items() if k!='rows'},indent=2))
