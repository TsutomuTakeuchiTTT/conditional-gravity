"""Figures for the Japanese v0.3 manuscript.
One axes per exported figure; Fig. 5 and its detail are assembled by LaTeX.
All numerical points come from archived data. Only the landscape sampling is
re-evaluated by prepare_figure_revision.py, at unchanged model parameters.
No manually chosen colors are used; symbols and line styles carry the labels.
"""
from pathlib import Path
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'; PREVIEW=ROOT/'previews'; PREVIEW.mkdir(exist_ok=True)
load=lambda n:json.loads((DATA/n).read_text())
u=load('unfolding_results.json'); c=load('critical_results.json')
p=load('plot_evaluations.json'); la=load('landscape_v03.json')
manifest=[]
(ROOT/'provenance').mkdir(exist_ok=True)

def canvas(w=6.5,h=3.85):
 fig=plt.figure(figsize=(w,h),layout='constrained')
 ax=fig.add_subplot(111)
 ax.tick_params(labelsize=10,direction='in',top=True,right=True)
 return fig,ax

def finish(fig,ax,name,source,legend=True,**legkw):
 ax.xaxis.label.set_size(11.5);ax.yaxis.label.set_size(11.5)
 if legend and ax.get_legend_handles_labels()[0]:
  ax.legend(fontsize=9,frameon=False,**legkw)
 fig.savefig(ROOT/f'{name}.pdf',bbox_inches='tight',metadata={'Title':name})
 fig.savefig(PREVIEW/f'{name}.png',dpi=180,bbox_inches='tight')
 plt.close(fig)
 manifest.append({'file':f'{name}.pdf','source':source})

fig,ax=canvas()
ax.plot([-6,0],[0,0],'-',linewidth=1.5,label=r'Inactive: $J_j^{\prime\prime}=0$')
ax.plot(0,0,'o',fillstyle='none',markersize=6)
for ca,sty,mk in zip(p['capacity'],['-','--'],['o','s']):
 z=np.asarray(ca['rows']);z=z[z[:,0]>0]
 ax.plot(z[:,0]*1e3,z[:,1],sty,linewidth=1.8,
         label=fr"Active: $d={ca['width']}$, $\kappa_j={ca['kappa']:.3f}$")
 ax.plot(0,ca['kappa'],mk,fillstyle='none',markersize=6)
ax.axvline(0,linestyle=':',linewidth=.8)
ax.set(xlabel=r'Density excess $10^3(u_j-u_{\rm cap})$',
       ylabel=r'Additional information curvature $J_j^{\prime\prime}$',
       xlim=(-6,12),ylim=(-.18,3.87))
finish(fig,ax,'fig01_capacity_curvature','plot_evaluations.json/capacity; original evaluations',loc='center right')

rows=list(csv.DictReader((DATA/'regular_finite_differences.csv').open()))
fig,ax=canvas()
for width,mk,ls in zip([.35,.75],['o','s'],['-','--']):
 rr=sorted([v for v in rows if float(v['width'])==width],key=lambda v:float(v['abs_energy_step']))
 x=np.array([float(v['abs_energy_step']) for v in rr]);y=np.array([float(v['response_ratio_fd']) for v in rr]);th=float(rr[0]['response_ratio_theory'])
 ax.semilogx(x,y,mk+ls,markersize=4.7,label=fr'$d={width}$: nonlinear difference')
 ax.plot(x,np.full_like(x,th),':',linewidth=1.4,label=fr'Contact prediction: {th:.5f}')
ax.set(xlabel=r'One-sided energy step $|\Delta\mathcal{E}|$',ylabel=r'Response ratio $\eta_{\rm A}/\eta_{\rm F}$',ylim=(0,.51))
finish(fig,ax,'fig02_regular_response','regular_finite_differences.csv; unchanged nonlinear solutions',loc='center right')

fig,ax=canvas(6.6,4.15)
f=sorted(c['free_square_root_checks'],key=lambda v:abs(v['t']))
x=np.array([abs(v['t']) for v in f]);y=np.array([abs(v['rho']) for v in f])
ax.loglog(x,y,'x-',markersize=4.5,label=r'Inactive BG, $t<0$')
ax.loglog(x,c['sqrt_coefficient']*np.sqrt(x),':',linewidth=1.3,label=r'BG prediction $|x|\propto |t|^{1/2}$')
for ca,mk,ls in zip(c['level_cases'],['o','s'],['-','--']):
 rr=sorted(ca['nonlinear_checks'],key=lambda v:v['t']);x=np.array([v['t'] for v in rr]);y=np.array([v['rho'] for v in rr])
 ax.loglog(x,y,mk+ls,markersize=4.5,label=fr"Active $d={ca['width']}$, $t>0$")
 ax.loglog(x,ca['eta_active_formula']*x,':',linewidth=1.3,label=fr"$|L|t/\kappa_j$, $d={ca['width']}$")
ax.set(xlabel=r'Energy distance $|t|=|\mathcal{E}-\mathcal{E}_*|$',ylabel=r'Contact-density distance $|x|$')
finish(fig,ax,'fig03_critical_scaling','critical_results.json; original points and theoretical asymptotes',loc='lower right')

L=u['coefficients']['L'];b=-u['coefficients']['B3']
fig,ax=canvas(7.1,4.75)
x=np.linspace(-.00104,.00104,500)
ax.plot(x*1e3,b*x*x/2*1e6,'--',label=r'Leading contact $\tau_c=b\delta^2/2$')
xp=x[x>=0]
ax.plot(xp*1e3,b*xp*xp/8*1e6,':',linewidth=1.6,label=r'Leading equal cost $\tau_{\rm M}=b\delta^2/8$')
ct={v['delta']:v['contact']['t'] for v in u['cases']};ct.update({v['delta']:v['contact']['t'] for v in u['negative_offsets']})
ax.plot(np.array(list(ct))*1e3,L*np.array(list(ct.values()))*1e6,'x',markersize=6,label='Nonlinear contact')
for width,mk in zip([.3,.7],['o','s']):
 rr=sorted([v for v in u['cases'] if v['width']==width],key=lambda v:v['delta'])
 ax.plot([v['delta']*1e3 for v in rr],[L*v['t_equal']*1e6 for v in rr],mk,fillstyle='none',markersize=6,label=fr'Nonlinear equal cost, $d={width}$')
ax.axhline(0,linewidth=.6)
ax.text(0,2.38,'One inactive minimum',ha='center',fontsize=10.4)
ax.text(-.72,.34,'One active\nminimum',ha='center',va='center',fontsize=10.2)
ax.annotate('Two local minima\n+ one saddle', xy=(.83,1.02), xytext=(.76,2.75), ha='center', va='center', fontsize=10.0, arrowprops={'arrowstyle':'->','lw':.8})
ax.text(0,-.57,'One active minimum',ha='center',va='center',fontsize=10.4)
ax.set(xlabel=r'Capacity offset $10^3\delta$',ylabel=r'Oriented energy offset $10^6\tau$',xlim=(-1.065,1.065),ylim=(-.95,3.7))
finish(fig,ax,'fig04_unfolding_curves','unfolding_results.json; leading local region annotations, not exact finite-offset shading',loc='upper center',bbox_to_anchor=(.5,1.35),ncol=2)

arr=np.asarray(la['rows']);scale=la['b']*la['delta']**3
scaled=arr[:,0]/la['delta'];value=arr[:,1]/scale
# One full figure and one separate close-up, not a multi-axes plot.
for detail,name in [(False,'fig05_equal_cost_landscape'),(True,'fig05b_active_minimum_zoom')]:
 fig,ax=canvas(6.5,3.65 if not detail else 2.65)
 ax.plot(scaled,value,'-',linewidth=1.7,label='Reduced full-kernel Newton cost')
 pts=[(la['xf'],'o','Inactive minimum'),(la['xs'],'x','Saddle'),(la['xa'],'s','Active minimum')]
 for pos,mk,label in pts:
  if detail and pos<la['delta']*.98:continue
  j=np.argmin(abs(arr[:,0]-pos)); ax.plot(pos/la['delta'],value[j],mk,markersize=6.5,label=label)
 j=np.argmin(abs(scaled-1.))
 ax.plot(1.,value[j],'D',fillstyle='none',markersize=6,label='Capacity boundary')
 ax.axvline(1.,linestyle=':',linewidth=.9)
 ax.set(xlabel=r'Scaled contact density $x/\delta$',ylabel=r'$(F-V_{\rm F})/(b\delta^3)$')
 if detail:
  ax.set(xlim=(.995,1.015),ylim=(-.00012,.0042))
  ax.ticklabel_format(axis='y',style='sci',scilimits=(0,0),useMathText=True)
  finish(fig,ax,name,'landscape_v03.json; same exact-cost evaluations, detail only',loc='upper center',bbox_to_anchor=(.50,1.32),ncol=2)
 else:
  ax.set(xlim=(-.94,1.05),ylim=(-.0045,.097))
  ax.annotate('Equal minima',xy=(la['xf']/la['delta'],0),xytext=(-.75,.030),fontsize=9.3,arrowprops={'arrowstyle':'->','lw':.8})
  ax.text(.84,.087,'Active well:\nsee detail below',ha='center',fontsize=9.3)
  finish(fig,ax,name,'landscape_v03.json; plot-only expanded-domain reevaluation',loc='upper left')

fig,ax=canvas()
for width,mk,ls in zip([.3,.7],['o','s'],['-','--']):
 rr=sorted([v for v in u['cases'] if v['width']==width],key=lambda v:v['delta'])
 ax.plot([v['delta']*1e3 for v in rr],[v['equal_over_contact'] for v in rr],mk+ls,markersize=5,label=fr'Nonlinear model: $d={width}$')
ax.axhline(.25,linestyle=':',linewidth=1.3,label=r'Leading limit $1/4$')
ax.set(xlabel=r'Positive capacity offset $10^3\delta$',ylabel=r'Equal-cost location $t_{\rm M}/t_c$',xlim=(0,1.05),ylim=(.245,.290))
finish(fig,ax,'fig06_quarter_law','unfolding_results.json; unchanged ratios on a linear axis',loc='upper left')

fig,ax=canvas()
rr=sorted([v for v in u['cases'] if v['width']==.7],key=lambda v:v['delta']); x=np.array([v['delta'] for v in rr])*1e3
ax.plot(x,[v['density_jump_over_delta']/1.5 for v in rr],'o-',markersize=5,label=r'Density gap / $(3\delta/2)$')
ax.plot(x,[v['barrier_over_delta3']/(b/12) for v in rr],'s--',markersize=5,label=r'Barrier / $(b\delta^3/12)$')
ax.axhline(1,linestyle=':',linewidth=1.3,label='Leading asymptotic value')
ax.set(xlabel=r'Positive capacity offset $10^3\delta$',ylabel='Nonlinear value / leading prediction',xlim=(0,1.05),ylim=(.988,1.022))
finish(fig,ax,'fig07_gap_barrier','unfolding_results.json; unchanged normalized gap and barrier',loc='upper left')

fig,ax=canvas()
sd=sorted(u['shape_difference'],key=lambda v:v['delta'])
ax.plot([v['delta']*1e3 for v in sd],[v['coefficient'] for v in sd],'o-',markersize=5,label='Difference of nonlinear equal-cost roots')
ax.axhline(sd[0]['predicted_limit'],linestyle=':',linewidth=1.3,label='Predicted cubic coefficient')
ax.set(xlabel=r'Positive capacity offset $10^3\delta$',ylabel=r'$(t_{\rm M}^{(d=0.3)}-t_{\rm M}^{(d=0.7)})/\delta^3$',xlim=(0,1.05),ylim=(.0405,.0451))
finish(fig,ax,'fig08_level_shape_shift','unfolding_results.json; unchanged shape differences on a linear axis',loc='upper left')

fig,ax=canvas()
for width,mk,ls in zip([.35,.75],['o','s'],['-','--']):
 rr=sorted([v for v in rows if float(v['width'])==width],key=lambda v:float(v['abs_energy_step']))
 x=np.array([float(v['abs_energy_step']) for v in rr]);ratio=np.array([float(v['response_ratio_fd'])/float(v['response_ratio_theory']) for v in rr]);err=np.abs(ratio-1)
 good=err>0
 ax.loglog(x[good],err[good],mk+ls,markersize=5,label=fr'$d={width}$')
ax.set(xlabel=r'One-sided energy step $|\Delta\mathcal{E}|$',ylabel=r'Relative error $|R_{\rm FD}/R_{\rm th}-1|$')
finish(fig,ax,'fig09_regular_response_error','regular_finite_differences.csv; relative error of unchanged ratios',loc='best')

(ROOT/'provenance'/'figure_manifest_v03.json').write_text(json.dumps(manifest,indent=2))
print(f'Created {len(manifest)} vector PDF assets and PNG previews in {ROOT}.')
