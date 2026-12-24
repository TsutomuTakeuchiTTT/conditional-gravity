"""Make the two vector figures and the LaTeX table from the archived CSVs."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter, MaxNLocator
from scipy.interpolate import CubicHermiteSpline

plt.rcParams.update({'font.family':'serif','font.size':10,'mathtext.fontset':'stix',
                     'axes.labelsize':12,'axes.spines.right':False,'axes.spines.top':False,
                     'pdf.fonttype':42,'xtick.direction':'in','ytick.direction':'in'})
navy,red,grey = '#154E78','#B8441D','#57636F'


def data(name):
    return np.genfromtxt(Path('results')/(name+'.csv'),names=True,delimiter=',')


def label(ax,c):
    ax.text(.03,.97,'('+c+')',transform=ax.transAxes,va='top',weight='bold')
    ax.grid(axis='y',color='#DFE4E8',lw=.55)
    ax.set_axisbelow(True)


def finish(fig,name):
    fig.savefig(name+'.pdf',bbox_inches='tight',pad_inches=.04)
    fig.savefig(name+'.png',bbox_inches='tight',pad_inches=.04,dpi=240)
    plt.close(fig)


r = data('coexistence')
s = data('shift')
l = data('landscape')
fig,axes = plt.subplots(1,2,figsize=(7.05,2.7),layout='constrained',
                        gridspec_kw={'width_ratios':[1.25,1]})
q = r[1]
X = l['x_over_delta']
fit = CubicHermiteSpline(X,l['value'],l['gradient'])
for i,ax in enumerate(axes):
    label(ax,'ab'[i])
    left,right = [(-.81,1.025),(.991,1.019)][i]
    ax.axvline(1,color=grey,ls=':',lw=1)
    for a,b,color in [(left,1,navy),(1,right,red)]:
        x = np.linspace(a,b,500)
        ax.plot(x,fit(x),color=color,lw=1.65)
    ax.set(xlabel=r'$x/\delta$',xlim=(left,right+.04 if not i else right),
           ylim=(-.038,.59) if not i else (-.003,.033))
    ax.xaxis.set_major_formatter(ScalarFormatter(useOffset=False))
    ax.xaxis.set_major_locator(MaxNLocator(5))
    for j in ('FSA' if not i else 'A'):
        x = q['x'+j]/q['delta']
        ax.plot(x,fit(x),'o' if j!='S' else 'D',color=red if j=='A' else navy,ms=4.5)
        ax.annotate(j,(x,fit(x)),xytext=(-10 if j=='A' else 0,8),textcoords='offset points',ha='center')
    if i:
        ax.annotate('Filling',(1,.028),xytext=(3,0),textcoords='offset points',color=grey,fontsize=9)
axes[0].set_ylabel(r'$(V-V_{\rm F})/\delta^3$')
finish(fig,'R0_wells')
fig,axes = plt.subplots(2,2,figsize=(7.05,4.5),layout='constrained')
for i,(ax,key,yl,lim) in enumerate(zip(axes.flat,['ratio','gap','barrier','shift'],
        [r'$t_{\rm M}/t_c$',r'$(u_{1,{\rm A}}-u_{1,{\rm F}})/\delta$',
         r'$(V_{\rm S}-V_{\rm F})/\delta^3$',r'$\Delta t_{\rm M}/\delta^3$'],
        [.25,1.5,data('critical')[0]['limit_barrier'],s[0]['limit']])):
    label(ax,'abcd'[i])
    ax.set_xscale('log')
    ax.axhline(lim,ls=':',color='0.22',lw=1.3)
    for j in range(2 if i!=3 else 1):
        subset = r[j::2] if i!=3 else s
        ax.plot(subset['delta'],subset[key],['o-','s--'][j],
                mfc='white' if not j else red,color=[navy,red][j] if i!=3 else '#206C58',
                lw=1.25,ms=4.5,label=r'$d='+str(subset['d'][0])+'$' if i!=3 else '')
    ax.set_ylabel(yl)
    if i>=2:
        ax.set_xlabel(r'$\delta$')
    if i==0:
        ax.legend(frameon=False,loc='upper center',fontsize=9)
    lo,hi = ax.get_ylim()
    ax.set_ylim(lo,hi+.2*(hi-lo))
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
finish(fig,'R0_limits')
with open('R0_rows.tex','w') as f:
    for a,b,t in zip(r[::2],r[1::2],s):
        f.write(' & '.join([f"{t['delta']*1e6:g}"]+
                  [f"{x:.8f}" for x in [a['ratio'],b['ratio'],b['gap'],b['barrier'],t['shift']]])+r' \\'+'\n')
