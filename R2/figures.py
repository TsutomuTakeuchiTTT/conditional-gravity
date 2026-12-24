from audit_r2 import read
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
plt.rcParams.update({'font.family':'serif','font.size':10,'mathtext.fontset':'stix',
                     'axes.labelsize':12,'axes.spines.right':False,'axes.spines.top':False,
                     'pdf.fonttype':42,'xtick.direction':'in','ytick.direction':'in'})
navy,red,grey,green='#154E78','#B8441D','#57636F','#18765e'
def frame():
    fig,axes=plt.subplots(1,2,figsize=(7.2,2.76),layout='constrained')
    for ax,label in zip(axes,'ab'):
        ax.text(.03,.97,'('+label+')',transform=ax.transAxes,va='top',weight='bold',bbox=dict(facecolor='white',edgecolor='none',pad=.3))
        ax.grid(axis='y',color='#DFE4E8',lw=.55);ax.set_axisbelow(True)
    return fig,axes
def finish(fig,name):
    fig.savefig(Path('../supplement')/(name+'.pdf'),bbox_inches='tight',pad_inches=.04)
    plt.close(fig)
def col(rows,k):return np.array([float(x[k]) for x in rows])
def legend(ax,loc='best',n=1):ax.legend(loc=loc,frameon=False,fontsize=8.8,ncol=n,handlelength=1.9,handletextpad=.4,columnspacing=.8)
fig,(l,r)=frame()
p=read('profiles')
l.axhline(0,color='0.4',lw=.8)
for n,color,ls in [(20,grey,':'),(24,navy,'-'),(32,red,'--')]:
    z=[x for x in p if int(x['nr'])==n and 5.8<=float(x['a'])<=7.95]
    l.plot(col(z,'a'),col(z,'dE'),color=color,ls=ls,lw=1.6,label=r'$N_r='+str(n)+'$')
    if n>20:
        a=next(x for x in read('folds') if int(x['nr'])==n and x['V']=='1.5' and x['nv']=='4')
        l.scatter([float(a['a'])],[0],color=color,marker='o' if n==24 else 's',s=19,zorder=5)
l.set_ylim(-.19,.19);l.set_xlim(5.8,7.95);l.set_xlabel(r'$a=\log(\beta\rho_1)$');l.set_ylabel(r'$\mathrm{d}\mathcal{E}/\mathrm{d}a$')
legend(l,'upper left',3)
l.get_legend().set_bbox_to_anchor((.08,1.01))
for n,color,ls,mark in [(4,navy,'-','o'),(8,red,'--','s'),(16,green,'-.','^')]:
    z=[x for x in read('comparisons') if x['nr']=='24' and int(x['nv'])==n and x['V']=='1.5' and x['frac']=='0.6']
    r.loglog(col(z,'eps'),col(z,'ratio')-.25,marker=mark,ms=4,color=color,ls=ls,label=r'$N_v='+str(n)+'$')
r.set_xlabel(r'$\epsilon=(c-c_*)/c_*$');r.set_ylabel(r'$t_{\rm M}/t_c-1/4$');r.set_ylim(1e-5,.25)
legend(r,'lower right');finish(fig,'R2_folds')
fig,(l,r)=frame()
a=list(csv.DictReader(open('endpoint_scaling.csv')))
sets=[('0.25',navy,'-','o'),('0.6',red,'--','s')]
l.axhline(1720,ls=':',lw=1,color=grey)
l.text(18,1712,r'$c=1720$',color=grey,fontsize=9)
for frac,color,ls,mark in sets:
    z=[x for x in a if x['frac']==frac]
    x=col(z,'nv')
    l.vlines(x,col(z,'cstar'),col(z,'cend'),colors=color,lw=3.7 if frac=='0.25' else 1.6)
    l.scatter(x,col(z,'cend'),marker=mark,color=color,s=22,zorder=4,label=r'$d/c='+frac+'$')
    r.plot(x,col(z,'scaled_eps'),marker=mark,color=color,ls=ls,label=r'$d/c='+frac+'$',ms=4.5)
l.scatter(x,col(z,'cstar'),marker='o',facecolors='white',edgecolors='black',s=15,zorder=5,label=r'$c_*$')
l.set_ylim(1644,1763);l.set_ylabel(r'$c$');legend(l,'lower right')
r.set_ylim(2.65,3.85);r.set_ylabel(r'$N_v^3\,\epsilon_{\rm end}$');legend(r,'center right',2)
for ax in (l,r):ax.set_xlabel(r'$N_v$');ax.set_xticks(x);ax.set_xlim(2,26)
finish(fig,'R2_range')
fig,(l,r)=frame()
for frac,color,ls,mark in sets:
    z=[x for x in a if x['frac']==frac]
    for ax,key,lab in [(l,'err_D',r'$|9D_{\rm e}/5-1|$'),(r,'err_T',r'$|18T_{\rm e}-1|$')]:
        ax.semilogy(x,abs(col(z,key)),marker=mark,color=color,ls=ls,label=r'$d/c='+frac+'$',ms=4.5)
        ax.set_xlabel(r'$N_v$');ax.set_ylabel(lab);ax.set_xticks(x);ax.set_xlim(2,26);ax.set_ylim(1.5e-4,.42)
        ax.axvline(18,ls=':',color=grey,lw=.9)
for ax in l,r:legend(ax,'upper right')
finish(fig,'R2_scale')
