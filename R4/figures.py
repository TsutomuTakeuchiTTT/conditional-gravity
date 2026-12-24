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
from sphere import OUT,table,c
fig,(l,r)=frame()
with open(OUT/'spheres.csv') as f:rows=list(csv.DictReader(f))
for rec,colr,ls,lbl in zip([rows[0],rows[2],rows[3]],[grey,navy,red],[':','-','--'],['Free',r'$d=430$',r'$d=1032$']):
    u={k:float(v) for k,v in rec.items()}
    A,B,d,psi=(u[k] for k in ('A','B','d','psi'))
    e=c+np.array([-d,0,d])
    a=np.exp([u['z0'],u['z1'],0.]);a/=sum(a)
    E=np.linspace(0,psi,1600)
    q,H=table(A-B*(1-E/psi),a,e)
    l.plot(E,q@e,color=colr,ls=ls,label=lbl,lw=1.8)
    rad,Y,M,rho=np.loadtxt(OUT/f'profile_{A:g}_{int(d)}.csv',delimiter=',',skiprows=1).T
    r.semilogx(rad[1:],M[1:],color=colr,ls=ls,lw=1.8,label=lbl)
l.axhline(c,ls='-.',lw=.7,color='0.45')
l.set(xlabel=r'$\epsilon_{\mathrm{b}}-\epsilon$',ylabel=r'$u(\epsilon)$',xlim=(0,11.7),ylim=(0,2450))
r.set(xlabel=r'$r$',ylabel=r'$M(<r)$',xlim=(.001,1),ylim=(0,1.06))
legend(l,'center left')
finish(fig,'R4_support')
