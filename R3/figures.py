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
from paths import read
fig,axes=frame()
for ax,(n,v) in zip(axes,[(96,32),(1536,512)]):
    for E,ls in [(-.600,':'),(-.594,'-.')]:
        ax.axhline(E,ls=ls,color=grey,lw=.95)
    for d,color,ls in [(430,navy,'-'),(1032,red,'--')]:
        k=f'{n}_{v}_{d}'
        c=read('curve_'+k)
        ax.plot(col(c,'theta'),col(c,'E'),ls=ls,color=color,lw=1.75,label=f'$d={d}$')
        u=[r for r in read('states_'+k) if r['tag']=='test']
        ax.scatter(col(u,'theta'),col(u,'E'),color=color,s=31,edgecolors='white',linewidths=.5,zorder=5)
    ax.set(xlim=(-1.03,2.24),ylim=(-.611,-.576),xlabel=r'$\theta$')
    ax.text(.97,.965,rf'$ {n}\times {v} $',ha='right',va='top',transform=ax.transAxes)
    ax.set_yticks([-.61,-.605,-.6,-.594,-.59,-.585,-.58])
    ax.ticklabel_format(useOffset=False)
axes[0].set_ylabel(r'$\mathcal{E}$')
axes[0].legend(loc='upper center',bbox_to_anchor=(.44,.99),frameon=False,fontsize=8.6)
finish(fig,'R3_branches')
fig,(l,r)=frame()
rows=read('comparisons')
for ratio,mark,ls in [(3,'o','-'),(2,'s','--')]:
    for d,color in [(430,navy),(1032,red)]:
        a=sorted([z for z in rows if z['tag']=='equal' and int(z['n'])==ratio*int(z['v']) and int(z['n'])>=96 and int(z['d'])==d],key=lambda z:int(z['v']))
        b=sorted([z for z in rows if z['tag']=='test' and int(z['n'])==ratio*int(z['v']) and int(z['n'])>=128 and int(z['d'])==d],key=lambda z:int(z['v']))
        for ax,u,y in [(l,a,col(a,'E')),(r,b,col(b,'gap')*1e4)]:
            ax.plot(col(u,'v'),y,ls=ls,color=color,marker=mark,ms=4,mfc='white' if ratio==2 else color,label=rf'$ {d},\ {ratio}:1$')
for ax,xx in zip([l,r],[[32,64,128,256,512],[64,128,256,512]]):
    ax.set_xscale('log',base=2)
    ax.set_xticks(xx,[str(z) for z in xx]);ax.set_xlabel('$N_v$')
l.axhline(-.594,color=grey,ls=':',lw=.9)
r.axhline(0,color=grey,lw=.85)
l.set_ylabel(r'$\mathcal{E}_{\mathrm{M}}$');r.set_ylabel(r'$10^4\,\Delta C$')
l.set_ylim(-.6025,-.5915);r.set_ylim(-4.6,13.7)
legend(l,'lower right',n=2)
finish(fig,'R3_cost')
fig,(l,r)=frame()
for ax,d in zip([l,r],[430,1032]):
    for n,v,color,ls,lw in [(192,64,grey,':',1.3),(384,128,green,'--',1.25),(1536,512,navy,'-',1.5)]:
        x=np.load(f'results/dual_{n}_{v}_{d}.npz')['test_2']
        j=np.arange(v+1,dtype=float)
        K=.675/v**2*np.diff(j**5)/np.diff(j**3)
        H=x[:n,None]-x[-1]*K+np.log(np.array([1.,2.,1.])@np.exp(x[n:-1])/(4*1720))
        top=(H>0).sum(1);m=np.count_nonzero(top)
        ax.step(np.arange(m+1)/n,1.5*top[:m+1]/v,where='post',lw=lw,ls=ls,color=color,label=rf'$ {n}\times{v}$')
        if n==1536:
            ax.fill_between(np.arange(m+1)/n,0,1.5*top[:m+1]/v,step='post',color=navy,alpha=.09)
    ax.set(xlim=(0,.046),ylim=(0,1.73),xlabel='$r$')
    ax.text(.96,.96,f'$d={d}$',va='top',ha='right',transform=ax.transAxes)
l.set_ylabel('$v$')
legend(l,'lower left')
finish(fig,'R3_domain')
