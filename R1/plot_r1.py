from stats import read
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({'font.family':'serif','font.size':10,'mathtext.fontset':'stix',
                     'axes.labelsize':12,'axes.spines.right':False,'axes.spines.top':False,
                     'pdf.fonttype':42,'xtick.direction':'in','ytick.direction':'in'})
navy,red,grey = '#154E78','#B8441D','#57636F'
def frame():
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.65),layout='constrained')
    for ax,label in zip(axes,'ab'):
        ax.text(.035,.97,'('+label+')',transform=ax.transAxes,va='top',weight='bold')
        ax.grid(axis='y',color='#DFE4E8',lw=.55)
        ax.set_axisbelow(True)
    return fig,axes
def finish(fig,name):
    fig.savefig(name+'.pdf',bbox_inches='tight',pad_inches=.04)
    fig.savefig(name+'.png',bbox_inches='tight',pad_inches=.04,dpi=240)
def col(rows,k):
    return np.array([float(x[k]) for x in rows])
f=read('folds')
c=read('comparisons')
w=read('switch')
fig,(l,r)=frame()
for sign,mark,color in [('-','o',navy),('+','s',red)]:
    a=[x for x in f if x['family']=='axis' and x['case'][-1]==sign]
    l.scatter(np.arange(6),1000*(col(a,'cstar')-1.2),marker=mark,s=27,color=color,label=sign+' step')
l.set_xticks(range(6),[r'$K_1$',r'$K_2$',r'$K_3$',r'$r_1$',r'$r_2$',r'$r_3$'])
l.set_ylim(-2,2.55)
l.set_xlim(-.4,5.4)
l.axhline(0,color=grey,ls=':',lw=1)
l.set_ylabel(r'$10^3(c_* - 1.2)$')
l.legend(frameon=False,loc='upper right',fontsize=9,ncol=2,handletextpad=.2,columnspacing=.8)
for i,(fam,label,mark,ls,color) in enumerate([('axis','Shell perturbations','o','-',navy),('profile','Quadratic profile','s','--',red)]):
    y=[]
    for k in range(8):
        a=[x for x in c if x['family']==fam and int(x['k'])==k]
        y.append(max(abs(col(a,'ratio')-.25)))
    r.semilogy(range(8),y,mark+ls,ms=4,color=color,lw=1.4,label=label)
r.set_xticks(range(8))
r.set_ylim(1.2e-4,.28)
r.set_ylabel(r'$\max\, |t_{\rm M}/t_c-1/4|$')
r.set_xlabel(r'$k\quad (\delta=10^{-3}/2^k)$')
r.legend(loc='upper right',frameon=False,fontsize=8.5,handlelength=1.7)
finish(fig,'R1_folds')
fig,(l,r)=frame()
a=[x for x in f if x['family']=='profile' and x['case'] not in ['Q5499','Q5501']]
l.plot(col(a,'q'),col(a,'cstar'),'-o',color=navy,lw=1.35,ms=4)
l.scatter([.55],[float(a[8]['cstar'])],s=54,facecolor='white',edgecolor=red,lw=1.6,zorder=4)
l.set_xlabel(r'$q$')
l.set_ylabel(r'$c_*=u_{1,*}$')
l.set_xticks([.51,.53,.55,.57])
l.set_ylim(1,3.6)
l.axhline(2.51,color=grey,ls=':',lw=1)
l.text(.512,2.61,r'$c=2.51$',color=grey)
for d,mark,ls,color in [('0.3','o','-',navy),('0.7','s','--',red)]:
    a=[x for x in w if x['case']=='Q5500' and x['d']==d]
    t=col(a,'t')
    r.plot((t-t[4])*1e9,col(a,'difference')*1e10,mark+ls,color=color,ms=4,lw=1.35,label=r'$d='+d+'$')
r.axvspan(-.938830384909,.938830384909,color='#dee9e5',alpha=.8,zorder=0)
r.axhline(0,ls='-',lw=.7,color=grey)
r.axvline(0,ls=':',lw=1,color=grey)
r.set_ylabel(r'$10^{10}(V_{\rm A}-V_{\rm F})$')
r.set_xlabel(r'$10^9(\mathcal{E}-\mathcal{E}_{\rm mid})$')
r.set_ylim(-5.5,7.3)
r.legend(loc='upper right',frameon=False,fontsize=9,ncol=2,columnspacing=.8,handlelength=1.5,handletextpad=.3)
finish(fig,'R1_order')
fig,(l,r)=frame()
for q,color,ls in [('0.545',navy,'-'),('0.55',red,'--')]:
    a=sorted([x for x in read('extent') if x['q']==q],key=lambda x:float(x['minus_h']))
    x=col(a,'minus_h')*1000
    for ax,key in [(l,'delta'),(r,'lambdaA')]:
        y=col(a,key)*1000
        ax.plot(x,y,ls,color=color,lw=1.6,label=r'$q='+q+'$')
        ix=np.argmin(abs(col(a,'lambdaA')))
        ax.scatter(x[ix],y[ix],color=color,marker='o' if color==navy else 's',s=25,zorder=3)
        ax.set_xlabel(r'$-10^3 h$')
l.set_ylabel(r'$10^3(c-c_*)$')
l.set_ylim(0,21)
l.legend(loc='lower right',frameon=False,fontsize=9)
r.set_ylabel(r'$10^3\lambda_{\rm min,A}$')
r.set_ylim(-2,46)
r.legend(loc='upper right',frameon=False,fontsize=9)
finish(fig,'R1_extent')
