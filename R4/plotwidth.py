from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from verify import read,D
plt.rcParams.update({'font.family':'serif','font.size':10,'mathtext.fontset':'stix',
                     'axes.labelsize':12,'axes.spines.right':False,'axes.spines.top':False,
                     'pdf.fonttype':42,'xtick.direction':'in','ytick.direction':'in'})
fig,(l,r)=plt.subplots(1,2,figsize=(7.25,2.87),layout='constrained')
for ax,label in zip([l,r],'ab'):
    ax.text(.03,.97,'('+label+')',transform=ax.transAxes,va='top',weight='bold')
    ax.grid(axis='y',color='#DFE4E8',lw=.55);ax.set_axisbelow(True)
    ax.set_xlabel(r'Level half-width $d$');ax.set_xticks([430,600,800,1032])
l.axhline(0,lw=.85,color='0.28')
for n,co,ls,mk in [(384,'#57636F',':','^'),(768,'#18765e','-.','D'),(1024,'#B8441D','--','s'),(1536,'#154E78','-','o')]:
    a=read(D/f'width_{n}.csv');g=read(D/f'match_{n}.csv')
    width=[float(x['d']) for x in a];gap=np.array([float(x['gap']) for x in a])
    label=rf'$ {n}\times{a[0]["v"]}$'
    l.plot(width,1e4*gap,color=co,ls=ls,label=label,lw=1.45)
    l.plot(float(g[0]['d']),0,mk,color=co,mfc='white' if n!=1536 else co,ms=5)
    if n==1536:
        r.plot(width,-1e6*np.array([float(x['slope']) for x in a]),color=co,ls=ls,lw=1.5,label='Filled minimum')
        r.plot(width,-1e6*np.array([float(x['slope']) for x in a]),'o',mfc='white',ms=3.6,color=co)
r.axhline(0,color='#B8441D',ls='--',lw=1.4,label='Free minimum')
l.set_ylabel(r'$10^4(C_{\mathrm{A}}-C_{\mathrm{F}})$')
l.set_ylim(-3.6,5.2);r.set_ylim(-.13,2.35)
r.set_ylabel(r'$-10^6\,\mathrm{d}C/\mathrm{d}d$')
l.legend(loc='lower left',fontsize=8.6,frameon=False)
r.legend(loc='upper left',bbox_to_anchor=(.03,.88),fontsize=8.6,frameon=False)
fig.savefig('results/R4_width.pdf',bbox_inches='tight',pad_inches=.05)
