"""Figure: a receiver's own track and the receiver positions stored in its malicious records (sudden-stop archive, highway test)."""
from revision_experiments import *
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Liberation Serif','DejaVu Serif'],'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':600})
fig,ax=plt.subplots(1,2,figsize=(6.2,2.9)); b=benign(HW,'Test')[0]; pos={}
for i,p in enumerate(map(tuple,b['rp'])): pos.setdefault(p,i)
for k,a in enumerate(('randomPositionOffset','suddenStop')):
    d=D(HW,a);e=np.hypot(*(d['rp_released']-d['rp']).T);m=(d['y']==1)&(e>1e-6);r,c=np.unique(d['rx'][m],return_counts=True)
    ok=[(n,x) for x,n in zip(r,c) if 12<=n<=30]; n,x=sorted(ok)[len(ok)//2]; q=np.flatnonzero(d['rx']==x);own=d['rp'][q]-d['rp'][q[0]];rel=d['rp_released'][q]-d['rp'][q[0]];mm=m[q]; src=sorted({b['rx'][pos[tuple(v)]] for v in d['rp_released'][q][mm]})
    ax[k].plot(*own.T,color='#1b4965',lw=1.4,label="Receiver's own track");
    for j,s in enumerate([z for z in src if z!=x]): t=b['rp'][b['rx']==s]-d['rp'][q[0]];ax[k].plot(*t.T,color='#9a9a9a',lw=.8,ls='--',label='Tracks of other receivers' if j==0 else None)
    ax[k].plot(*rel[mm].T,'x',color='#b23a48',ms=5,label='Position stored in malicious records'); ax[k].set_title('('+'ab'[k]+') '+('Random position offset' if k==0 else 'Sudden stop'),fontsize=9);ax[k].set_xlabel('Relative x (m)');ax[k].set_ylabel('Relative y (m)'); print(a,x,n,src)
h,l=ax[0].get_legend_handles_labels();fig.legend(h,l,loc='lower center',ncol=3,frameon=False,fontsize=8);fig.tight_layout(rect=(0,.08,1,1));fig.savefig(OUT/'Figure_1.png')
