"""Remaining tables and Figures 2-4 of the revised manuscript."""
from robustness import *
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Liberation Serif','DejaVu Serif'],'font.size':9,'axes.titlesize':9,'axes.labelsize':9,'xtick.labelsize':8.5,'ytick.labelsize':8.5,'axes.linewidth':.6,'lines.linewidth':1,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':600})
LAB={'Physical':'Physical residuals','IsolationForest':'Isolation Forest','SupervisedTrees':'Supervised trees'}
SW=(.30,.20,.10,.05,.02,.01,.005,.002)
def main():
    S=base();cal=D(HW,'','Validation');cs=S(cal['X']);b=D(HW,'');bs=S(b['X']);Q=thresholds(S,cal);rows=[]
    fam=['randomPositionOffset','reversedHeading','constantSpeedOffset','constantPositionOffset','positionMirroring','dataReplay'];col=['#1b4965','#2f7f5f','#e08e12','#b23a48','#6a4c93','#5c5c5c']
    for a in MO:
        d=D(HW,a);s=S(d['X'])
        for m in M:
            cm=bmax(cal['blk'],cs[m])
            for p,al,q in [('block',x,thr(cm,x)) for x in SW]+[('message',.01,Q[m]['message'])]: rows.append({'attack':a,'model':m,'policy':p,'alpha':al,'threshold':q,'benign_block_rate':float(np.mean(bmax(b['blk'],bs[m])>q)),'recall_2msg':float(np.mean(ep_table(d,s[m]>q)[1]<=CUT))})
    write('r13_sweep.csv',rows)
    f,ax=plt.subplots(1,3,figsize=(6.2,2.9),sharey=True)
    for k,m in enumerate(M):
        for a,c in zip(fam,col):
            r=[x for x in rows if x['attack']==a and x['model']==m];l=sorted((x for x in r if x['policy']=='block'),key=lambda x:x['benign_block_rate']);ax[k].plot([100*x['benign_block_rate'] for x in l],[100*x['recall_2msg'] for x in l],color=c,label=a if k==0 else None)
            for x in r:
                if x['alpha']==.01: ax[k].plot(100*x['benign_block_rate'],100*x['recall_2msg'],'o' if x['policy']=='block' else 's',ms=3.4,color=c,mfc=c if x['policy']=='block' else 'white')
        ax[k].set_xscale('log');ax[k].set_title(f"({'abc'[k]}) {LAB[m]}");ax[k].set_xlabel('Benign blocks flagged (%)');ax[k].grid(alpha=.15,lw=.4)
    ax[0].set_ylabel('Episodes flagged within\ntwo messages (%)');f.legend(loc='lower center',ncol=3,fontsize=8,frameon=False);f.tight_layout(rect=(0,.13,1,1));f.savefig(OUT/'Figure_2.png');plt.close(f)
    v,t=D(UR,'','Validation'),D(UR,'');vs,ts=S(v['X']),S(t['X']);c0=np.array([214805.9,448858.1]);far=np.hypot(*(v['sp']-c0).T)>50
    f,ax=plt.subplots(1,3,figsize=(6.2,2.6))
    for k,m in enumerate(M):
        for x,l,c,ls in((bmax(v['blk'],vs[m]),'Validation','#6c91ad','-'),(bmax(v['blk'],np.where(far,vs[m],-np.inf)),'Validation without the junction','#e08e12','-'),(bmax(t['blk'],ts[m]),'Test','#1b3f5f','-')): x=np.sort(x[np.isfinite(x)]);ax[k].plot(x,100*(1-np.arange(1,len(x)+1)/len(x)),color=c,ls=ls,label=l if k==0 else None)
        ax[k].axvline(Q[m]['block'],color='#b23a48',ls='--',lw=.8,label='Source threshold' if k==0 else None);ax[k].axvline(thr(bmax(v['blk'],vs[m]),A),color='#2f7f5f',ls=':',label='Target threshold' if k==0 else None);ax[k].set_yscale('log');ax[k].set_ylim(.01,100);ax[k].set_title(f"({'abc'[k]}) {LAB[m]}");ax[k].set_xlabel('Block maximum score');ax[k].grid(alpha=.15,lw=.4)
    ax[0].set_ylabel('Blocks above score (%)');f.legend(loc='lower center',ncol=5,fontsize=7.5,frameon=False,columnspacing=1);f.tight_layout(rect=(0,.09,1,1));f.savefig(OUT/'Figure_3.png');plt.close(f)
    R={(r['rule'],r['scenario']):r for r in csv.DictReader(open(OUT/'r10_map_robustness.csv',encoding='utf-8'))};o=sorted(MO,key=lambda a:float(R['trees',HW][a]));f,ax=plt.subplots(1,2,figsize=(6.2,3.3),width_ratios=(1.5,1))
    for i,a in enumerate(o): x,y=100*float(R['trees',HW][a]),100*float(R['joint model, map error 0 m',HW][a]);ax[0].plot([x,y],[i,i],color='#b5b5b5',lw=1.4,zorder=1);ax[0].plot(x,i,'o',ms=5,mfc='white',color='#1b4965',label='Trees' if i==0 else None);ax[0].plot(y,i,'o',ms=5,color='#b23a48',label='Trees with lane distance' if i==0 else None)
    ax[0].set_yticks(range(len(o)),o);ax[0].set_xlabel('Episodes flagged within two messages (%)');ax[0].set_title('(a) Highway test');ax[0].legend(frameon=False,fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.17),ncol=2)
    for a,c,mk in(('constantPositionOffset','#b23a48','o'),('positionMirroring','#6a4c93','s')):
        for sc,ls in((HW,'-'),(UR,'--')): ax[1].plot((0,1,2,3,5),[100*float(R[f'joint model, map error {m} m',sc][a]) for m in(0,1,2,3,5)],ls=ls,marker=mk,ms=4,color=c,label=('Constant offset' if a[0]=='c' else 'Mirroring')+(', highway' if sc==HW else ', urban'))
    ax[1].set_xlabel('Map displacement (m)');ax[1].set_title('(b) Map error');ax[1].set_ylim(0,100);ax[1].legend(frameon=False,fontsize=7,loc='center',bbox_to_anchor=(.68,.6),handlelength=1.6);f.tight_layout();f.savefig(OUT/'Figure_4.png');plt.close(f)
    rows=[]    # episode measures of the warning analysis, cut-off 1.1 s
    for sc in(HW,UR):
        T=thr(bmax(v['blk'],vs['SupervisedTrees']),A)
        for a in attacks(sc):
            if a=='trafficCongestionSybil': continue
            d=D(sc,a);bb=benign(sc,'Test')[0];k=np.flatnonzero((d['y']==1)&(d['j']>=0));j=d['j'][k];r=(d['rp'][k],d['rs'][k],d['rh'][k]);x=(cpa(d['sp'][k],d['ss'][k],d['sh'][k],*r)[0]<3)!=(cpa(bb['sp'][j],bb['ss'][j],bb['sh'][j],*r)[0]<3)
            if not x.any(): continue
            sx=S(d['X'])['SupervisedTrees']
            for pol,q in(('block',Q['SupervisedTrees']['block']),('target',T)):
                if pol=='target' and sc==HW: continue
                h=sx>q;on,dl,rx,_=ep_table(d,h);n=len(on);e=d['ep'][k];w=np.bincount(e,x,n)/np.maximum(np.bincount(e,minlength=n),1);fc=np.full(n,np.inf);np.minimum.at(fc,e[x],d['t'][k][x]);z=w>0;ind=cpa(d['sp'][k],d['ss'][k],d['sh'][k],*r)[0]<3
                rows.append({'scenario':sc,'attack':a,'policy':pol,'changed':int(x.sum()),'episodes':int(z.sum()),'flagged_at_reception':float(h[k][x].mean()),'episodes_flagged_two_messages':float(np.mean(dl[z]<=CUT)),'episodes_flagged_by_first_change':float(np.mean((on+dl)[z]<=fc[z])),'weighted_miss':float((w*(dl>CUT)).sum()/w.sum()),'induced_flagged':float(h[k][x&ind].mean()) if (x&ind).any() else None,'suppressed_flagged':float(h[k][x&~ind].mean()) if (x&~ind).any() else None})
    write('r13_warning_episodes.csv',rows)
if __name__=='__main__': main()
