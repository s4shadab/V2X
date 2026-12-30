"""Shared functions of the revised analysis: features, receiver-position handling, road-map evidence, scorers, calibration, episode metrics and warning rules."""
import os,math,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from load_raw import load,DATA
HW,UR='InTAS_highway_2','InTAS_urban_2'
KNOWN=['constantPositionOffset','randomPositionOffset','constantSpeedOffset','randomSpeedOffset']
FLOOR=np.array([.1,.1,.05,1,.1,.1,.001,.001,10,1,.1]); SEED=20261110
def attacks(sc): return sorted(p.stem[len(sc)+1:] for p in DATA.glob(sc+'_*.zip'))
def vel(s,h): a=np.radians(h); return np.stack([s*np.sin(a),s*np.cos(a)],-1)
_b={}
def benign(sc,split):
    if (sc,split) not in _b:
        b=load(sc,'',split); k=np.char.add(np.char.add(b['rx'],'|'),b['mid'].astype(str)); o=np.argsort(k); _b[sc,split]=(b,k[o],o)
    return _b[sc,split]
def lookup(sc,split,rx,mid):
    b,ks,o=benign(sc,split); k=np.char.add(np.char.add(rx,'|'),mid.astype(str)); i=np.minimum(np.searchsorted(ks,k),len(ks)-1); ok=ks[i]==k
    return np.where(ok,o[i],-1)
def previous(d):
    """Index of the previous message with the same receiver and alias (reception order), -1 if none."""
    n=len(d['y']); k=np.unique(np.char.add(np.char.add(d['rx'],'|'),d['alias']),return_inverse=True)[1]; o=np.lexsort((np.arange(n),k)); p=np.full(n,-1); same=k[o][1:]==k[o][:-1]; p[o[1:][same]]=o[:-1][same]; return p
def prepare(sc,attack,split,rxmode='restored'):
    """rxmode: released | matched (submitted version) | restored (record of the original broadcast) | interpolated (own track at reception time)."""
    d=dict(load(sc,attack,split)); n=len(d['y']); d['t']=d['rcv']*1e-9; d['st']=d['snd']*1e-9; d['j']=np.arange(n); rp=d['rp'].copy(); d['rp_released']=d['rp']; d['orig']=d['j']
    if attack:
        b=benign(sc,split)[0]; j=lookup(sc,split,d['rx'],d['mid']); d['j']=j; orig=j.copy()
        un=np.flatnonzero(j<0)
        if len(un) and rxmode in('restored','interpolated'):
            best=np.full(len(un),np.inf); pick=np.full(len(un),-1)
            for q in range(0,6):          # inserted messages: messageID = original + 2,000,000 + q
                c=lookup(sc,split,d['rx'][un],d['mid'][un]-2000000-q); ok=c>=0; dt=d['snd'][un]-b['snd'][c]
                dist=np.hypot(*(b['sp'][c]-d['sp'][un]).T)
                if attack=='dosAttack': valid=ok&(b['sid'][c]==d['sid'][un])&(dt>0)&(dt<5e8)
                else: valid=ok&(dt>0)&(dt%(2000000+q)==0)   # inserted time shift is an integer multiple of (2,000,000+q) ns
                up=valid&(dist<best); best[up]=dist[up]; pick[up]=c[up]
            orig[un]=pick
        d['orig']=orig
        if rxmode!='released':
            m=j>=0; rp[m]=b['rp'][j[m]]
            if rxmode=='restored': m=(j<0)&(orig>=0); rp[m]=b['rp'][orig[m]]
            if rxmode=='interpolated' and len(un):
                tb=b['rcv']*1e-9
                for r in np.unique(d['rx'][un]):
                    u=un[d['rx'][un]==r]; w=np.flatnonzero(b['rx']==r)
                    if len(w): rp[u]=np.stack([np.interp(d['t'][u],tb[w],b['rp'][w,c]) for c in(0,1)],1)
    d['rp']=rp; d['matched']=d['j']>=0
    p=previous(d); d['prev']=p; dt=d['t']-d['t'][p]; ok=(p>=0)&(dt>1e-6)&(dt<=2); dt=np.where(ok,dt,1.); de=d['sp']-d['sp'][p]; nm=np.hypot(*de.T)
    ep=np.hypot(*(de-vel(d['ss'][p],d['sh'][p])*dt[:,None]).T); ev=np.abs(d['ss']-d['ss'][p]-d['sa'][p]*dt)
    u=vel(np.ones(n),d['sh']); eh=np.where((nm>.5)&(d['ss']>1),np.arccos(np.clip((de*u).sum(1)/np.maximum(nm,1e-12),-1,1)),0)
    hr=np.abs((d['sh']-d['sh'][p]+180)%360-180)/dt; z=lambda a:np.where(ok,a,0)
    d['X']=np.stack([z(ep),z(ev),z(eh),z(hr),np.abs(d['sa']),np.maximum(0,-d['ss']),np.maximum(0,d['t']-d['st']),np.maximum(0,d['st']-d['t']),np.hypot(*(d['sp']-rp).T),(~ok).astype(float),z(dt)],1); d['cold']=~ok
    d['blk']=blockid(d); d['ep']=episodes(d); return d
def blockid(d,B=10,origin=0):
    return np.unique(np.stack([np.unique(d['rx'],return_inverse=True)[1],np.floor((d['t']-origin)/B).astype(int)],1),axis=0,return_inverse=True)[1].ravel()
def bmax(blk,s): m=np.full(blk.max()+1,-np.inf); np.maximum.at(m,blk,s); return m
def episodes(d):
    n=len(d['y']); k=np.unique(np.char.add(np.char.add(d['rx'],'|'),d['sid']),return_inverse=True)[1]; o=np.lexsort((np.arange(n),k)); y=d['y'][o]==1; ko=k[o]; t=d['t'][o]
    new=np.ones(n,bool); new[1:]=(ko[1:]!=ko[:-1])|(~y[:-1])|(t[1:]-t[:-1]>2); e=np.full(n,-1); c=np.cumsum(new&y)-1; e[o[y]]=c[y]; return e
def thr(x,a):
    k=math.ceil((len(x)+1)*(1-a)); return float(np.partition(x,k-1)[k-1]) if k<=len(x) else math.inf
def ep_table(d,hit):
    """Per-episode onset, first-flag delay and receiver."""
    i=np.flatnonzero(d['ep']>=0); e=d['ep'][i]; n=e.max()+1; on=np.full(n,np.inf); np.minimum.at(on,e,d['t'][i]); f=np.full(n,np.inf); h=hit[i]; np.minimum.at(f,e[h],d['t'][i][h]); rx=np.empty(n,dtype=d['rx'].dtype); rx[e]=d['rx'][i]; sid=np.empty(n,dtype=d['sid'].dtype); sid[e]=d['sid'][i]
    return on,f-on,rx,sid
# ---------- scorers
class Scorers:
    def __init__(s,seed=SEED,rxmode='restored',drop=()):
        from sklearn.ensemble import IsolationForest,HistGradientBoostingClassifier
        tr=prepare(HW,'','Train'); s.scale=np.maximum(np.quantile(tr['X'],.95,axis=0),FLOOR); s.keep=[i for i in range(11) if i not in drop]
        D=[prepare(HW,a,'Train',rxmode) for a in KNOWN]; X=np.concatenate([tr['X']]+[d['X'] for d in D]); y=np.concatenate([tr['y']]+[d['y'] for d in D])
        s.iforest=IsolationForest(n_estimators=200,max_samples=256,random_state=seed,n_jobs=1).fit(s.f(tr['X'])); s.trees=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,l2_regularization=1,random_state=seed).fit(s.f(X),y); s.Xtr=X;s.ytr=y
    def f(s,X): return np.log1p(X/s.scale)[:,s.keep]
    def __call__(s,X): return {'Physical':np.sort((X/s.scale)[:,:8],axis=1)[:,-2:].mean(1),'IsolationForest':-s.iforest.score_samples(s.f(X)),'SupervisedTrees':s.trees.predict_proba(s.f(X))[:,1]}
