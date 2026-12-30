"""Re-run of the CaTch checks of the dataset authors (Generator/MBD_systems, unmodified check functions) on released and corrected receiver positions.
The driver repeats the decision logic of data_processing.perform_catch_checks and also stores a continuous score, 1 - min(check factor)."""
import os,sys,bisect
sys.path.insert(0,os.environ.get('CATCH_DIR','work/catch_code'))
from lib import *
from data_structures import Coord,Parameters
from catch_checks import CatchChecks
P={HW:dict(MAX_PLAUSIBLE_RANGE=309.270,MAX_PLAUSIBLE_DIST_NEGATIVE=-2.742,MAX_PLAUSIBLE_SPEED=56.064,MAX_PLAUSIBLE_ACCEL=3.138,MAX_PLAUSIBLE_DECEL=6.131,MAX_HEADING_CHANGE=115.995,MAX_DELTA_INTERSECTION=3.757,MAX_TIME_DELTA=1.538,POS_HEADING_TIME=1.837,MAX_MGT_RNG_UP=1.168,MAX_MGT_RNG_DOWN=2.902,MAX_NON_ROUTE_SPEED=0.490),
   UR:dict(MAX_PLAUSIBLE_RANGE=336.568,MAX_PLAUSIBLE_DIST_NEGATIVE=-1.793,MAX_PLAUSIBLE_SPEED=57.338,MAX_PLAUSIBLE_ACCEL=3.121,MAX_PLAUSIBLE_DECEL=4.569,MAX_HEADING_CHANGE=71.385,MAX_DELTA_INTERSECTION=4.697,MAX_TIME_DELTA=3.666,POS_HEADING_TIME=1.415,MAX_MGT_RNG_UP=1.118,MAX_MGT_RNG_DOWN=2.584,MAX_NON_ROUTE_SPEED=0.051)}
OUT=RAWC=Path(os.environ.get('V2X_CATCH','work/cache/catch')); OUT.mkdir(parents=True,exist_ok=True)
NAMES=['range','position_plausibility','speed_plausibility','position_consistency','speed_consistency','position_speed','position_heading','intersection']
def factors(sc,d,rp,skip=()):
    c=CatchChecks(Parameters(**P[sc])); n=len(d['y']); F=np.ones((n,9)); SZ=Coord(5,1.8,1.5)
    co=lambda a:Coord(a[0],a[1],0.); mdi=P[sc]['MAX_DELTA_INTERSECTION']*1e9
    for r in np.unique(d['rx']):
        ix=np.flatnonzero(d['rx']==r); hist={}
        for i in ix: hist.setdefault(d['sid'][i],[]).append(i)
        for k in hist: hist[k].sort(key=lambda i:d['snd'][i])
        st={k:[d['snd'][i] for i in v] for k,v in hist.items()}; last={}
        for i in ix:
            s=d['sid'][i]; p=co(d['sp'][i]);pn=co(d['spn'][i]); v=d['ss'][i];vn=d['ssn'][i]; f=F[i]
            f[0]=c.range_plausibility_check(co(rp[i]),co(d['rpn'][i]),p,pn)
            f[1]=c.position_plausibility_check(pn,v,vn,d['edge'][i]); f[2]=c.speed_plausibility_check(v,vn)
            q=bisect.bisect_left(st[s],d['snd'][i])-1
            if q>=0:
                o=hist[s][q]; dt=(d['snd'][i]-d['snd'][o])/1e9; op=co(d['sp'][o]);opn=co(d['spn'][o])
                f[3]=c.position_consistency_check(p,pn,op,opn,dt); f[4]=c.speed_consistency_check(v,vn,d['ss'][o],d['ssn'][o],dt)
                f[5]=c.position_speed_consistency_check(p,pn,op,opn,v,vn,d['ss'][o],d['ssn'][o],dt); f[6]=c.position_heading_consistency_check(d['sh'][i],d['shn'][i],op,opn,p,pn,dt,v,vn)
            lo=1.
            for k,o in last.items():
                if k!=s and d['rcv'][i]-d['rcv'][o]<=mdi and abs(d['sp'][i][0]-d['sp'][o][0])<40 and abs(d['sp'][i][1]-d['sp'][o][1])<40:
                    x=c.intersection_check(p,pn,co(d['sp'][o]),co(d['spn'][o]),d['sh'][i],d['sh'][o],SZ,(d['snd'][i]-d['snd'][o])/1e9); lo=min(lo,x)
                    if x<.5: break
            f[7]=lo; last[s]=i
    return F[:,:8]
def fill_edge(sc,split):
    """Road-edge distance of the unmodified messages, taken from the benign records of the attack archives."""
    b=benign(sc,split)[0]; e=np.full(len(b['y']),np.nan)
    for a in attacks(sc):
        d=load(sc,a,split); j=lookup(sc,split,d['rx'],d['mid']); m=(j>=0)&(d['y']==0); e[j[m]]=np.where(np.isnan(e[j[m]]),d['edge'][m],e[j[m]])
        if not np.isnan(e).any(): break
    print('edge missing',sc,split,int(np.isnan(e).sum()),flush=True); return np.where(np.isnan(e),5.,e)
def run(sc,a,split,mode):
    f=OUT/f"{sc}_{a or 'benign'}_{split}_{mode}.npz"
    if f.exists(): return np.load(f)['F']
    d=prepare(sc,a,split,'restored')
    if not a: d['edge']=fill_edge(sc,split)
    F=factors(sc,d,d['rp_released'] if mode=='released' else d['rp']); np.savez_compressed(f,F=F); y=d['y']==1; h=(F<.5).any(1)
    print('CATCH',sc,a or 'benign',split,mode,'tp',int((h&y).sum()),'tn',int((~h&~y).sum()),'fp',int((h&~y).sum()),'fn',int((~h&y).sum()),flush=True); return F
if __name__=='__main__':
    from multiprocessing import Pool
    J=[(sc,'',sp,'released') for sc in(HW,UR) for sp in('Test','Validation')]+[(HW,a,'Test',m) for a in attacks(HW) for m in('released','corrected')]+[(UR,a,'Test','corrected') for a in attacks(UR)]
    with Pool(2) as p: p.starmap(run,J,chunksize=1)
