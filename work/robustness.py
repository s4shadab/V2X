"""Further checks: joint road-map model, budget split chosen on validation attacks, map error, offset size, time-delay construction, seeds."""
from revision_experiments import *
from sklearn.ensemble import HistGradientBoostingClassifier
def shift(sp,m,seed=11):
    """Map error: every 500 m tile is displaced by m metres in its own fixed random direction."""
    if m==0: return sp
    k=np.floor(sp/500).astype(np.int64);a=np.random.default_rng(seed).uniform(0,2*np.pi,(1024,1024))[k[:,0]%1024,k[:,1]%1024];return sp+m*np.stack([np.cos(a),np.sin(a)],1)
_e={}
def road(sc,a,sp,m):
    if (sc,a,sp,m) not in _e: d=D(sc,a,sp);_e[sc,a,sp,m]=offroad(shift(d['sp'],m),d['sh'])
    return _e[sc,a,sp,m]
def joint(S,m,seed=SEED):
    fx=lambda X,e:np.concatenate([S.f(X),np.log1p(e)[:,None]],1);T=[('',)]+[(a,) for a in KNOWN]
    c=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,l2_regularization=1,random_state=seed).fit(np.concatenate([fx(D(HW,a,'Train')['X'],road(HW,a,'Train',m)) for a, in T]),S.ytr)
    return lambda sc,a,sp:c.predict_proba(fx(D(sc,a,sp)['X'],road(sc,a,sp,m)))[:,1]
MO=[a for a in attacks(HW) if a not in RATE]
def line(name,sc,flag):
    d=D(sc,'');b=bmax(d['blk'],flag('').astype(float));r={'rule':name,'scenario':sc};ci(r,'block_rate',b,np.ones(len(b)),blk_rx(d));v=[]
    for a in MO: on,dl,rx,_=ep_table(D(sc,a),flag(a));ci(r,a,dl<=CUT,np.ones(len(dl)),rx);v.append(r[a])
    r['mean_13']=float(np.mean(v));print(name,sc,round(100*r['block_rate'],2),round(100*r['mean_13'],1),{a[:9]:round(100*r[a],1) for a in MO},flush=True);return r
def main():
    S=base();cal=D(HW,'','Validation');tr=lambda sc,a,sp='Test':S(D(sc,a,sp)['X'])['SupervisedTrees'];bt=bmax(cal['blk'],tr(HW,'','Validation'));rows=[]
    q=thr(bt,A)
    for sc in(HW,UR): rows.append(line('trees',sc,lambda a:tr(sc,a)>q))
    be=bmax(cal['blk'],road(HW,'','Validation',0));best=None    # split chosen on validation partitions of the four training attacks
    for w in(.12,.2,.3,.4,.5,.6,.7,.8,.88):
        qt,qe=thr(bt,A*(1-w)),thr(be,A*w);v=np.mean([np.mean(ep_table(D(HW,a,'Validation'),(tr(HW,a,'Validation')>qt)|(road(HW,a,'Validation',0)>qe))[1]<=CUT) for a in KNOWN]);print('split',w,round(v,4))
        if best is None or v>best[0]: best=(v,w,qt,qe)
    for sc in(HW,UR): rows.append(line(f'trees or map, map share {best[1]} (chosen on validation)',sc,lambda a:(tr(sc,a)>best[2])|(road(sc,a,'Test',0)>best[3])))
    for m in(0,1,2,3,5):
        J=joint(S,m);qj=thr(bmax(cal['blk'],J(HW,'','Validation')),A)
        for sc in(HW,UR): r=line(f'joint model, map error {m} m',sc,lambda a:J(sc,a,'Test')>qj);r['map_error_m']=m;rows.append(r)
        qe=thr(bmax(cal['blk'],road(HW,'','Validation',m)),A/2);qt=thr(bt,A/2)
        for sc in(HW,UR): r=line(f'trees or map (equal split), map error {m} m',sc,lambda a:(tr(sc,a)>qt)|(road(sc,a,'Test',m)>qe));r['map_error_m']=m;rows.append(r)
    write('r10_map_robustness.csv',rows);rows=[]
    J=joint(S,0);qj=thr(bmax(cal['blk'],J(HW,'','Validation')),A);w=[]
    for sc in(HW,UR):
        for a in MO:
            d=D(sc,a);k=np.flatnonzero((d['y']==1)&(d['j']>=0));b=benign(sc,'Test')[0];j=d['j'][k];x=(ttc(d['sp'][k],d['ss'][k],d['sh'][k],d['rp'][k],d['rs'][k],d['rh'][k])<=5)!=(ttc(b['sp'][j],b['ss'][j],b['sh'][j],d['rp'][k],d['rs'][k],d['rh'][k])<=5);z=(cpa(d['sp'][k],d['ss'][k],d['sh'][k],d['rp'][k],d['rs'][k],d['rh'][k])[0]<3)!=(cpa(b['sp'][j],b['ss'][j],b['sh'][j],d['rp'][k],d['rs'][k],d['rh'][k])[0]<3);h=J(sc,a,'Test')[k]>qj
            if z.any(): r=ci({'scenario':sc,'attack':a},'joint_flagged_cpa',h[z],np.ones(z.sum()),d['rx'][k][z]);w.append(ci(r,'joint_flagged_outline',h[x],np.ones(x.sum()),d['rx'][k][x]))
    write('r10_joint_warning.csv',w)
    for s in range(NSEED):    # seeds of the joint model
        S2=Scorers(seed=SEED+s) if s else S;J2=joint(S2,0,SEED+s);q2=thr(bmax(cal['blk'],J2(HW,'','Validation')),A)
        for sc in(HW,UR): rows.append({'seed':SEED+s,'scenario':sc,'block_rate':float(np.mean(bmax(D(sc,'')['blk'],J2(sc,'','Test'))>q2)),**{a:float(np.mean(ep_table(D(sc,a),J2(sc,a,'Test')>q2)[1]<=CUT)) for a in('constantPositionOffset','positionMirroring','constantSpeedOffset','randomSpeedOffset','dataReplay','suddenStop','accelerationMultiplication','feignedBraking')}})
    write('r10_joint_seeds.csv',rows);rows=[]
    for sc in(HW,UR):         # offset size
        d=D(sc,'constantPositionOffset');b=benign(sc,'Test')[0];i=np.flatnonzero(d['y']==1);o=np.hypot(*(d['sp'][i]-b['sp'][d['j'][i]]).T);e=d['ep'][i];sz=np.zeros(e.max()+1);sz[e]=o;_,dl,rx,_=ep_table(d,J(sc,'constantPositionOffset','Test')>qj)
        for lo,hi in((28,45),(45,60),(60,75),(75,100)): k=(sz>=lo)&(sz<hi);r={'scenario':sc,'offset_m':f'{lo}-{hi}','episodes':int(k.sum())};rows.append(ci(r,'recall',dl[k]<=CUT,np.ones(k.sum()),rx[k]))
        d=D(sc,'timeDelayAttack');b=D(sc,'');i=np.flatnonzero((d['y']==1)&~d['cold']);i=i[d['prev'][i]>=0];i=i[d['y'][d['prev'][i]]==1];j=d['j'][i];ok=~b['cold'][j];eq=np.abs(d['X'][i][ok]-b['X'][j][ok])<1e-3;rows.append({'scenario':sc,'offset_m':'time delay: share of messages with all 11 features equal to the unmodified message','episodes':int(ok.sum()),'recall':float(eq.all(1).mean())})
    write('r10_offset_and_delay.csv',rows);print('COMPLETE')
if __name__=='__main__': main()
