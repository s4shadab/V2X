"""All analyses of the revised manuscript. Writes CSV tables to results/. Usage: python work/revision_experiments.py [part ...]"""
import csv,json,warnings
from evidence import *
from sklearn.metrics import roc_auc_score,f1_score
OUT=Path(os.environ.get('V2X_OUT','results')); OUT.mkdir(exist_ok=True); BOOT=2000; NSEED=10; A=.01
CUT=1.1  # one beacon interval plus reception jitter: beacons arrive every 1.000 s +/- 1 ms, so a strict 1 s limit would drop half of the second messages
M=['Physical','IsolationForest','SupervisedTrees']
COHERENT=['constantPositionOffset','positionMirroring','dataReplay','timeDelayAttack','suddenStop']; INCONS=['randomPositionOffset','constantSpeedOffset','randomSpeedOffset','zeroSpeedReport','reversedHeading','suddenConstantSpeed']; ACCEL=['accelerationMultiplication','feignedBraking']; RATE=['dosAttack','trafficCongestionSybil']
GROUP={**{a:'coherent' for a in COHERENT},**{a:'inconsistent' for a in INCONS},**{a:'acceleration only' for a in ACCEL},**{a:'rate or identity' for a in RATE}}
def write(n,rows):
    k=[]; [k.append(x) for r in rows for x in r if x not in k]
    with open(OUT/n,'w',newline='',encoding='utf-8') as f: w=csv.DictWriter(f,k); w.writeheader(); w.writerows(rows)
    print('WROTE',n,len(rows),flush=True)
def boot(num,den,cl,cl2=None,B=BOOT,seed=1):
    """Percentile 95% interval of sum(num)/sum(den), resampling clusters (receiver logs); with cl2, receivers and senders jointly."""
    num=np.asarray(num,float);den=np.asarray(den,float); g=np.random.default_rng(seed); c=np.unique(cl,return_inverse=True)[1]; n=c.max()+1; W=g.multinomial(n,np.full(n,1/n),B).astype(float)
    if cl2 is None: a=np.bincount(c,num,n);b=np.bincount(c,den,n); a,b=W@a,W@b
    else:
        c2=np.unique(cl2,return_inverse=True)[1];m=c2.max()+1;V=g.multinomial(m,np.full(m,1/m),B).astype(float); a=np.empty(B);b=np.empty(B)
        for i in range(B): w=W[i][c]*V[i][c2]; a[i]=w@num;b[i]=w@den
    r=a[b>0]/b[b>0]; return tuple(float(x) for x in np.quantile(r,[.025,.975]))
def ci(d,k,num,den,cl,cl2=None): num=np.asarray(num,float);den=np.asarray(den,float); s=den.sum(); d[k]=float(num.sum()/s) if s else None; d[k+'_lo'],d[k+'_hi']=boot(num,den,cl,cl2) if s else (None,None); return d
def blk_rx(d): r=np.empty(d['blk'].max()+1,dtype=d['rx'].dtype); r[d['blk']]=d['rx']; return r
_c={}
def D(sc,a,sp='Test',mode='restored'):
    k=(sc,a,sp,mode)
    if k not in _c:
        if len(_c)>40: _c.clear()
        _c[k]=prepare(sc,a,sp,mode)
    return _c[k]
_S=None
def base():
    global _S
    if _S is None: _S=Scorers()
    return _S
def thresholds(S,cal,alpha=A): s=S(cal['X']); return {m:{'message':thr(s[m],alpha),'block':thr(bmax(cal['blk'],s[m]),alpha)} for m in s}
def scen(): return [(sc,a) for sc in(HW,UR) for a in attacks(sc)]

# ---------------------------------------------------------------- 1 main results with intervals
def part_main():
    S=base();Q=thresholds(S,D(HW,'','Validation')); u=S(D(UR,'','Validation')['X']); 
    for m in M: Q[m]['target']=thr(bmax(D(UR,'','Validation')['blk'],u[m]),A)
    json.dump(Q,open(OUT/'thresholds.json','w'),indent=1); rows=[]; g=np.random.default_rng(2)
    for sc in(HW,UR):
        d=D(sc,'');s=S(d['X']);rb=blk_rx(d);one=np.ones(len(rb)); ab=np.unique(np.char.add(np.char.add(d['blk'].astype(str),'|'),d['alias']),return_inverse=True)[1]; abr=np.empty(ab.max()+1,dtype=d['rx'].dtype);abr[ab]=d['rx']
        cal=D(HW,'','Validation');cs=S(cal['X']);crx=blk_rx(cal);cr,ci_=np.unique(crx,return_inverse=True)
        for m in M:
            for p in Q[m]:
                if p=='target' and sc==HW: continue
                h=s[m]>Q[m][p];b=bmax(d['blk'],h.astype(float)); r={'scenario':sc,'model':m,'policy':p,'threshold':Q[m][p],'blocks':len(b),'flagged_blocks':int(b.sum()),'logs_with_flag':len(set(rb[b>0]))}
                ci(r,'message_fpr',h,np.ones(len(h)),d['rx']); ci(r,'block_rate',b,one,rb); rep=np.zeros(ab.max()+1);np.maximum.at(rep,ab,h.astype(float))
                x=np.concatenate([rep,np.zeros(len(b))]);y=np.concatenate([np.zeros(len(rep)),one/360]); ci(r,'reports_per_hour',x,y,np.concatenate([abr,rb]))
                if p=='block':   # calibration logs and test logs both resampled
                    cm=bmax(cal['blk'],cs[m]);tm=bmax(d['blk'],s[m]);groups=[np.flatnonzero(ci_==i) for i in range(len(cr))]; ts=np.unique(rb,return_inverse=True)[1]; v=[]
                    for _ in range(BOOT):
                        q=thr(np.concatenate([cm[groups[i]] for i in g.integers(0,len(cr),len(cr))]),A); w=np.bincount(g.integers(0,ts.max()+1,ts.max()+1),minlength=ts.max()+1)[ts]; v.append((w*(tm>q)).sum()/w.sum())
                    r['block_rate_cal_lo'],r['block_rate_cal_hi']=map(float,np.quantile(v,[.025,.975]))
                rows.append(r)
    # paired differences between scorers at the block threshold
    d=D(HW,'');s=S(d['X']);rb=blk_rx(d);B={m:bmax(d['blk'],(s[m]>Q[m]['block']).astype(float)) for m in M}; diff=[]
    for a,b in(('SupervisedTrees','Physical'),('SupervisedTrees','IsolationForest'),('Physical','IsolationForest')): diff.append(ci({'pair':a+' - '+b},'block_rate_difference',B[a]-B[b],np.ones(len(rb)),rb))
    write('r1_benign.csv',rows);write('r1_paired_differences.csv',diff); rows=[]
    for sc,a in scen():
        d=D(sc,a);s=S(d['X']);y=d['y']
        for m in M:
            auc=roc_auc_score(y,s[m])
            for p in Q[m]:
                if p=='target' and sc==HW: continue
                h=s[m]>Q[m][p];on,dl,rx,sd=ep_table(d,h); r={'scenario':sc,'attack':a,'group':GROUP[a],'model':m,'policy':p,'auc':auc,'episodes':len(dl)}
                ci(r,'recall_2msg',dl<=CUT,np.ones(len(dl)),rx); r['recall_strict_1s']=float(np.mean(dl<=1)); ci(r,'recall_any',np.isfinite(dl),np.ones(len(dl)),rx); ci(r,'message_recall',h[y==1],np.ones(int(y.sum())),d['rx'][y==1])
                if p!='message' and m=='SupervisedTrees' and sc==HW: r['recall_2msg_2way_lo'],r['recall_2msg_2way_hi']=boot(dl<=CUT,np.ones(len(dl)),rx,sd,B=1000)
                rows.append(r)
        print(sc,a,flush=True)
    write('r1_attacks.csv',rows)
# ---------------------------------------------------------------- 2 seeds
def part_seeds():
    rows=[]
    for k in range(NSEED):
        S=Scorers(seed=SEED+k);Q=thresholds(S,D(HW,'','Validation')); u=S(D(UR,'','Validation')['X'])
        for m in M[1:]: Q[m]['target']=thr(bmax(D(UR,'','Validation')['blk'],u[m]),A)
        for sc in(HW,UR):
            d=D(sc,'');s=S(d['X'])
            for m in M[1:]:
                for p in Q[m]:
                    if p=='target' and sc==HW: continue
                    rows.append({'seed':SEED+k,'scenario':sc,'attack':'benign','model':m,'policy':p,'threshold':Q[m][p],'block_rate':float(np.mean(bmax(d['blk'],s[m])>Q[m][p])),'message_fpr':float(np.mean(s[m]>Q[m][p]))})
            for a in attacks(sc):
                if sc==UR and a not in('constantPositionOffset','randomSpeedOffset','dataReplay','positionMirroring'): continue
                d=D(sc,a);s=S(d['X'])
                for m in M[1:]:
                    auc=roc_auc_score(d['y'],s[m])
                    for p in Q[m]:
                        if p=='target' and sc==HW: continue
                        dl=ep_table(d,s[m]>Q[m][p])[1]; rows.append({'seed':SEED+k,'scenario':sc,'attack':a,'model':m,'policy':p,'recall_2msg':float(np.mean(dl<=CUT)),'recall_any':float(np.mean(np.isfinite(dl))),'auc':auc})
        print('seed',k,flush=True)
    write('r2_seeds.csv',rows)
# ---------------------------------------------------------------- 3 what block calibration adds: equivalents and alternatives
def kth(d,s,k,win=10.):
    """k-th largest score of the same alias in the trailing 10 s (including the current message)."""
    if k==1: return s
    n=len(s);key=np.unique(np.char.add(np.char.add(d['rx'],'|'),d['alias']),return_inverse=True)[1];o=np.lexsort((np.arange(n),key));out=np.full(n,-np.inf);ko=key[o];to=d['t'][o];so=s[o];L=[]
    st=0;res=np.full(n,-np.inf)
    for i in range(n):
        if i and ko[i]!=ko[i-1]: st=i
        while to[i]-to[st]>win: st+=1
        if i-st+1>=k: res[i]=np.partition(so[st:i+1],i-st+1-k)[i-st+1-k]
    out[o]=res; return out
def part_alternatives():
    S=base();cal=D(HW,'','Validation');cs=S(cal['X']);t=D(HW,'');ts=S(t['X']);mb=len(cal['y'])/(cal['blk'].max()+1);rows=[]
    sb=lambda d:np.unique(np.char.add(np.char.add(d['blk'].astype(str),'|'),d['alias']),return_inverse=True)[1]
    csb=sb(cal);import scipy.stats as st
    for m in M:
        c=cs[m];F={'message 1%':(1,thr(c,A)),'receiver block 1%':(1,thr(bmax(cal['blk'],c),A)),'sender block 1%':(1,thr(bmax(csb,c),A)),'message, Bonferroni over mean block size':(1,thr(c,A/mb))}
        for k in(2,3): F[f'{k} of trailing 10 s, message 1%']=(k,thr(c,A)); F[f'{k} of trailing 10 s, receiver block 1%']=(k,thr(bmax(cal['blk'],kth(cal,c,k)),A))
        for n,(k,q) in F.items():
            h=kth(t,ts[m],k)>q; r={'model':m,'rule':n,'threshold':q,'calibration_message_exceedance':float(np.mean(c>q)),'test_message_exceedance':float(np.mean(ts[m]>q))}; b=bmax(t['blk'],h.astype(float)); ci(r,'block_rate',b,np.ones(len(b)),blk_rx(t))
            R=[];Ra=[]
            for a in attacks(HW):
                if a in RATE: continue
                d=D(HW,a);dl=ep_table(d,kth(d,S(d['X'])[m],k)>q)[1];r['r2_'+a]=float(np.mean(dl<=CUT));r['any_'+a]=float(np.mean(np.isfinite(dl)));R.append(r['r2_'+a]);Ra.append(r['any_'+a])
            r['mean_recall_2msg_13']=float(np.mean(R));r['mean_recall_any_13']=float(np.mean(Ra));rows.append(r);print(m,n,r['block_rate'],r['mean_recall_2msg_13'],r['mean_recall_any_13'],flush=True)
    write('r3_alternatives.csv',rows)
    rows=[]   # block origin and duration
    for m in M:
        for B in(1,5,10,30):
            q=thr(bmax(blockid(cal,B),cs[m]),A);n=blockid(cal,B).max()+1; v=[float(np.mean(bmax(blockid(t,B,o),ts[m])>q)) for o in np.linspace(0,B,10,endpoint=False)]
            b=blockid(t,B);bm=(bmax(b,ts[m])>q).astype(float);rb=np.empty(b.max()+1,dtype=t['rx'].dtype);rb[b]=t['rx']; r={'model':m,'block_s':B,'calibration_blocks':n,'values_above_threshold':int((bmax(blockid(cal,B),cs[m])>q).sum()),'threshold':q,'origin_min':min(v),'origin_max':max(v)}; rows.append(ci(r,'block_rate',bm,np.ones(len(bm)),rb))
    write('r3_block_duration.csv',rows)
# ---------------------------------------------------------------- 4 CaTch re-run
def f1(y,h): tp=(h&(y==1)).sum();return float(2*tp/(h.sum()+(y==1).sum())) if tp else 0.
def part_catch():
    S=base();Q=thresholds(S,D(HW,'','Validation'));sX=S(S.Xtr); C=Path(os.environ.get('V2X_CATCH','work/cache/catch')); L=lambda sc,a,sp,mo:np.load(C/f"{sc}_{a or 'benign'}_{sp}_{mo}.npz")['F']
    tq={}
    for m in M:
        nb=len(D(HW,'','Train')['y']);s=sX[m][nb:];y=S.ytr[nb:];o=np.argsort(-s,kind='stable');ss=s[o];tp=np.cumsum(y[o]);f=2*tp/(np.arange(1,len(y)+1)+y.sum());last=np.r_[ss[1:]!=ss[:-1],True];k=np.flatnonzero(last)[np.argmax(f[last])];tq[m]=(ss[k]+ss[k+1])/2
    sc_=lambda F:1-F.min(1); rows=[];ben=[]
    for sc in(HW,UR):
        cal=D(sc,'','Validation');fc=sc_(L(sc,'','Validation','released'));qb=thr(bmax(cal['blk'],fc),A);d=D(sc,'');fb=sc_(L(sc,'','Test','released'));h=(L(sc,'','Test','released')<.5).any(1)
        for nm,hh in(('CaTch published operating point',h),('CaTch block-calibrated',fb>qb)):
            b=bmax(d['blk'],hh.astype(float));r={'scenario':sc,'detector':nm,'threshold':.5 if 'pub' in nm else qb};ci(r,'message_fpr',hh,np.ones(len(hh)),d['rx']);ci(r,'block_rate',b,np.ones(len(b)),blk_rx(d));ben.append(r)
        F0=L(sc,'','Test','released')
        for j,n in enumerate(['range','position_plausibility','speed_plausibility','position_consistency','speed_consistency','position_speed','position_heading','intersection']): ben.append({'scenario':sc,'detector':'CaTch check: '+n,'message_fpr':float(np.mean(F0[:,j]<.5))})
        for m in M:
            hh=S(d['X'])[m]>tq[m];b=bmax(d['blk'],hh.astype(float));r={'scenario':sc,'detector':m+' F1-tuned','threshold':tq[m]};ci(r,'message_fpr',hh,np.ones(len(hh)),d['rx']);ci(r,'block_rate',b,np.ones(len(b)),blk_rx(d));ben.append(r)
        for a in attacks(sc):
            d=D(sc,a);y=d['y'];s=S(d['X']);Fc=L(sc,a,'Test','corrected');r={'scenario':sc,'attack':a,'trained_on':a in KNOWN,'flag_all_f1':f1(y,np.ones(len(y),bool))}
            if sc==HW: r['catch_released_f1']=f1(y,(L(sc,a,'Test','released')<.5).any(1))
            h=(Fc<.5).any(1);r['catch_corrected_f1']=f1(y,h);dl=ep_table(d,h)[1];r['catch_recall_2msg']=float(np.mean(dl<=CUT));hb=sc_(Fc)>qb;r['catch_block_f1']=f1(y,hb);r['catch_block_recall_2msg']=float(np.mean(ep_table(d,hb)[1]<=CUT))
            rel=S(D(sc,a,mode='released')['X'])
            for m in M: r[m+'_tuned_f1']=f1(y,s[m]>tq[m]);r[m+'_tuned_f1_released']=f1(y,rel[m]>tq[m]);r[m+'_block_f1']=f1(y,s[m]>Q[m]['block']);r[m+'_block_recall_2msg']=float(np.mean(ep_table(d,s[m]>Q[m]['block'])[1]<=CUT))
            # paired interval of F1(trees tuned) - F1(CaTch corrected)
            c=np.unique(d['rx'],return_inverse=True)[1];n=c.max()+1;g=np.random.default_rng(1);W=g.multinomial(n,np.full(n,1/n),BOOT).astype(float);bc=lambda v:W@np.bincount(c,v.astype(float),n);P=bc(y==1)
            fx=lambda hh:2*bc(hh&(y==1))/(bc(hh)+P); df=fx(s['SupervisedTrees']>tq['SupervisedTrees'])-fx(h); r['trees_minus_catch']=r['SupervisedTrees_tuned_f1']-r['catch_corrected_f1'];r['trees_minus_catch_lo'],r['trees_minus_catch_hi']=map(float,np.quantile(df,[.025,.975])); rows.append(r)
        print('catch',sc,flush=True)
    write('r4_catch.csv',rows);write('r4_benign.csv',ben)
# ---------------------------------------------------------------- 5 receiver position handling
def part_receiver():
    rows=[]
    for name,mode,drop in(('released','released',()),('matched only (submitted)','matched',()),('restored (all records)','restored',()),('interpolated own track','interpolated',()),('no range feature','restored',(8,))):
        S=Scorers(rxmode=mode if mode=='released' else 'restored',drop=drop);Q=thresholds(S,D(HW,'','Validation'));s0=S(D(HW,'')['X'])
        for m in M:
            for a in('dataReplay','suddenStop','randomPositionOffset','randomSpeedOffset','dosAttack','trafficCongestionSybil'):
                d=D(HW,a,mode=mode);s=S(d['X'])[m]; rows.append({'receiver_position':name,'model':m,'attack':a,'auc':roc_auc_score(d['y'],s),'recall_2msg_block':float(np.mean(ep_table(d,s>Q[m]['block'])[1]<=CUT)),'recall_2msg_message':float(np.mean(ep_table(d,s>Q[m]['message'])[1]<=CUT)),'message_recall_block':float(np.mean(s[d['y']==1]>Q[m]['block'])),'benign_block_rate':float(np.mean(bmax(D(HW,'')['blk'],s0[m])>Q[m]['block']))})
        print(name,flush=True)
    write('r5_receiver_position.csv',rows); rows=[]
    for sc,sp in((HW,'Train'),(HW,'Test'),(UR,'Test')):
        b=benign(sc,sp)[0];allp=set(map(tuple,b['rp']))
        for a in attacks(sc):
            d=D(sc,a,sp);y=d['y']==1;k=y&(d['orig']>=0);e=np.hypot(*(d['rp_released']-d['rp']).T);sh=k&(e>1e-6);o=d['orig'][sh]; rows.append({'scenario':sc,'split':sp,'attack':a,'malicious':int(y.sum()),'traced_to_original':int(k.sum()),'displaced':int(sh.sum()),'median_displacement_m':float(np.median(e[sh])) if sh.any() else 0,'equal_to_other_receiver_record':float(np.mean([tuple(x) in allp for x in d['rp_released'][sh]])) if sh.any() else None,'receiver_speed_equal':float(np.mean(np.abs(d['rs'][sh]-b['rs'][o])<1e-9)) if sh.any() else None,'reception_time_equal':float(np.mean(d['rcv'][sh]==b['rcv'][o])) if sh.any() else None,'max_abs_reception_difference_ms':float(np.max(np.abs(d['rcv'][sh]-b['rcv'][o]))/1e6) if sh.any() else None})
    write('r5_displacement_audit.csv',rows)
# ---------------------------------------------------------------- 6 urban recalibration
def part_urban():
    S=base();Q=thresholds(S,D(HW,'','Validation'));V={sp:D(UR,'',sp) for sp in('Train','Validation','Test')};s={sp:S(V[sp]['X']) for sp in V};B={sp:{m:bmax(V[sp]['blk'],s[sp][m]) for m in M} for sp in V};R={sp:blk_rx(V[sp]) for sp in V};rows=[]
    att={a:D(UR,a) for a in('constantPositionOffset','randomSpeedOffset')};sa={a:S(att[a]['X']) for a in att}; g=np.random.default_rng(3)
    def ev(m,q,keep=None):
        k=np.ones(len(R['Test']),bool) if keep is None else np.isin(R['Test'],keep);o={'block_rate':float(np.mean(B['Test'][m][k]>q))}
        for a in att: on,dl,rx,_=ep_table(att[a],sa[a][m]>q);kk=np.ones(len(rx),bool) if keep is None else np.isin(rx,keep);o['recall_2msg_'+a]=float(np.mean(dl[kk]<=CUT))
        return o
    for m in M:
        for n,v in(('source (highway validation)',None),('urban validation',B['Validation'][m]),('urban training',B['Train'][m]),('urban training + validation',np.r_[B['Train'][m],B['Validation'][m]])):
            q=Q[m]['block'] if v is None else thr(v,A);rows.append({'model':m,'reference':n,'reference_blocks':873 if v is None else len(v),'threshold':q,'share_above_source':None if v is None else float(np.mean(v>Q[m]['block'])),**ev(m,q)})
        logs=np.unique(R['Test']);Z=[]
        for _ in range(100):
            p=g.permutation(logs);c=p[:len(p)//2];q=thr(B['Test'][m][np.isin(R['Test'],c)],A);Z.append({'threshold':q,**ev(m,q,p[len(p)//2:])})
        r={'model':m,'reference':'half of urban test logs, evaluated on the other half (100 splits)','reference_blocks':len(R['Test'])//2}
        for k in Z[0]: x=[z[k] for z in Z];r[k]=float(np.median(x));r[k+'_p2.5'],r[k+'_p97.5']=map(float,np.quantile(x,[.025,.975]))
        rows.append(r);print(m,flush=True)
    write('r6_urban_recalibration.csv',rows);rows=[];q=Q['SupervisedTrees']['block']; f=['position_residual','speed_acceleration_residual','heading_displacement_residual','heading_change_rate','abs_acceleration','negative_speed','message_age','future_timestamp','receiver_range','history_missing','interarrival_gap']
    for sp in V:
        d=V[sp];h=s[sp]['SupervisedTrees']>q;fb=bmax(d['blk'],h.astype(float))>0; k,c=np.unique(d['sid'][h],return_counts=True);o=np.argsort(-c);sb=[len(np.unique(d['blk'][h&(d['sid']==x)])) for x in k[o[:10]]]
        r={'partition':sp,'messages':len(h),'senders':len(np.unique(d['sid'])),'receivers':len(np.unique(d['rx'])),'blocks':len(fb),'flagged_blocks':int(fb.sum()),'flagged_block_rate':float(fb.mean()),'senders_with_flag':len(k),'share_of_flags_top1':float(c[o[0]]/c.sum()),'share_of_flags_top5':float(c[o[:5]].sum()/c.sum()),'flagged_blocks_touched_by_top5':int(len(np.unique(d['blk'][h&np.isin(d['sid'],k[o[:5]])]))),'top_senders':';'.join(f'{x}({y})' for x,y in zip(k[o[:5]],c[o[:5]]))}
        keep=~np.isin(d['sid'],k[o[:5]]);r['block_rate_without_top5']=float(np.mean(bmax(d['blk'],np.where(keep,h,0).astype(float))>0))
        for i,n in enumerate(f): r['flagged_median_'+n]=float(np.median(d['X'][h,i]));r['unflagged_p95_'+n]=float(np.quantile(d['X'][~h,i],.95))
        e=evidence(UR,'',sp);r['mean_speed_flagged']=float(d['ss'][h].mean());r['mean_speed_all']=float(d['ss'].mean());r['x_flagged_iqr']=str(np.round(np.quantile(d['sp'][h],[.25,.75],axis=0)).tolist()); r['time_range_s']=f"{d['t'].min():.0f}-{d['t'].max():.0f}"; r['noise_speed_flagged']=float(np.abs(d['ssn'][h]).mean());r['noise_heading_flagged']=float(np.abs(d['shn'][h]).mean());r['noise_heading_all']=float(np.abs(d['shn']).mean());rows.append(r)
    write('r6_urban_diagnosis.csv',rows)
def part_hotspot():
    """Location of the high benign scores in the urban reference partitions, and recalibration without that location."""
    S=base();q0=thresholds(S,D(HW,'','Validation'))['SupervisedTrees']['block'];rows=[];V={sp:D(UR,'',sp) for sp in('Train','Validation','Test')};s={k:S(V[k]['X'])['SupervisedTrees'] for k in V}
    d=V['Validation'];h=s['Validation']>q0;c=np.round(np.median(d['sp'][h],0),1);t=V['Test'];at={a:D(UR,a) for a in('constantPositionOffset','randomSpeedOffset')};sa={a:S(at[a]['X'])['SupervisedTrees'] for a in at}
    def ev(q): return {'threshold':q,'test_block_rate':float(np.mean(bmax(t['blk'],s['Test'])>q)),**{'recall_2msg_'+a:float(np.mean(ep_table(at[a],sa[a]>q)[1]<=CUT)) for a in at}}
    for sp in V:
        d=V[sp];h=s[sp]>q0;r=np.hypot(*(d['sp']-c).T)<=50;b=bmax(d['blk'],h.astype(float))>0;b2=bmax(d['blk'],(h&~r).astype(float))>0
        o={'partition':sp,'centre_x':c[0],'centre_y':c[1],'messages_within_50m':int(r.sum()),'share_of_messages':float(r.mean()),'flagged_messages':int(h.sum()),'share_of_flags_within_50m':float((h&r).sum()/h.sum()),'flag_rate_within_50m':float(h[r].mean()) if r.any() else None,'flag_rate_elsewhere':float(h[~r].mean()),'block_rate':float(b.mean()),'block_rate_without_location':float(b2.mean())}
        if r.any(): o.update({'median_position_residual_flagged_inside':float(np.median(d['X'][h&r,0])) if (h&r).any() else None,'median_speed_flagged_inside':float(np.median(d['ss'][h&r])) if (h&r).any() else None})
        if sp!='Test': o.update({'all_'+k:v for k,v in ev(thr(bmax(d['blk'],s[sp]),A)).items()}); o.update({'without_location_'+k:v for k,v in ev(thr(bmax(d['blk'],np.where(r,-np.inf,s[sp])),A)).items()})
        rows.append(o)
    write('r6_urban_hotspot.csv',rows)
# ---------------------------------------------------------------- 7 warnings
def warn_inputs(d): return d['ss'],d['sh'],d['rp'],d['rs'],d['rh']
def part_warning():
    S=base();Q=thresholds(S,D(HW,'','Validation'));base_rows=[];rows=[];grid=[];g=np.random.default_rng(4)
    RULE={'closest approach 3 m, 5 s':lambda p,v,h,rp,rs,rh:cpa(p,v,h,rp,rs,rh,5.)[0]<3,'vehicle outline, 5 s':lambda p,v,h,rp,rs,rh:ttc(p,v,h,rp,rs,rh)<=5,'vehicle outline, 3 s':lambda p,v,h,rp,rs,rh:ttc(p,v,h,rp,rs,rh)<=3}
    noise={}
    for sc in(HW,UR):
        b=benign(sc,'Test')[0];a5=(b['ss'],b['sh'],b['rp'],b['rs'],b['rh']);N=len(b['y'])
        for n,f in RULE.items():
            w=f(b['sp'],*a5);tr=f(b['sp']-b['spn'],b['ss']-b['ssn'],b['sh']-b['shn'],b['rp']-b['rpn'],b['rs'],b['rh']);r={'scenario':sc,'rule':n,'messages':N,'warnings':int(w.sum())};ci(r,'warning_rate',w,np.ones(N),b['rx']); fl=np.zeros((20,N),bool)
            for k in range(20):   # sender noise redrawn from the empirical noise of the release
                i=g.integers(0,N,N);fl[k]=f(b['sp']-b['spn']+b['spn'][i],b['ss']-b['ssn']+b['ssn'][i],b['sh']-b['shn']+b['shn'][i],b['rp'],b['rs'],b['rh'])!=w
            noise[sc,n]=fl; pf=fl.mean(0);ci(r,'noise_change_rate',pf,np.ones(N),b['rx']);r['noise_changes_per_draw']=float(pf.sum());r['precision_vs_noise_free']=float(tr[w].mean()) if w.any() else None;r['recall_vs_noise_free']=float(w[tr].mean()) if tr.any() else None;r['noise_free_warnings']=int(tr.sum()); blk=blockid({'rx':b['rx'],'t':b['rcv']*1e-9});r['blocks_with_warning']=float(np.mean(bmax(blk,w.astype(float))>0));base_rows.append(r)
    write('r7_warning_baseline.csv',base_rows)
    for sc,a in scen():
        d=D(sc,a);k=np.flatnonzero((d['y']==1)&(d['j']>=0));
        if a=='trafficCongestionSybil': continue
        b=benign(sc,'Test')[0];j=d['j'][k];ra,rn=(d['ss'][k],d['sh'][k],d['rp'][k],d['rs'][k],d['rh'][k]),(b['ss'][j],b['sh'][j],d['rp'][k],d['rs'][k],d['rh'][k]);s=S(d['X']);c1,t1=cpa(d['sp'][k],*ra);c0,t0=cpa(b['sp'][j],*rn)
        for n,f in RULE.items():
            wa,wn=f(d['sp'][k],*ra),f(b['sp'][j],*rn);x=wa!=wn;r={'scenario':sc,'attack':a,'group':GROUP[a],'rule':n,'matched_malicious':len(k),'changed':int(x.sum()),'induced':int((x&wa).sum()),'suppressed':int((x&wn).sum()),'nominal_warnings':int(wn.sum())};ci(r,'change_rate',x,np.ones(len(k)),d['rx'][k]);nf=noise[sc,n][:,j].mean(0);r['noise_change_rate_same_messages']=float(nf.mean());ci(r,'excess_over_noise',x-nf,np.ones(len(k)),d['rx'][k])
            r['suppressed_share_of_nominal']=float((x&wn).sum()/wn.sum()) if wn.any() else None
            if x.any():
                dc=np.abs(c1-c0)[x];r['median_shift_closest_distance_m']=float(np.median(dc));r['p25_shift_m'],r['p75_shift_m']=map(float,np.quantile(dc,[.25,.75]));r['median_shift_closest_time_s']=float(np.median(np.abs(t1-t0)[x]));r['share_shift_above_5m']=float(np.mean(dc>5))
                for m in M: ci(r,'flagged_'+m,(s[m][k]>Q[m]['block'])[x],np.ones(int(x.sum())),d['rx'][k][x])
                r['flagged_2way_lo'],r['flagged_2way_hi']=boot((s['SupervisedTrees'][k]>Q['SupervisedTrees']['block'])[x],np.ones(int(x.sum())),d['rx'][k][x],d['sid'][k][x],B=1000); r['change_episodes']=int(len(np.unique(d['ep'][k][x])))
            r['median_shift_all_m']=float(np.median(np.abs(c1-c0)));rows.append(r)
        for H in(3.,5.,7.):
            ca,cn=cpa(d['sp'][k],*ra,H)[0],cpa(b['sp'][j],*rn,H)[0]
            for q in(2.,3.,5.): x=(ca<q)!=(cn<q);grid.append({'scenario':sc,'attack':a,'horizon_s':H,'distance_m':q,'changed':int(x.sum()),'flagged_trees':float(np.mean((s['SupervisedTrees'][k]>Q['SupervisedTrees']['block'])[x])) if x.any() else None})
        print('warn',sc,a,flush=True)
    write('r7_warning_changes.csv',rows);write('r7_warning_grid.csv',grid)
# ---------------------------------------------------------------- 8 independent evidence
def part_evidence():
    S=base();cal=D(HW,'','Validation');cs=S(cal['X']);rows=[];ben=[]
    def sc3(E): return {'road':E[:,0],'road + direction':E[:,1],'duplicate position':-np.log(E[:,2]+1e-6)}
    ce=sc3(evidence(HW,'','Validation')); ue=sc3(evidence(UR,'','Validation')); RUL={}
    for n in ce: RUL[n]=[(n,thr(bmax(cal['blk'],ce[n]),A))]
    t='SupervisedTrees'; RUL['trees']=[(t,thr(bmax(cal['blk'],cs[t]),A))]
    RUL['trees or road + direction']=[(n,thr(bmax(cal['blk'],v),A/2)) for n,v in((t,cs[t]),('road + direction',ce['road + direction']))]
    RUL['trees or road + direction or duplicate']=[(n,thr(bmax(cal['blk'],v),A/3)) for n,v in((t,cs[t]),('road + direction',ce['road + direction']),('duplicate position',ce['duplicate position']))]
    from sklearn.ensemble import HistGradientBoostingClassifier   # trees refitted with the map distance as twelfth input, same four attacks
    fx=lambda X,E:np.concatenate([S.f(X),np.log1p(E[:,1:2])],1); X=np.concatenate([fx(D(HW,'','Train')['X'],evidence(HW,'','Train'))]+[fx(D(HW,a,'Train')['X'],evidence(HW,a,'Train')) for a in KNOWN]); clf=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,l2_regularization=1,random_state=SEED).fit(X,S.ytr); tm=lambda d,E:clf.predict_proba(fx(d['X'],E))[:,1]
    RUL['trees with map feature']=[('tm',thr(bmax(cal['blk'],tm(cal,evidence(HW,'','Validation'))),A))]; json.dump(RUL,open(OUT/'evidence_thresholds.json','w'),indent=1)
    def allscores(sc,a): d=D(sc,a);E=evidence(sc,a,'Test');return d,{**sc3(E),t:S(d['X'])[t],'tm':tm(d,E)}
    for sc in(HW,UR):
        d,v=allscores(sc,'')
        for n,rl in RUL.items(): h=np.any([v[k]>q for k,q in rl],0);b=bmax(d['blk'],h.astype(float));r={'scenario':sc,'rule':n,'flagged_blocks':int(b.sum())};ci(r,'block_rate',b,np.ones(len(b)),blk_rx(d));ben.append(r)
    for sc,a in scen():
        d,v=allscores(sc,a);y=d['y'];k=np.flatnonzero((y==1)&(d['j']>=0));b=benign(sc,'Test')[0];j=d['j'][k]; w={}
        if a!='trafficCongestionSybil' and len(k):
            ra,rn=(d['ss'][k],d['sh'][k],d['rp'][k],d['rs'][k],d['rh'][k]),(b['ss'][j],b['sh'][j],d['rp'][k],d['rs'][k],d['rh'][k]);w={'cpa':(cpa(d['sp'][k],*ra)[0]<3)!=(cpa(b['sp'][j],*rn)[0]<3),'outline':(ttc(d['sp'][k],*ra)<=5)!=(ttc(b['sp'][j],*rn)<=5)}
        for n,rl in RUL.items():
            h=np.any([v[q0]>q for q0,q in rl],0);on,dl,rx,_=ep_table(d,h);r={'scenario':sc,'attack':a,'group':GROUP[a],'rule':n,'f1':f1(y,h)}
            if len(rl)==1: r['auc']=roc_auc_score(y,v[rl[0][0]])
            ci(r,'recall_2msg',dl<=CUT,np.ones(len(dl)),rx);r['recall_any']=float(np.mean(np.isfinite(dl)));r['message_recall']=float(h[y==1].mean())
            for z in w:
                if w[z].any(): ci(r,'warning_changes_flagged_'+z,h[k][w[z]],np.ones(int(w[z].sum())),d['rx'][k][w[z]])
            rows.append(r)
        print('ev',sc,a,flush=True)
    write('r8_evidence.csv',rows);write('r8_benign.csv',ben)
# ---------------------------------------------------------------- 9 sudden stop, groups
def part_stop():
    S=base();Q=thresholds(S,D(HW,'','Validation'));rows=[]
    for sc in(HW,UR):
        for a in('suddenStop','dataReplay','constantPositionOffset','randomPositionOffset'):
            d=D(sc,a);s=S(d['X'])['SupervisedTrees'];i=np.flatnonzero(d['ep']>=0);on=ep_table(d,s>9)[0];o=np.round(d['t'][i]-on[d['ep'][i]]).astype(int);bm=np.median(s[d['y']==0])
            for k in(0,1,2,3,4,5,10): x=i[o==k]; rows.append({'scenario':sc,'attack':a,'seconds_after_onset':k,'messages':len(x),'median_score':float(np.median(s[x])) if len(x) else None,'flagged_block':float(np.mean(s[x]>Q['SupervisedTrees']['block'])) if len(x) else None,'median_benign_score':float(bm),'cold':float(d['cold'][x].mean()) if len(x) else None})
    write('r9_within_episode.csv',rows)
if __name__=='__main__':
    P=[k[5:] for k in list(globals()) if k.startswith('part_')]
    for p in(sys.argv[1:] or P): print('==',p,flush=True);globals()['part_'+p]()
    print('COMPLETE',flush=True)
