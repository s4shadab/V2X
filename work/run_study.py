"""Feature extraction, scorer fitting, message and receiver-block calibration, and source-only evaluation on VeReMi NextGen."""
import sys,os
import collections,hashlib,io,json,math,time,zipfile,platform
from pathlib import Path,PureWindowsPath
import numpy as np

# Receiver position source. In four released attack variants (dataReplay, randomPositionOffset,
# randomSpeedOffset, suddenStop) the receiver position stored in malicious records differs from the
# receiver's own track in the unmodified log of the same receiver. A receiver knows its own position,
# so by default the receiver position of every matched message is taken from the unmodified log.
# Set V2X_RELEASED_RECEIVER=1 to use the released field unchanged (comparison of Section 4.3).
RELEASED=os.environ.get('V2X_RELEASED_RECEIVER')=='1'
ROOT=Path('work/data'); MODE='released_receiver' if RELEASED else 'unmodified_receiver'
CACHE=Path('work/cache')/MODE/'study'; CACHE.mkdir(parents=True,exist_ok=True)
OUT=Path('work/results_released' if RELEASED else 'work/results');OUT.mkdir(parents=True,exist_ok=True)
def stem(name):return PureWindowsPath(name).stem  # archive members use either path separator
FEATURES=['position_residual','speed_acceleration_residual','heading_displacement_residual','heading_change_rate','abs_acceleration','negative_speed','message_age','future_timestamp','receiver_range','history_missing','interarrival_gap']
KNOWN=['constantPositionOffset','randomPositionOffset','constantSpeedOffset','randomSpeedOffset']

def vec(p):return np.array([float(s) for s in str(p).split(',')[:2]])
def velocity(s,h):a=math.radians(h);return np.array([s*math.sin(a),s*math.cos(a)])
def proxy(sp,ss,sh,rp,rs,rh,H=5,d0=3):
 r=sp-rp;u=velocity(ss,sh)-velocity(rs,rh);a=float(u@u);tau=max(0,min(H,-float(r@u)/a)) if a>1e-10 else 0
 return float(np.linalg.norm(r+u*tau))<d0

def inner(archive,split):
 z=zipfile.ZipFile(ROOT/archive)
 name=next(n for n in z.namelist() if '/'+split+'/' in n and n.endswith('.zip'))
 return zipfile.ZipFile(io.BytesIO(z.read(name)))

def extract(scenario,attack,split):
 tag=scenario+('_'+attack if attack else '')
 file=CACHE/f'{tag}_{split}.npz'
 if file.exists():return dict(np.load(file,allow_pickle=False))
 q=inner(tag+'.zip',split)
 nominal=None
 if attack:nominal=inner(scenario+'.zip',split)
 nominal_names={stem(n):n for n in nominal.namelist() if n.endswith('.json')} if nominal else {}
 rows=[];ys=[];rxs=[];ts=[];eps=[];distort=[];match=[];cold=[];lengths=[];fixed=[]
 for fn in sorted(n for n in q.namelist() if n.endswith('.json')):
  rx=stem(fn);messages=json.loads(q.read(fn));messages.sort(key=lambda m:float(m['rcvTime']))
  if not messages:continue
  baseline={}
  if nominal:
   basefn=nominal_names.get(rx)
   if basefn:
    for a in json.loads(nominal.read(basefn)):baseline[(str(a['messageID']),str(a['sender_id']))]=a
  prev={}; epstate={};epcount=collections.Counter()
  for m in messages:
   t=float(m['rcvTime'])*1e-9;st=float(m['sendTime'])*1e-9;s=m['sender'];r=m['receiver']
   alias=str(m['sender_alias']);sid=str(m['sender_id']);y=int(m.get('attacker',0));p=vec(s['pos']);v=float(s['spd']);a=float(s['acl']);h=float(s['hed']);rp=vec(r['pos'])
   nm=baseline.get((str(m['messageID']),sid));matched=nm is not None;corrected=False
   if matched and not RELEASED:
    true_rp=vec(nm['receiver']['pos']);corrected=bool(np.linalg.norm(true_rp-rp)>1e-6);rp=true_rp
   old=prev.get(alias);dt=t-old[0] if old else 0;valid=old is not None and 1e-6<dt<=2
   if valid:
    _,op,ov,oa,oh=old;delta=p-op;norm=np.linalg.norm(delta)
    ep=float(np.linalg.norm(delta-velocity(ov,oh)*dt));ev=abs(v-ov-oa*dt)
    eh=math.acos(float(np.clip(delta@velocity(1,h)/norm,-1,1))) if norm>0.5 and v>1 else 0
    hr=abs((h-oh+180)%360-180)/dt
   else:ep=ev=eh=hr=0
   row=[ep,ev,eh,hr,abs(a),max(0,-v),max(0,t-st),max(0,st-t),float(np.linalg.norm(p-rp)),int(not valid),dt if valid else 0]
   if not np.isfinite(row).all():raise ValueError('Nonfinite features')
   prev[alias]=(t,p,v,a,h)
   # Evaluation-only identities group encounters; they are never model inputs.
   last=epstate.get(sid)
   if y and (last is None or not last[1] or t-last[0]>2):epcount[sid]+=1
   eid=rx+'|'+sid+'|'+str(epcount[sid]) if y else ''
   epstate[sid]=(t,y)
   changed=False
   if matched:
    ns=nm['sender'];changed=proxy(p,v,h,rp,float(r['spd']),float(r['hed']))!=proxy(vec(ns['pos']),float(ns['spd']),float(ns['hed']),rp,float(r['spd']),float(r['hed']))
   rows.append(row);ys.append(y);rxs.append(rx);ts.append(t);eps.append(eid);match.append(matched);distort.append(changed);cold.append(not valid);fixed.append(corrected)
  lengths.append(len(messages))
 d={'X':np.asarray(rows),'y':np.asarray(ys,dtype=np.uint8),'rx':np.asarray(rxs),'t':np.asarray(ts),'episode':np.asarray(eps),'matched':np.asarray(match),'distorted':np.asarray(distort),'cold':np.asarray(cold),'rx_corrected':np.asarray(fixed,dtype=bool)}
 np.savez_compressed(file,**d)
 print('EXTRACTED',tag,split,len(rows),int(sum(ys)),len(lengths),flush=True)
 return d

def blocks(d,s,B=10):
 keys=np.char.add(np.char.add(d['rx'],'|'),np.floor(d['t']/B).astype('int64').astype(str))
 ids,idx=np.unique(keys,return_inverse=True); maxima=np.full(len(ids),-np.inf);np.maximum.at(maxima,idx,s)
 return ids,idx,maxima
def threshold(x,alpha):
 k=math.ceil((len(x)+1)*(1-alpha));return float(np.partition(x,k-1)[k-1]) if k<=len(x) else math.inf
def fpr(d,s,q,B=10):
 ids,idx,m=blocks(d,s,B);return float(np.mean(m>q)),int(len(ids)),int(sum(m>q))
def episode_metrics(d,s,q):
 hit=s>q;ix=np.flatnonzero(d['y']);groups=collections.defaultdict(list)
 for i in ix:groups[d['episode'][i]].append(i)
 delays=[];changed_delays=[];weights=[];miss=[]
 for indices in groups.values():
  z=np.array(indices);onset=d['t'][z[0]];hits=z[hit[z]];delay=float(d['t'][hits[0]]-onset) if len(hits) else math.inf
  delays.append(delay);n=int(d['matched'][z].sum());w=float(d['distorted'][z].sum()/n) if n else 0
  if w>0:changed_delays.append(delay)
  weights.append(w);miss.append(delay>1)
 a=np.array(delays);c=np.array(changed_delays)
 return {'episodes':len(a),'recall_1s':float(np.mean(a<=1)) if len(a) else None,'recall_any':float(np.mean(np.isfinite(a))) if len(a) else None,'median_delay_detected_s':float(np.median(a[np.isfinite(a)])) if np.isfinite(a).any() else None,'proxy_episodes':len(c),'proxy_recall_1s':float(np.mean(c<=1)) if len(c) else None,'proxy_weighted_miss_1s':float(np.dot(weights,miss)/sum(weights)) if sum(weights)>0 else None,'malicious_messages':len(ix),'matching_fraction':float(d['matched'][ix].mean()) if len(ix) else None,'changed_messages':int(d['distorted'][ix].sum())}

def main():
 from sklearn.ensemble import IsolationForest,HistGradientBoostingClassifier
 from sklearn.metrics import roc_auc_score,average_precision_score
 train=extract('InTAS_highway_2','','Train');cal=extract('InTAS_highway_2','','Validation');test=extract('InTAS_highway_2','','Test')
 # Hyperparameters fixed before locked-test scoring. Scaling uses benign training only.
 scale=np.maximum(np.quantile(train['X'],.95,axis=0),[.1,.1,.05,1,.1,.1,.001,.001,10,1,.1])
 def physical(X):
  Z=X/scale;return np.sort(Z[:,[0,1,2,3,4,5,6,7]],axis=1)[:,-2:].mean(axis=1)
 model=IsolationForest(n_estimators=200,max_samples=256,random_state=20261110,n_jobs=1).fit(np.log1p(train['X']/scale))
 trained=[extract('InTAS_highway_2',a,'Train') for a in KNOWN]
 X=np.concatenate([train['X']]+[d['X'] for d in trained]);y=np.concatenate([train['y']]+[d['y'] for d in trained])
 clf=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,l2_regularization=1,random_state=20261110).fit(np.log1p(X/scale),y)
 scorers={'Physical':physical,'IsolationForest':lambda X:-model.score_samples(np.log1p(X/scale)),'SupervisedTrees':lambda X:clf.predict_proba(np.log1p(X/scale))[:,1]}
 result={'receiver_position_source':'released field' if RELEASED else 'unmodified log of the same receiver','features':FEATURES,'scale':scale.tolist(),'known_attacks':KNOWN,'audit':{},'calibration':[],'benign':[],'attacks':[],'runtime':[],'sensitivity':[]}
 # Audit source identities and exact payload signatures without modifying any test decisions.
 for name,d in [('fit',train),('calibration',cal),('test',test)]:
  result['audit'][name]={'messages':len(d['y']),'receivers':len(np.unique(d['rx'])),'cold_fraction':float(d['cold'].mean()),'time_min':float(d['t'].min()),'time_max':float(d['t'].max())}
 result['audit']['receiver_overlap']={'fit_cal':len(set(train['rx'])&set(cal['rx'])),'fit_test':len(set(train['rx'])&set(test['rx'])),'cal_test':len(set(cal['rx'])&set(test['rx']))}
 thresholds={}
 for name,scorer in scorers.items():
  cs=scorer(cal['X']);_,_,cm=blocks(cal,cs);thresholds[name]={}
  for alpha in [.01,.05]:
   for policy,values in [('message',cs),('block',cm)]:
    q=threshold(values,alpha);thresholds[name][(policy,alpha)]=q
    result['calibration'].append({'model':name,'policy':policy,'alpha':alpha,'n':len(values),'threshold':q})
  for scenario in ['InTAS_highway_2','InTAS_urban_2']:
   bd=test if scenario=='InTAS_highway_2' else extract(scenario,'','Test');s=scorer(bd['X'])
   for (policy,alpha),q in thresholds[name].items():
    rate,n,events=fpr(bd,s,q)
    result['benign'].append({'model':name,'scenario':scenario,'policy':policy,'alpha':alpha,'block_fpr':rate,'blocks':n,'alarmed_blocks':events,'message_fpr':float(np.mean(s>q))})
  start=time.perf_counter();scorer(test['X']);elapsed=time.perf_counter()-start
  result['runtime'].append({'model':name,'messages':len(test['y']),'batch_scoring_seconds':elapsed,'microseconds_per_message':elapsed/len(test['y'])*1e6})
  for B in [1,5,10,30]:
   _,_,cmax=blocks(cal,cs,B);q=threshold(cmax,.01);rate,n,e=fpr(test,scorer(test['X']),q,B)
   result['sensitivity'].append({'model':name,'block_seconds':B,'calibration_blocks':len(cmax),'test_blocks':n,'block_fpr':rate,'threshold':q})
 files=sorted(ROOT.glob('InTAS_highway_2_*.zip'))+sorted(ROOT.glob('InTAS_urban_2_*.zip'))
 for p in files:
  scenario='InTAS_highway_2' if 'highway' in p.name else 'InTAS_urban_2';attack=p.stem[len(scenario)+1:]
  d=extract(scenario,attack,'Test')
  result['audit'][p.stem]={'messages':len(d['y']),'malicious':int(d['y'].sum()),'receivers':len(np.unique(d['rx'])),'cold_fraction':float(d['cold'].mean()),'receiver_position_corrected':int(d['rx_corrected'].sum()),'receiver_position_corrected_malicious':int(d['rx_corrected'][d['y']==1].sum())}
  for name,scorer in scorers.items():
   s=scorer(d['X']);auc=float(roc_auc_score(d['y'],s));ap=float(average_precision_score(d['y'],s))
   for (policy,alpha),q in thresholds[name].items():
    row={'model':name,'scenario':scenario,'attack':attack,'policy':policy,'alpha':alpha,'roc_auc':auc,'pr_auc':ap,'message_recall':float(np.mean(s[d['y']==1]>q)),'benign_message_fpr':float(np.mean(s[d['y']==0]>q))}
    row.update(episode_metrics(d,s,q));result['attacks'].append(row)
  print('EVALUATED',p.stem,flush=True)
  (OUT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False))
 result['environment']={'python':sys.version,'numpy':np.__version__,'platform':platform.platform(),'cpu':platform.processor(),'random_seed':20261110}
 (OUT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False))
 print('STUDY COMPLETE',len(result['attacks']),flush=True)

if __name__=='__main__':main()
