import os,sys,json
from run_study import *
from sklearn.ensemble import IsolationForest,HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score,average_precision_score
d=json.loads((OUT/'results.json').read_text())
train=extract('InTAS_highway_2','','Train');scale=np.array(d['scale'])
def physical(X):return np.sort((X/scale)[:,[0,1,2,3,4,5,6,7]],axis=1)[:,-2:].mean(axis=1)
model=IsolationForest(n_estimators=200,max_samples=256,random_state=20261110,n_jobs=1).fit(np.log1p(train['X']/scale))
trained=[extract('InTAS_highway_2',a,'Train') for a in KNOWN]
X=np.concatenate([train['X']]+[a['X'] for a in trained]);y=np.concatenate([train['y']]+[a['y'] for a in trained])
clf=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,l2_regularization=1,random_state=20261110).fit(np.log1p(X/scale),y)
scorers={'Physical':physical,'IsolationForest':lambda X:-model.score_samples(np.log1p(X/scale)),'SupervisedTrees':lambda X:clf.predict_proba(np.log1p(X/scale))[:,1]}
cal=extract('InTAS_urban_2','','Validation');test=extract('InTAS_urban_2','','Test')
d['audit']['urban_calibration']={'messages':len(cal['y']),'receivers':len(np.unique(cal['rx']))}
d['audit']['urban_test']={'messages':len(test['y']),'receivers':len(np.unique(test['rx']))}
for name,scorer in scorers.items():
 _,_,cm=blocks(cal,scorer(cal['X']))
 for alpha in [.01,.05]:
  q=threshold(cm,alpha);s=scorer(test['X']);rate,n,events=fpr(test,s,q)
  d['calibration'].append({'model':name,'policy':'target_block','alpha':alpha,'n':len(cm),'threshold':q})
  d['benign'].append({'model':name,'scenario':'InTAS_urban_2','policy':'target_block','alpha':alpha,'block_fpr':rate,'blocks':n,'alarmed_blocks':events,'message_fpr':float(np.mean(s>q))})
  for attack in ['constantPositionOffset','randomSpeedOffset']:
   a=extract('InTAS_urban_2',attack,'Test');s=scorer(a['X'])
   row={'model':name,'scenario':'InTAS_urban_2','attack':attack,'policy':'target_block','alpha':alpha,'roc_auc':float(roc_auc_score(a['y'],s)),'pr_auc':float(average_precision_score(a['y'],s)),'message_recall':float(np.mean(s[a['y']==1]>q)),'benign_message_fpr':float(np.mean(s[a['y']==0]>q))};row.update(episode_metrics(a,s,q));d['attacks'].append(row)
(OUT/'results.json').write_text(json.dumps(d,indent=2,allow_nan=False))
print('TARGET RECALIBRATION COMPLETE',flush=True)
