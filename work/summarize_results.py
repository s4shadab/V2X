"""Writes the CSV tables of the main evaluation (benign, attacks, calibration, sensitivity, runtime) to results/."""
import os,sys,json,csv,shutil
from pathlib import Path
RELEASED=os.environ.get('V2X_RELEASED_RECEIVER')=='1'  # see run_study.py
R=Path('work/results_released' if RELEASED else 'work/results');O=Path('results_released' if RELEASED else 'results');O.mkdir(parents=True,exist_ok=True)
d=json.loads((R/'results.json').read_text())
for key in ['benign','attacks','calibration','sensitivity','runtime']:
 rows=d[key];fields=list(dict.fromkeys(k for x in rows for k in x))
 with open(O/(key+'.csv'),'w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
shutil.copyfile(R/'results.json',O/'results.json')
models=['Physical','IsolationForest','SupervisedTrees']
attacks=sorted({x['attack'] for x in d['attacks'] if x['scenario']=='InTAS_highway_2'})
for key in ['audit','calibration','benign','runtime','environment']:print(key,json.dumps(d.get(key)),flush=True)
print('HIGHWAY FAMILY RESULTS')
for a in attacks:
 r=[next(x for x in d['attacks'] if x['scenario']=='InTAS_highway_2' and x['attack']==a and x['model']==m and x['policy']=='block' and x['alpha']==.01) for m in models]
 print(a,r[0]['episodes'],[round(x['recall_1s']*100,2) for x in r],round(r[2]['roc_auc'],4),r[2]['proxy_episodes'],r[2]['changed_messages'],r[2]['proxy_recall_1s'])
print('URBAN')
for x in d['attacks']:
 if x['scenario']=='InTAS_urban_2' and x['alpha']==.01 and x['policy'] in ['block','target_block']:print(x)
