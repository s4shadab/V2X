"""Runs the dataset authors' attack generator on the unmodified highway test logs, as published and with the receiver columns updated, and audits the stored receiver position.
Usage: python work/generator_test.py <attackGenerator.py> <InTAS_highway_2.zip> <scratch folder>"""
import csv,io,json,os,random,re,runpy,shutil,sys,zipfile,contextlib,types
from multiprocessing import Pool
from pathlib import Path,PureWindowsPath
import numpy as np
A=['randomPositionOffset','randomSpeedOffset','suddenStop','dataReplay','trafficCongestionSybil','constantPositionOffset','constantSpeedOffset','timeDelayAttack']
def job(a):
    gen,W,att,ver=a; W=Path(W); src=Path(gen).read_text(encoding='utf-8'); n=0
    if ver=='corrected':   # one added statement after each update of the text field
        src,n=re.subn(r"^( *)(\w+)\['receiver_pos'\] = msg\['receiver_pos'\]\n",lambda m:m[0]+f"{m[1]}for c in ('lat','lon','alt'): {m[2]}['receiver_pos_'+c] = msg['receiver_pos_'+c]\n",src,flags=re.M)
    d=W/ver/att; shutil.rmtree(d,ignore_errors=True); d.mkdir(parents=True); p=d/'gen.py'; p.write_text(src,encoding='utf-8'); inp=d/'logs'; shutil.copytree(W/'in',inp)
    sys.modules['traci']=types.ModuleType('traci')   # SUMO is needed by position mirroring only
    sys.argv=['gen',str(inp),att,'none']; random.seed(1); np.random.seed(1)
    with contextlib.redirect_stdout(io.StringIO()): runpy.run_path(str(p),run_name='__main__')
    B={};M={}
    for f in (W/'in').glob('*.json'):
        for m in json.loads(f.read_text(encoding='utf-8')): B[f.stem,int(m['messageID'])]=m['receiver']['pos'];M.setdefault(int(m['messageID']),{})[f.stem]=m
    xy=lambda s:np.array([float(v) for v in s.split(',')[:2]]); mal=dis=tr=0
    for f in (d/f'logs_{att}').glob('*.json'):
        for m in json.loads(f.read_text(encoding='utf-8')):
            if int(m['attacker'])!=1: continue
            mal+=1; k=int(m['messageID'])
            if (f.stem,k) not in B:   # inserted Sybil message: original broadcast has the same send-time multiple
                c=[k-2000000-q for q in range(6) if (f.stem,k-2000000-q) in B and (int(m['sendTime'])-int(M[k-2000000-q][f.stem]['sendTime']))%(2000000+q)==0 and int(m['sendTime'])>int(M[k-2000000-q][f.stem]['sendTime'])]
                if not c: continue
                k=min(c,key=lambda x:np.hypot(*(xy(M[x][f.stem]['sender']['pos'])-xy(m['sender']['pos']))))
            tr+=1; dis+=np.hypot(*(xy(m['receiver']['pos'])-xy(B[f.stem,k])))>1e-6
    r={'attack':att,'generator':ver,'statements_added':n,'malicious':mal,'traced':tr,'displaced':int(dis),'displaced_percent':round(100*dis/tr,2)}; print(r,flush=True); return r
if __name__=='__main__':
    gen,z,W=sys.argv[1:4]; W=Path(W); (W/'in').mkdir(parents=True,exist_ok=True); q=zipfile.ZipFile(z); q=zipfile.ZipFile(io.BytesIO(q.read(next(n for n in q.namelist() if '/Test/' in n and n.endswith('.zip')))))
    for n in q.namelist():
        if n.endswith('.json') and len(json.loads(q.read(n))): (W/'in'/PureWindowsPath(n).name).write_bytes(q.read(n))
    with Pool(2,maxtasksperchild=1) as p: R=p.map(job,[(gen,str(W),a,v) for a in A for v in('published','corrected')],chunksize=1)
    with open('results/r12_generator_test.csv','w',newline='',encoding='utf-8') as f: w=csv.DictWriter(f,R[0]); w.writeheader(); w.writerows(R)
    print('COMPLETE')
