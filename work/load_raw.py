"""Parse the released archives into flat arrays (one npz per archive and partition)."""
import io,json,sys,zipfile,os
from pathlib import Path,PureWindowsPath
import numpy as np
DATA=Path(os.environ.get('V2X_DATA','work/data')); RAW=Path(os.environ.get('V2X_RAW','work/cache/raw')); RAW.mkdir(parents=True,exist_ok=True)
def load(scenario,attack,split):
    tag=scenario+('_'+attack if attack else ''); f=RAW/f'{tag}_{split}.npz'
    if f.exists(): return dict(np.load(f,allow_pickle=False))
    z=zipfile.ZipFile(DATA/(tag+'.zip')); name=next(n for n in z.namelist() if '/'+split+'/' in n and n.endswith('.zip'))
    q=zipfile.ZipFile(io.BytesIO(z.read(name))); num=[];rx=[];alias=[];sid=[];mid=[];rcv=[];snd=[];y=[]
    xy=lambda p:[float(v) for v in (p.split(',') if isinstance(p,str) else p)[:2]]
    for fn in sorted(n for n in q.namelist() if n.endswith('.json')):
        ms=json.loads(q.read(fn)); ms.sort(key=lambda m:float(m['rcvTime'])); r0=PureWindowsPath(fn).stem
        for m in ms:
            s=m['sender'];r=m['receiver']
            num.append(xy(s['pos'])+[float(s['spd']),float(s['acl']),float(s['hed'])]+xy(s['pos_noise'])+[float(s['spd_noise']),float(s['hed_noise']),float(s.get('distance_to_road_edge','nan'))]+xy(r['pos'])+xy(r['pos_noise'])+[float(r['spd']),float(r['hed'])])
            rx.append(r0);alias.append(str(m['sender_alias']));sid.append(str(m['sender_id']));mid.append(int(m['messageID']));rcv.append(int(m['rcvTime']));snd.append(int(m['sendTime']));y.append(int(m.get('attacker',0)))
    a=np.asarray(num,dtype=float)
    d=dict(sp=a[:,0:2],ss=a[:,2],sa=a[:,3],sh=a[:,4],spn=a[:,5:7],ssn=a[:,7],shn=a[:,8],edge=a[:,9],rp=a[:,10:12],rpn=a[:,12:14],rs=a[:,14],rh=a[:,15],rx=np.asarray(rx),alias=np.asarray(alias),sid=np.asarray(sid),mid=np.asarray(mid),rcv=np.asarray(rcv),snd=np.asarray(snd),y=np.asarray(y,dtype=np.uint8))
    np.savez_compressed(f,**d); print('RAW',tag,split,len(y),int(d['y'].sum()),flush=True); return d
if __name__=='__main__':
    hw,ur='InTAS_highway_2','InTAS_urban_2'
    jobs=[(hw,'',s) for s in ('Train','Validation','Test')]
    A=sorted(p.stem[len(hw)+1:] for p in DATA.glob(hw+'_*.zip')); jobs+=[(hw,a,s) for s in ('Test','Train','Validation') for a in A]
    jobs+=[(ur,'',s) for s in ('Validation','Test','Train')]
    for p in sorted(DATA.glob(ur+'_*.zip')): jobs+=[(ur,p.stem[len(ur)+1:],'Test')]
    from multiprocessing import Pool
    with Pool(int(os.environ.get('V2X_JOBS','2'))) as pool: pool.starmap(load,jobs,chunksize=1)
