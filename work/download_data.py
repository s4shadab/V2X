import concurrent.futures, hashlib, json, time, urllib.request
from pathlib import Path
root=Path('work/data'); root.mkdir(parents=True,exist_ok=True)
record=json.loads((root/'record.json').read_text())
names=[f['key'] for f in record['files'] if f['key'].startswith('InTAS_highway_2')]
names += ['InTAS_urban_2.zip','InTAS_urban_2_constantPositionOffset.zip','InTAS_urban_2_randomSpeedOffset.zip','InTAS_urban_2_Test_ground_truth.json']
names += ['README.md','LICENSE.txt']
manifest={f['key']:f for f in record['files']}
def get(name):
 f=manifest[name]; p=root/name
 for attempt in range(3):
  try:
   if not p.exists() or p.stat().st_size!=f['size']:
    req=urllib.request.Request(f['links']['self'],headers={'User-Agent':'ResearchDataDownload/1.0'})
    with urllib.request.urlopen(req,timeout=120) as r, open(p.with_suffix(p.suffix+'.part'),'wb') as w:
     while chunk:=r.read(2**20): w.write(chunk)
    p.with_suffix(p.suffix+'.part').replace(p)
   digest=hashlib.md5(p.read_bytes()).hexdigest()
   assert f['checksum']=='md5:'+digest, name
   print('VERIFIED',name,p.stat().st_size,flush=True)
   return {'name':name,'bytes':p.stat().st_size,'md5':digest,'url':f['links']['self']}
  except Exception as e:
   print('RETRY',name,str(e),flush=True);time.sleep(2)
 raise RuntimeError(name)
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
 result=list(pool.map(get,names))
(root/'download_manifest.json').write_text(json.dumps(result,indent=2))
print('COMPLETE',len(result),flush=True)
