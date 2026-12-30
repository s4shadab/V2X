"""Download and verify the archives (highway and urban, 2 AM), the road network and the CaTch check functions."""
import hashlib,json,time,urllib.request
from pathlib import Path
D=Path('work/data');C=Path('work/catch_code');D.mkdir(parents=True,exist_ok=True);C.mkdir(parents=True,exist_ok=True)
G='https://raw.githubusercontent.com/VeReMi-dataset/VeReMi-NextGen/acda994bae9966df6ae2f292a2945d8d91e249ce/Generator/'
def get(u,p):
    for k in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'Mozilla/5.0'}),timeout=180) as r,open(p,'wb') as w:
                while c:=r.read(2**20): w.write(c)
            return
        except Exception as e: print('RETRY',p.name,e,flush=True);time.sleep(5*(k+1))
    raise RuntimeError(u)
for f in json.loads((D/'record.json').read_text(encoding='utf-8'))['files']:
    if f['key'].startswith(('InTAS_highway_2','InTAS_urban_2')) and f['key'].endswith('.zip'):
        p=D/f['key'];ok=lambda:p.exists() and 'md5:'+hashlib.md5(p.read_bytes()).hexdigest()==f['checksum']
        if not ok(): get(f['links']['self'],p)
        assert ok(),p; print('VERIFIED',p.name,flush=True)
p=D/'ingolstadt.net.xml'
if not p.exists(): get(G+'simulation/mosaic/scenarios/InTAS_highway_2_4_test/sumo/ingolstadt.net.xml',p)
assert hashlib.md5(p.read_bytes()).hexdigest()=='17b864dcf9b848c548137889fabdf048','road network checksum'
if not (C/'attackGenerator.py').exists(): get(G+'attackGenerator/attackGenerator.py',C/'attackGenerator.py')
for n in('catch_checks.py','data_structures.py','mdm_lib.py'):
    if not (C/n).exists(): get(G+'MBD_systems/'+n,C/n)
print('COMPLETE')
