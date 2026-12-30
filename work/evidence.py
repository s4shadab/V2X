"""Independent evidence: road-map distance and cross-sender duplicate distance; warning rules."""
from lib import *
import shapely,xml.etree.ElementTree as ET
NET=os.environ.get('V2X_NET','work/data/ingolstadt.net.xml'); EV=Path(os.environ.get('V2X_EV','work/cache/evidence')); EV.mkdir(parents=True,exist_ok=True)
_m={}
def roadmap():
    if _m: return _m
    A=[];B=[];W=[]
    for _,e in ET.iterparse(NET):
        if e.tag=='edge':
            for l in e.findall('lane'):
                al,dis=l.get('allow'),l.get('disallow')
                if ('passenger' in al.split()) if al else not (dis and ({'passenger','all'}&set(dis.split()))):
                    q=[tuple(float(v) for v in p.split(',')[:2]) for p in l.get('shape').split()]
                    for a,b in zip(q,q[1:]):
                        if a!=b: A.append(a);B.append(b);W.append(float(l.get('width','3.2')))
            e.clear()
    A,B,W=map(np.array,(A,B,W)); S=shapely.linestrings(np.stack([A,B],1)); h=np.degrees(np.arctan2(*(B-A).T))%360
    _m['all']=(shapely.STRtree(S),W)
    for k in range(16):
        i=np.abs((h-k*22.5+180)%360-180)<=60; _m[k]=(shapely.STRtree(S[i]),W[i])
    return _m
def offroad(sp,hed=None,cap=200.):
    m=roadmap(); p=shapely.points(sp); out=np.full(len(sp),cap)
    def q(ix,t,w):
        r,dist=t.query_nearest(p[ix],max_distance=cap,return_distance=True,all_matches=False); out[ix[r[0]]]=np.maximum(dist-w[r[1]]/2,0)
    if hed is None: q(np.arange(len(sp)),*m['all'])
    else:
        k=np.round((hed%360)/22.5).astype(int)%16
        for s in range(16):
            i=np.flatnonzero(k==s)
            if len(i): q(i,*m[s])
    return out
def duplicate(d,win=10.):
    """Distance from the reported position to the closest position reported by another alias to the same receiver within the previous 10 s."""
    out=np.full(len(d['y']),200.)
    for r in np.unique(d['rx']):
        ix=np.flatnonzero(d['rx']==r); t=d['t'][ix]; lo=np.searchsorted(t,t-win)
        for k,i in enumerate(ix):
            c=ix[lo[k]:k]; c=c[d['alias'][c]!=d['alias'][i]]
            if len(c): out[i]=min(200.,np.hypot(*(d['sp'][c]-d['sp'][i]).T).min())
    return out
def evidence(sc,a,split):
    f=EV/f"{sc}_{a or 'benign'}_{split}.npz"
    if f.exists(): return np.load(f)['E']
    d=prepare(sc,a,split); E=np.stack([offroad(d['sp']),offroad(d['sp'],d['sh']),duplicate(d)],1); np.savez_compressed(f,E=E); print('EVIDENCE',sc,a,split,flush=True); return E
def cpa(sp,ss,sh,rp,rs,rh,H=5.):
    r=sp-rp;u=vel(ss,sh)-vel(rs,rh);a=(u*u).sum(1); tau=np.where(a>1e-10,np.clip(-(r*u).sum(1)/np.maximum(a,1e-10),0,H),0); return np.hypot(*(r+u*tau[:,None]).T),tau
def ttc(sp,ss,sh,rp,rs,rh,L=5.,W=1.8):
    """First time at which two L x W rectangles with constant velocity overlap (separating axes); inf if never."""
    r=sp-rp;u=vel(ss,sh)-vel(rs,rh); n=len(ss); a1,a2=np.radians(sh),np.radians(rh)
    f1,f2=np.stack([np.sin(a1),np.cos(a1)],1),np.stack([np.sin(a2),np.cos(a2)],1); g=lambda f:np.stack([f[:,1],-f[:,0]],1)
    lo=np.zeros(n);hi=np.full(n,np.inf)
    for ax in(f1,g(f1),f2,g(f2)):
        R=sum(np.abs((ax*f).sum(1))*L/2+np.abs((ax*g(f)).sum(1))*W/2 for f in(f1,f2)); p=(r*ax).sum(1);v=(u*ax).sum(1); mv=np.abs(v)>1e-9; vv=np.where(mv,v,1)
        t1=np.where(mv,np.minimum((-R-p)/vv,(R-p)/vv),np.where(np.abs(p)<=R,-np.inf,np.inf)); t2=np.where(mv,np.maximum((-R-p)/vv,(R-p)/vv),np.where(np.abs(p)<=R,np.inf,-np.inf))
        lo=np.maximum(lo,t1);hi=np.minimum(hi,t2)
    return np.where(lo<=hi,lo,np.inf)
if __name__=='__main__':
    J=[(HW,'',s) for s in('Train','Validation','Test')]+[(HW,a,s) for s in('Train','Test') for a in attacks(HW) if s=='Test' or a in KNOWN]+[(UR,'',s) for s in('Train','Validation','Test')]+[(UR,a,'Test') for a in attacks(UR)]
    from multiprocessing import Pool
    with Pool(2) as p: p.starmap(evidence,J,chunksize=1)
