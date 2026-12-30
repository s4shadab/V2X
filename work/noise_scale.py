import sys;sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from evidence import *
import pandas as pd
g=np.random.default_rng(5);import json;Q=json.load(open('results/thresholds.json',encoding='utf-8'))
S=Scorers()
for sc in(HW,UR):
    b=benign(sc,'Test')[0];N=len(b['y']);i=g.integers(0,N,N);a=(b['rp'],b['rs'],b['rh']);c0=cpa(b['sp'],b['ss'],b['sh'],*a)[0];c1=cpa(b['sp']-b['spn']+b['spn'][i],b['ss']-b['ssn']+b['ssn'][i],b['sh']-b['shn']+b['shn'][i],*a)[0];x=np.abs(c1-c0);f=(c0<3)!=(c1<3)
    near=np.minimum(c0,c1)<10; q=np.quantile(x[f],[.5,.95,.99]);print(sc,'noise shift all',np.quantile(x,[.5,.95]).round(2),'noise shift among changed',q.round(2),'share changed & shift>q95')
    L=q[1]
    for at in attacks(sc):
        if at=='trafficCongestionSybil':continue
        d=prepare(sc,at,'Test');k=np.flatnonzero((d['y']==1)&(d['j']>=0));j=d['j'][k];r=(d['rp'][k],d['rs'][k],d['rh'][k]);ca=cpa(d['sp'][k],d['ss'][k],d['sh'][k],*r)[0];cn=cpa(b['sp'][j],b['ss'][j],b['sh'][j],*r)[0];ch=((ca<3)!=(cn<3));big=ch&(np.abs(ca-cn)>L)
        if ch.sum(): h=S(d['X'][k])['SupervisedTrees']>Q['SupervisedTrees']['block'];print(' ',at,'changed',ch.sum(),'beyond noise p95',big.sum(),'flagged',round(100*h[big].mean(),2) if big.any() else None)
