"""Detection delay and block statistics (Supplementary Table S12)."""
from revision_experiments import *
def main():
    S=base();Q=thresholds(S,D(HW,'','Validation'));T=thresholds(S,D(UR,'','Validation'));rows=[]
    for sc,sp in((HW,'Validation'),(HW,'Test'),(UR,'Validation'),(UR,'Test')):
        d=D(sc,'',sp);n=np.bincount(d['blk']);n=n[n>0];s=S(d['X']);r={'scenario':sc,'partition':sp,'blocks':len(n),'messages':int(n.sum()),'median_messages':float(np.median(n)),'p99_messages':float(np.percentile(n,99)),'mean_messages':float(n.mean())}
        for m in M: b=bmax(d['blk'],s[m]);r[m+'_above_source']=float(np.mean(b>Q[m]['block']));r[m+'_above_target']=float(np.mean(b>T[m]['block']))
        rows.append(r)
    write('r14_block_statistics.csv',rows);rows=[]
    for sc,a in scen():
        d=D(sc,a);s=S(d['X'])
        for m in M:
            for p in('message','block'):
                t=np.asarray(ep_table(d,s[m]>Q[m][p])[1],float);f=t[np.isfinite(t)];rows.append({'scenario':sc,'attack':a,'model':m,'policy':p,'episodes':len(t),'detected':len(f),'median_delay_s':float(np.median(f)) if len(f) else None,'p90_delay_s':float(np.percentile(f,90)) if len(f) else None})
    write('r14_detection_delay.csv',rows)
if __name__=='__main__': main()
