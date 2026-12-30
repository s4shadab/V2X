"""Join of attack records with the unmodified receiver logs, all 30 archives (test partitions)."""
from revision_experiments import *
def part():
    rows=[]
    for sc,a in scen():
        d=D(sc,a);b=benign(sc,'Test')[0];y=d['y']==1;k=np.flatnonzero(y&(d['j']>=0));j=d['j'][k];key=np.char.add(np.char.add(np.char.add(b['rx'],'|'),b['mid'].astype(str)),np.char.add('|',b['sid']));r={'scenario':sc,'attack':a,'messages':len(y),'malicious':int(y.sum()),'matched_percent':100*len(k)/y.sum(),'duplicate_keys':int(len(key)-len(np.unique(key))),'sender_equal_percent':100*float(np.mean(b['sid'][j]==d['sid'][k])) if len(k) else None,'max_reception_difference_s':float(np.abs(d['rcv'][k]-b['rcv'][j]).max()/1e9) if len(k) else None,'generation_equal_percent':100*float(np.mean(d['snd'][k]==b['snd'][j])) if len(k) else None};rows.append(r)
    write('r14_join_audit.csv',rows)
if __name__=='__main__': part()
