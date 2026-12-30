"""CaTch parameters re-optimized for F1 on corrected training records of the four variants used to train the trees (published search space)."""
import optuna,json
from catch_rerun import *
optuna.logging.set_verbosity(optuna.logging.WARNING);K=dict(MAX_DELTA_INTERSECTION=(1,5),MAX_PLAUSIBLE_RANGE=(300,500),MAX_PLAUSIBLE_SPEED=(30,70),MAX_PLAUSIBLE_ACCEL=(3,10),MAX_PLAUSIBLE_DECEL=(3,20),MAX_HEADING_CHANGE=(45,145),MAX_PLAUSIBLE_DIST_NEGATIVE=(-5,0),MAX_TIME_DELTA=(1,5),POS_HEADING_TIME=(1,5),MAX_MGT_RNG_UP=(0,7),MAX_MGT_RNG_DOWN=(0,7),MAX_NON_ROUTE_SPEED=(0,3))
def f1c(d,F): h=(F<.5).any(1);y=d['y']==1;return h,y
if __name__=='__main__':
    g=np.random.default_rng(0);DD=[]
    for a in KNOWN:
        d=prepare(HW,a,'Train');r=np.unique(d['rx']);k=np.isin(d['rx'],g.choice(r,len(r)//4,replace=False));DD.append({x:(v[k] if len(v)==len(k) else v) for x,v in d.items() if x in('rx','sid','snd','rcv','sp','spn','ss','ssn','sh','shn','edge','rp','rpn','y')})
    pub=dict(P[HW])
    def ob(t):
        P[HW]={k:t.suggest_float(k,*v) for k,v in K.items()};tp=n=0
        for d in DD: h,y=f1c(d,factors(HW,d,d['rp']));tp+=(h&y).sum();n+=h.sum()+y.sum()
        return 2*tp/n
    s=optuna.create_study(direction='maximize',sampler=optuna.samplers.TPESampler(seed=1,multivariate=True));s.enqueue_trial(pub);s.optimize(ob,n_trials=int(sys.argv[1]) if len(sys.argv)>1 else 200)
    print('published',s.trials[0].value,'best',s.best_value,s.best_params,flush=True);P[HW]=dict(s.best_params);out={'params':s.best_params,'train_f1_published':s.trials[0].value,'train_f1_best':s.best_value}
    for a in attacks(HW): d=prepare(HW,a,'Test');h,y=f1c(d,factors(HW,d,d['rp']));out[a]=float(2*(h&y).sum()/(h.sum()+y.sum()));print(a,round(out[a],3),flush=True)
    d=prepare(HW,'','Test');d['edge']=fill_edge(HW,'Test');h=(factors(HW,d,d['rp'])<.5).any(1);out['benign_block_rate']=float(bmax(d['blk'],h.astype(float)).mean());print('blocks',out['benign_block_rate']);json.dump(out,open('results/r11_catch_retuned.json','w'),indent=1)
