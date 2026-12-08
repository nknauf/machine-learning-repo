"""Scale frozen V4-B corrections; no model fitting. Use trusted local V4 artifacts."""
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import log_loss
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FEATURES=['score_diff','pregame_home_prob','possession_owner','home_fouls','away_fouls','home_bonus','away_bonus']
ALPHAS=[0.,.1,.25,.5,.75,1.]
EDGES=[0,60,120,300,600,1200,1800,2400]
LABELS=['0–1','1–2','2–5','5–10','10–20','20–30','30–40']
def logit(p):
    p=np.clip(p,1e-6,1-1e-6); return np.log(p/(1-p))
def sigmoid(x): return 1/(1+np.exp(-np.clip(x,-30,30)))
def weights(d): return 1/d.groupby('game_id').game_id.transform('size').to_numpy()
def predict(p,a,alpha): return np.where(np.asarray(alpha)==0,p,sigmoid(logit(p)+a*alpha))
def brier(d,p): return np.average((d.home_win.to_numpy()-p)**2,weights=weights(d))
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('csv'); ap.add_argument('--model-dir',default='m1_rl_v4_models'); ap.add_argument('--output-dir',default='m1_rl_v5_results'); ap.add_argument('--validation-start',default='2025-11-12'); ap.add_argument('--test-start',default='2026-01-19'); ap.add_argument('--v4-results',default='m1_rl_v4_results.csv'); args=ap.parse_args()
    folder=Path(args.model_dir); out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True)
    baseline=joblib.load(folder/'baseline.joblib'); sc=joblib.load(folder/'B_scaler.joblib'); ck=torch.load(folder/'B_agent.pth',map_location='cpu',weights_only=True)
    if baseline['fallback'] is None: raise ValueError('V5 requires the reconstructed V4 baseline artifacts.')
    if sc['columns']!=list(range(2,9)): raise ValueError('Unexpected B feature order')
    actions=np.asarray(ck['actions']); agent=nn.Sequential(nn.Linear(ck['input_dim'],64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,len(actions))); agent.load_state_dict(ck['state_dict']); agent.eval()
    d=pd.read_csv(args.csv,usecols=FEATURES+['game_id','game_date','time_remaining','home_win']); d.game_date=pd.to_datetime(d.game_date,utc=True).dt.normalize()
    b,c=[pd.Timestamp(x,tz='UTC') for x in (args.validation_start,args.test_start)]
    if b>=c: raise ValueError('Invalid dates')
    val=d[(d.game_date>=b)&(d.game_date<c)].copy(); test=d[d.game_date>=c].copy()
    if val.empty or test.empty: raise ValueError('Empty split')
    def infer(g):
        t=g.time_remaining.to_numpy(); bucket=np.where(t<=30,np.ceil(t),np.where(t<=60,30+np.ceil((t-30)/2),45+np.ceil((t-60)/10))).astype(int)
        basic=FEATURES[:2]; p=baseline['fallback'].predict_proba(g[basic+['time_remaining']])[:,1]
        for k,m in baseline['models'].items():
            mask=bucket==k
            if mask.any(): p[mask]=m.predict_proba(g.loc[mask,basic])[:,1]
        x=sc['scaler'].transform(np.column_stack([g[FEATURES+['time_remaining']].to_numpy(),logit(p)])[:,sc['columns']]); x=torch.tensor(x,dtype=torch.float32)
        with torch.no_grad(): a=actions[torch.cat([agent(z).argmax(1) for z in x.split(8192)]).numpy()]
        bins=np.searchsorted(EDGES[1:],t,side='left'); return p,a,bins
    pv,av,iv=infer(val)
    scores=[brier(val,predict(pv,av,a)) for a in ALPHAS]; best=ALPHAS[int(np.argmin(scores))]
    strengths=[]; intervals=[]
    for i,label in enumerate(LABELS):
        mask=iv==i; g=val.loc[mask]; alpha=0.
        if not g.empty: alpha=min(ALPHAS,key=lambda a:brier(g,predict(pv[mask],av[mask],a)))
        strengths.append(alpha); intervals.append(dict(minutes=label,alpha=alpha,validation_games=g.game_id.nunique(),validation_m1=brier(g,pv[mask]) if len(g) else np.nan,validation_scaled=brier(g,predict(pv[mask],av[mask],alpha)) if len(g) else np.nan))
    strengths=np.array(strengths); vp=predict(pv,av,strengths[iv]); time_score=brier(val,vp)
    selected=min([('M1',scores[0]),('constant',min(scores)),('time_dependent',time_score)],key=lambda x:x[1])[0]
    print('Validation-selected constant alpha:',best,'; selected approach:',selected)
    pt,at,it=infer(test)
    # Check saved V4 test predictions against reconstructed inference, in original row order.
    old=pd.read_csv(args.v4_results,usecols=['game_id','time_remaining','m1_probability','rl_B_probability'])
    if len(old)!=len(test) or not np.array_equal(old[['game_id','time_remaining']].to_numpy(),test[['game_id','time_remaining']].to_numpy()) or not np.allclose(old.m1_probability,pt,atol=1e-7,rtol=0) or not np.allclose(old.rl_B_probability,predict(pt,at,1),atol=1e-7,rtol=0): raise ValueError('V4 reproduction check failed: verify dataset, dates and model files.')
    print('V4 prediction reproduction check passed.')
    rows=[]; w=weights(test); y=test.home_win.to_numpy()
    def record(name,alpha,v,p):
        rows.append(dict(model=name,alpha=alpha,validation_brier=v,test_brier=brier(test,p),test_log_loss=log_loss(y,p,labels=[0,1],sample_weight=w),test_accuracy=np.average((p>=.5)==y,weights=w)))
    test['m1_probability']=pt; test['rl_B_probability']=predict(pt,at,1)
    for a,v in zip(ALPHAS,scores): record(f'alpha_{a:g}',a,v,predict(pt,at,a))
    test['constant_probability']=predict(pt,at,best); test['time_dependent_probability']=predict(pt,at,strengths[it]); record('time_dependent',np.nan,time_score,test.time_dependent_probability)
    test['selected_probability']=test[{'M1':'m1_probability','constant':'constant_probability','time_dependent':'time_dependent_probability'}[selected]]
    for i,r in enumerate(intervals):
        mask=it==i; g=test.loc[mask]; r['test_m1']=brier(g,pt[mask]) if len(g) else np.nan; r['test_scaled']=brier(g,test.time_dependent_probability.to_numpy()[mask]) if len(g) else np.nan
    summary=pd.DataFrame(rows); summary.to_csv(out/'comparison.csv',index=False); pd.DataFrame(intervals).to_csv(out/'time_strengths.csv',index=False); test.to_csv(out/'predictions.csv',index=False); (out/'selected.txt').write_text(f'{selected}\nconstant_alpha={best}\n')
    print(summary.to_string(index=False)); print(pd.DataFrame(intervals).to_string(index=False))
    plt.figure(figsize=(9,5)); plt.plot(ALPHAS,scores,marker='o',label='Validation'); plt.axhline(scores[0],linestyle='--',label='M1 validation'); plt.xlabel('Correction strength'); plt.ylabel('Validation Brier score'); plt.legend(); plt.grid(alpha=.3); plt.tight_layout(); plt.savefig(out/'correction_strength.png',dpi=300); plt.close()
    plot=pd.DataFrame({'game_id':test.game_id,'minute':np.ceil(test.time_remaining/60).astype(int)})
    for name,col in [('M1','m1_probability'),('V4-B','rl_B_probability'),('V5 constant','constant_probability'),('V5 time-dependent','time_dependent_probability')]: plot[name]=(test.home_win-test[col])**2
    plot.groupby(['minute','game_id']).mean().groupby('minute').mean().plot(figsize=(12,6)); plt.gca().invert_xaxis(); plt.xlabel('Minutes remaining (one-minute bins)'); plt.ylabel('Test Brier score'); plt.grid(alpha=.3); plt.tight_layout(); plt.savefig(out/'game_time_comparison.png',dpi=300); plt.close()
    plt.figure(figsize=(9,5)); plt.bar(LABELS,strengths); plt.ylim(0,1.05); plt.xlabel('Minutes remaining'); plt.ylabel('Validation-selected correction strength'); plt.tight_layout(); plt.savefig(out/'time_strengths.png',dpi=300); plt.close()
    print('Saved results to',out)
if __name__=='__main__': main()
