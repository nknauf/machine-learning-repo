"""Matched checkpoint evaluation of MC-A and frozen V2 models."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch,joblib
from torch import nn
from scipy.optimize import minimize, minimize_scalar
from m4_macro_residual import FEATURES,macro,state,logit,sigmoid,weights,metrics,checkpoints,plt
from m4_macro_residual_v2 import enhanced
from possession_monte_carlo import simulate_margins,probability

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('snapshots'); ap.add_argument('--templates',default='m5_possession_model_v2/empirical_templates.csv'); ap.add_argument('--model-dir',default='m4_v2_results'); ap.add_argument('--output-dir',default='m5_results'); ap.add_argument('--simulations',type=int,default=20000); ap.add_argument('--bootstrap',type=int,default=10000); ap.add_argument('--seed',type=int,default=42); a=ap.parse_args()
    if min(a.simulations,a.bootstrap)<1: ap.error('Positive counts required')
    out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True); md=Path(a.model_dir)
    d=pd.read_csv(a.snapshots,usecols=['game_id','game_date','score_diff','home_win','pregame_home_prob']+FEATURES); d.game_date=pd.to_datetime(d.game_date,utc=True).dt.normalize()
    if d.duplicated(['game_id','time_remaining']).any() or d.isna().any().any() or not d.possession_owner.isin([-1,0,1]).all(): raise ValueError('Invalid snapshots')
    dates=pd.to_datetime(['2024-07-01','2025-02-01','2025-07-01','2026-07-01'],utc=True)
    parts=[]
    for name,start,end in zip(['development','validation','test'],dates,dates[1:]):
        g=d[(d.game_date>=start)&(d.game_date<end)]; cs=[]
        for t in [600,300,120]:
            c=checkpoints(g,t,60); c['checkpoint_seconds']=t; cs.append(c)
        c=pd.concat(cs,ignore_index=True); c['split']=name; parts.append(c); print(name,c.game_id.nunique(),len(c),flush=True)
    del d
    d=pd.concat(parts,ignore_index=True); bases=joblib.load(md/'baselines.joblib'); d['M0']=bases['M0'].predict_proba(macro(d))[:,1]; d['I']=bases['I'].predict_proba(enhanced(d))[:,1]
    saved=torch.load(md/'J.pth',map_location='cpu',weights_only=True); scaler=joblib.load(md/'J_scaler.joblib'); layers=[]; n=7
    for h in saved['hidden']: layers.extend([nn.Linear(n,h),nn.ReLU()]); n=h
    layers.append(nn.Linear(n,1)); net=nn.Sequential(*layers); net.load_state_dict(saved['state_dict']); net.eval()
    with torch.no_grad(): delta=.5*np.tanh(net(torch.tensor(scaler.transform(state(d,d.I.to_numpy())),dtype=torch.float32)).numpy()[:,0])
    d['J']=sigmoid(logit(d.I.to_numpy())+delta) if saved['best_epoch'] else d.I
    templates=pd.read_csv(a.templates); meta=json.loads(Path(a.templates).with_name('metadata.json').read_text()); assert meta['training_season']==2024 and templates['count'].sum()==meta['training_possessions']
    sims=simulate_margins(templates,d.time_remaining.unique(),a.simulations,a.seed); d['MC-A']=[probability(sims[t],m,o) for t,m,o in zip(d.time_remaining,d.score_diff,d.possession_owner)]; print('MC predictions complete',flush=True)
    # J was trained on early 2025, so fit all ensemble weights on late 2025 only.
    val=d[d.split=='validation']; y=val.home_win.to_numpy(); w=weights(val); mc=val['MC-A'].to_numpy(); t=val.time_remaining.to_numpy()/600
    def fit(base):
        p=val[base].to_numpy(); return float(minimize_scalar(lambda x:np.average((y-(x*p+(1-x)*mc))**2,weights=w),bounds=(0,1),method='bounded').x)
    wi,wj=fit('I'),fit('J'); p=val.I.to_numpy()
    def objective(b):
        q=sigmoid(b[0]+b[1]*t); return np.average((y-(q*p+(1-q)*mc))**2,weights=w)
    opt=minimize(objective,[0.,0.],method='L-BFGS-B',bounds=[(-12,12),(-12,12)],options={'ftol':1e-14,'gtol':1e-10}); b=opt.x
    d['M5-D']=.5*(d.I+d['MC-A']); d['M5-E']=wi*d.I+(1-wi)*d['MC-A']; q=sigmoid(b[0]+b[1]*d.time_remaining/600); d['M5-F']=q*d.I+(1-q)*d['MC-A']; d['M5-G']=wj*d.J+(1-wj)*d['MC-A']
    names=['M0','I','J','MC-A','M5-D','M5-E','M5-F','M5-G']; rows=[]; boot=[]; rng=np.random.default_rng(a.seed)
    for split in ['validation','test']:
        g=d[d.split==split]
        for scope,c in [('combined_checkpoints',g)]+[(str(t),g[g.checkpoint_seconds==t]) for t in [600,300,120]]:
            for name in names: rows.append(dict(split=split,scope=scope,model=name,games=c.game_id.nunique(),snapshots=len(c),**metrics(c,c[name].to_numpy())))
            if split!='test': continue
            for metric in ['brier','log_loss']:
                yy=c.home_win.to_numpy(); pp=c[names].to_numpy(); qq=np.clip(pp,1e-7,1-1e-7); err=(yy[:,None]-pp)**2 if metric=='brier' else -yy[:,None]*np.log(qq)-(1-yy[:,None])*np.log1p(-qq)
                eg=pd.DataFrame(err,columns=names).assign(game_id=c.game_id.to_numpy()).groupby('game_id').mean()
                for ref in ['I','J']:
                    diff=eg[ref].to_numpy()[:,None]-eg.to_numpy(); samples=[]
                    for k in range(0,a.bootstrap,64): samples.append(diff[rng.integers(len(eg),size=(min(64,a.bootstrap-k),len(eg)))].mean(1))
                    lo,hi=np.quantile(np.concatenate(samples),[.025,.975],axis=0)
                    for i,name in enumerate(names): boot.append(dict(scope=scope,baseline=ref,model=name,metric=metric,improvement=diff[:,i].mean(),ci_low=lo[i],ci_high=hi[i]))
    r=pd.DataFrame(rows); r.to_csv(out/'comparison.csv',index=False); pd.DataFrame(boot).to_csv(out/'bootstrap.csv',index=False); d.to_csv(out/'predictions.csv',index=False)
    selected=r[(r.split=='validation')&(r.scope=='combined_checkpoints')].sort_values('brier').iloc[0].model
    (out/'ensemble_weights.json').write_text(json.dumps(dict(I_weight=wi,J_weight=wj,time_intercept=float(b[0]),time_slope=float(b[1]),optimizer_success=bool(opt.success),selected=selected,simulations=a.simulations),indent=2)); print('Validation-selected (weights fitted on same validation set):',selected); print(r[(r.split=='test')&(r.scope=='combined_checkpoints')].to_string(index=False)); print('Saved',out)
    g=d[d.split=='test']; fig,ax=plt.subplots()
    for name in names:
        vals=[metrics(c,c[name].to_numpy())['brier'] for _,c in g.groupby('checkpoint_seconds')]; ax.plot([2,5,10],vals,'o-',label=name)
    ax.invert_xaxis(); ax.set(xlabel='Minutes remaining',ylabel='Brier score'); ax.legend(ncol=2); fig.tight_layout(); fig.savefig(out/'checkpoint_brier.png',dpi=180); plt.close(fig)
if __name__=='__main__': main()
