"""M1 supervised residual: frozen original M1 or explicitly labeled reconstructed baseline.
Input: CSV of point-in-time snapshots; see --help and accompanying response.
"""
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import brier_score_loss, log_loss, accuracy_score

FEATURES = ['score_diff','pregame_home_prob','possession_owner','home_fouls','away_fouls','home_bonus','away_bonus']


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))

def logit(p):
    p = np.clip(p, 1e-6, 1-1e-6)
    return np.log(p/(1-p))

def weights(d):
    w = 1 / d.groupby('game_id')['game_id'].transform('size').to_numpy()
    return w / w.mean()

def bucket(t):
    return np.where(t <= 30, np.ceil(t), np.where(t <= 60, 30+np.ceil((t-30)/2), 45+np.ceil((t-60)/10))).astype(int)

def fit_m1(d):
    basic = ["score_diff", "pregame_home_prob"]
    def fit(g, cols):
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        model.fit(g[cols], g.home_win, logisticregression__sample_weight=weights(g))
        return model
    global_cols = basic + ['time_remaining']
    fallback = fit(d, global_cols)
    models = {k: fit(g, basic) for k,g in d.groupby('bucket') if g.game_id.nunique() >= 200 and g.home_win.nunique()==2}
    def predict(g):
        p = fallback.predict_proba(g[global_cols])[:,1]
        for k, model in models.items():
            mask = g.bucket.to_numpy()==k
            if mask.any(): p[mask] = model.predict_proba(g.loc[mask, basic])[:,1]
        return p
    return predict, fallback, models

def state(d,p):
    return np.column_stack([d[FEATURES[2:]+['time_remaining']].to_numpy(), logit(p)])

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv'); parser.add_argument('--epochs',type=int,default=30)
    parser.add_argument('--output',default='m1_residual_restricted_results.csv')
    parser.add_argument('--lr',type=float,default=0.0003)
    parser.add_argument('--patience',type=int,default=8)
    parser.add_argument('--model-dir',default='m1_residual_restricted_models')
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--original-predictions', help='CSV with game_id,time_remaining,m1_probability from frozen original M1')
    mode.add_argument('--reconstruct',action='store_true',help='Fit a simplified basic-feature M1, not the original model')
    parser.add_argument('--m1-cutoff',default='2025-01-02',help='Last date used to fit original M1 (inclusive); verify before use')
    parser.add_argument('--validation-start',default='2025-11-12')
    parser.add_argument('--test-start',default='2026-01-19')
    args=parser.parse_args()
    if args.epochs<1 or args.patience<1 or args.lr<=0: parser.error('Positive epochs, patience and lr required')
    rng=np.random.default_rng(42); torch.manual_seed(42)
    d=pd.read_csv(args.csv)
    required=FEATURES+['game_id','game_date','time_remaining','home_win']
    if missing:=set(required)-set(d.columns): raise ValueError(f'Missing columns: {sorted(missing)}')
    d=d[required].copy(); d.game_date=pd.to_datetime(d.game_date,utc=True).dt.normalize()
    if d.isna().any().any() or not np.isfinite(d[FEATURES+['time_remaining','home_win']].to_numpy()).all(): raise ValueError('Missing or invalid values; clean snapshots first.')
    if not d.home_win.isin([0,1]).all() or not d.time_remaining.between(1,2400).all() or not d.pregame_home_prob.between(0,1).all(): raise ValueError('Invalid outcome, clock or probability; use regulation snapshots only.')
    if (d.groupby('game_id')[['game_date','home_win']].nunique()>1).any().any(): raise ValueError('Game IDs must be globally unique and have consistent dates/outcomes.')
    d['bucket']=bucket(d.time_remaining)
    dates=np.sort(d.game_date.unique()); n=len(dates)
    if n<10: raise ValueError('Need at least ten distinct game dates; preferably multiple seasons.')
    cutoff,b,c=[pd.Timestamp(x,tz='UTC').normalize() for x in (args.m1_cutoff,args.validation_start,args.test_start)]
    if not cutoff<b<c: raise ValueError('Cutoffs must be chronological')
    train=d[d.game_date<=cutoff]
    bandit=d[(d.game_date>cutoff)&(d.game_date<b)].copy()
    val=d[(d.game_date>=b)&(d.game_date<c)].copy()
    test=d[d.game_date>=c].copy()
    if any(g.empty for g in (bandit,val,test)): raise ValueError('Empty residual, validation or test split')
    fallback=models=None
    if args.reconstruct:
        if train.empty: raise ValueError('Empty baseline training split')
        predict,fallback,models=fit_m1(train)
        pb,pv,pt=[predict(g) for g in (bandit,val,test)]
        baseline_name='Reconstructed M1 (not original)'
    else:
        keys=['game_id','time_remaining']
        predictions=pd.read_csv(args.original_predictions,usecols=keys+['m1_probability'])
        if predictions.duplicated(keys).any(): raise ValueError('Original prediction keys are not unique')
        def attach(g):
            if g.duplicated(keys).any(): raise ValueError('Snapshot keys are not unique; align using event IDs instead')
            merged=g.merge(predictions,on=keys,how='left',validate='one_to_one',sort=False)
            p=merged.m1_probability.to_numpy(dtype=float)
            if not np.isfinite(p).all() or not ((p>=0)&(p<=1)).all(): raise ValueError('Missing or invalid original predictions; exact coverage required')
            return p
        pb,pv,pt=[attach(g) for g in (bandit,val,test)]
        baseline_name='Frozen original M1 (externally supplied)'
    print(baseline_name,flush=True)
    for name,g in [('Baseline period',train),('Residual training',bandit),('Validation',val),('Test',test)]:
        print(f'{name}: {g.game_id.nunique()} games, {len(g)} snapshots, {g.game_date.min()} to {g.game_date.max()}',flush=True)
    scaler=StandardScaler().fit(state(bandit,pb))
    def tensor(g,p): return torch.tensor(scaler.transform(state(g,p)),dtype=torch.float32)
    xb,xv,xt=[tensor(g,p) for g,p in ((bandit,pb),(val,pv),(test,pt))]
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    agent=nn.Sequential(nn.Linear(xb.shape[1],64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1)).to(device)
    # Start at exactly the baseline (apart from probability clipping).
    nn.init.zeros_(agent[-1].weight); nn.init.zeros_(agent[-1].bias)
    opt=torch.optim.AdamW(agent.parameters(),lr=args.lr,weight_decay=0.001)
    y=torch.tensor(bandit.home_win.to_numpy(),dtype=torch.float32)
    wt=torch.tensor(weights(bandit),dtype=torch.float32)
    base=torch.tensor(logit(pb),dtype=torch.float32)
    def correction(x):
        return 0.5*torch.tanh(agent(x).squeeze(-1))
    def adjusted(x,p):
        agent.eval()
        with torch.no_grad():
            delta=torch.cat([correction(chunk.to(device)).cpu() for chunk in x.split(8192)]).numpy()
        return sigmoid(logit(p)+delta)
    def score(g,p): return brier_score_loss(g.home_win,p,sample_weight=weights(g))
    baseline=score(val,pv); best=float('inf'); best_state=None; stale=0; history=[]
    print(f'{baseline_name} validation Brier={baseline:.8f}',flush=True)
    for epoch in range(args.epochs):
        agent.train()
        for idx in np.array_split(rng.permutation(len(y)),max(1,int(np.ceil(len(y)/1024)))):
            pred=torch.sigmoid(base[idx].to(device)+correction(xb[idx].to(device)))
            loss=((pred-y[idx].to(device)).square()*wt[idx].to(device)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        s=score(val,adjusted(xv,pv)); history.append({'epoch':epoch+1,'residual_validation_brier':s,'m1_validation_brier':baseline})
        print(f'Epoch {epoch+1:02d}: validation Brier={s:.8f}',flush=True)
        if s<best-1e-8:
            best=s; best_state={k:v.detach().clone() for k,v in agent.state_dict().items()}; stale=0
        else: stale+=1
        if stale>=args.patience:
            print('Early stopping'); break
    agent.load_state_dict(best_state)
    raw=adjusted(xt,pt); accepted=best<baseline
    pr=raw if accepted else pt.copy()
    print(f'Best raw residual validation Brier={best:.8f}; accepted={accepted}')
    for name,p in [(baseline_name,pt),('M1-Residual raw',raw),('M1-Residual selected',pr)]:
        print(f'{name}: Brier={score(test,p):.6f}, log loss={log_loss(test.home_win,p,labels=[0,1],sample_weight=weights(test)):.6f}, accuracy={accuracy_score(test.home_win,p>=.5,sample_weight=weights(test)):.4f}')
    test['m1_probability']=pt; test['m1_residual_raw_probability']=raw; test['m1_residual_probability']=pr
    folder=Path(args.model_dir); folder.mkdir(parents=True,exist_ok=True)
    joblib.dump({'fallback':fallback,'models':models,'scaler':scaler,'features':FEATURES[2:]+['time_remaining','m1_logit'],'accepted':accepted,'baseline_name':baseline_name,'cutoff':str(cutoff),'validation_start':str(b),'test_start':str(c)},folder/'m1_and_scaler.joblib')
    torch.save({'state_dict':best_state,'max_logit_correction':0.5,'input_dim':xb.shape[1]},folder/'residual_network.pth')
    pd.DataFrame(history).to_csv(folder/'validation_history.csv',index=False)
    test.to_csv(args.output,index=False)
    print(f'Saved {args.output}; test games={test.game_id.nunique()}')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plot=test[['game_id','time_remaining','home_win']].copy()
    plot['minute']=(plot.time_remaining/60).astype(int)
    for name,prob in [('M1',pt),('Residual raw',raw),('Residual selected',pr)]:
        plot[name]=(plot.home_win-prob)**2
    cols=['M1','Residual raw','Residual selected']
    scores=plot.groupby(['minute','game_id'])[cols].mean().groupby('minute').mean()
    ax=scores.plot(figsize=(12,6)); ax.invert_xaxis(); ax.set(xlabel='Minutes remaining',ylabel='Brier score',title='Frozen M1 vs supervised residual learning'); ax.grid()
    plt.tight_layout(); graph=Path(args.output).with_suffix('.png'); plt.savefig(graph,dpi=200); plt.close()
    h=pd.DataFrame(history); ax=h.plot(x='epoch',y=['residual_validation_brier','m1_validation_brier']); ax.set_ylabel('Validation Brier score'); plt.tight_layout(); plt.savefig(folder/'validation_history.png',dpi=200); plt.close()
    print(f'Saved {graph}')

if __name__=='__main__': main()
