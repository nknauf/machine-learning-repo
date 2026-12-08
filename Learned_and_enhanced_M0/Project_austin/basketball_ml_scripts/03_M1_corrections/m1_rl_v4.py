"""M1-RL V4 ablation: frozen original M1 or explicitly labeled reconstructed baseline.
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
ACTIONS = np.linspace(-0.5, 0.5, 11, dtype=np.float32)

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
    return np.column_stack([d[FEATURES+['time_remaining']].to_numpy(), logit(p)])

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv'); parser.add_argument('--epochs',type=int,default=30)
    parser.add_argument('--output',default='m1_rl_v4_results.csv')
    parser.add_argument('--lr',type=float,default=0.0003)
    parser.add_argument('--patience',type=int,default=8)
    parser.add_argument('--model-dir',default='m1_rl_v4_models')
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--original-predictions', help='CSV with game_id,time_remaining,m1_probability from frozen original M1')
    mode.add_argument('--reconstruct',action='store_true',help='Fit a simplified basic-feature M1, not the original model')
    parser.add_argument('--m1-cutoff',default='2025-01-02',help='Last date used to fit original M1 (inclusive); verify before use')
    parser.add_argument('--validation-start',default='2025-11-12')
    parser.add_argument('--test-start',default='2026-01-19')
    parser.add_argument('--penalty',type=float,default=0.01)
    args=parser.parse_args()
    if not np.isfinite(args.penalty) or args.penalty<0: parser.error('Penalty must be finite and nonnegative')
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
    if any(g.empty for g in (bandit,val,test)): raise ValueError('Empty RL, validation or test split')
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
    for name,g in [('Baseline period',train),('RL training',bandit),('Validation',val),('Test',test)]:
        print(f'{name}: {g.game_id.nunique()} games, {len(g)} snapshots, {g.game_date.min()} to {g.game_date.max()}',flush=True)
    folder=Path(args.model_dir); folder.mkdir(parents=True,exist_ok=True)
    joblib.dump({'fallback':fallback,'models':models,'baseline_name':baseline_name},folder/'baseline.joblib')
    configs=[('A',list(range(9)),0.),('B',list(range(2,9)),0.),
             ('C',list(range(9)),args.penalty),('D',list(range(2,9)),args.penalty),
             ('E',[7,8],args.penalty)]
    y=bandit.home_win.to_numpy(); w=weights(bandit)
    candidates=sigmoid(logit(pb)[:,None]+ACTIONS[None,:])
    base_rewards=(y[:,None]-pb[:,None])**2-(y[:,None]-candidates)**2
    wt=torch.tensor(w,dtype=torch.float32)
    vw,tw=weights(val),weights(test)
    baseline=brier_score_loss(val.home_win,pv,sample_weight=vw)
    print(f'Baseline validation Brier={baseline:.8f}')
    rows=[]; history=[]; best_overall=baseline; selected='M1'; selected_p=pt.copy()
    def metrics(p):
        return dict(test_brier=brier_score_loss(test.home_win,p,sample_weight=tw),test_log_loss=log_loss(test.home_win,p,labels=[0,1],sample_weight=tw),test_accuracy=accuracy_score(test.home_win,p>=.5,sample_weight=tw))
    rows.append(dict(experiment='M1',validation_brier=baseline,**metrics(pt)))
    test['m1_probability']=pt
    for name,cols,penalty in configs:
        print(f'\nExperiment {name}: penalty={penalty}',flush=True)
        rng=np.random.default_rng(42); torch.manual_seed(42)
        scaler=StandardScaler().fit(state(bandit,pb)[:,cols])
        def tensor(g,p): return torch.tensor(scaler.transform(state(g,p)[:,cols]),dtype=torch.float32)
        xb,xv,xt=[tensor(g,p) for g,p in ((bandit,pb),(val,pv),(test,pt))]
        agent=nn.Sequential(nn.Linear(len(cols),64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,len(ACTIONS)))
        opt=torch.optim.AdamW(agent.parameters(),lr=args.lr,weight_decay=.001)
        rewards=torch.tensor(base_rewards-penalty*ACTIONS[None,:]**2,dtype=torch.float32)
        def adjusted(x,p):
            agent.eval()
            with torch.no_grad(): action=torch.cat([agent(chunk).argmax(1) for chunk in x.split(8192)]).numpy()
            return sigmoid(logit(p)+ACTIONS[action]), ACTIONS[action]
        best=float('inf'); stale=0
        for epoch in range(args.epochs):
            agent.train()
            for idx in np.array_split(rng.permutation(len(y)),max(1,int(np.ceil(len(y)/1024)))):
                loss=((agent(xb[idx])-rewards[idx]).square().mean(1)*wt[idx]).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            pred,_=adjusted(xv,pv)
            score=brier_score_loss(val.home_win,pred,sample_weight=vw)
            history.append(dict(experiment=name,epoch=epoch+1,validation_brier=score))
            print(f'{name} epoch {epoch+1:02d}: validation Brier={score:.8f}',flush=True)
            if score<best-1e-8:
                best=score; best_state={k:v.detach().clone() for k,v in agent.state_dict().items()}; stale=0
            else: stale+=1
            if stale>=args.patience: break
        agent.load_state_dict(best_state)
        raw,actions=adjusted(xt,pt)
        test[f'rl_{name}_probability']=raw
        rows.append(dict(experiment=name,validation_brier=best,penalty=penalty,mean_abs_adjustment=np.average(abs(actions),weights=tw),**metrics(raw)))
        if best<best_overall: best_overall=best; selected=name; selected_p=raw.copy()
        joblib.dump({'scaler':scaler,'columns':cols},folder/f'{name}_scaler.joblib')
        torch.save({'state_dict':best_state,'actions':ACTIONS.tolist(),'input_dim':len(cols)},folder/f'{name}_agent.pth')
    test['m1_rl_probability']=selected_p
    summary=pd.DataFrame(rows)
    summary.to_csv(folder/'comparison.csv',index=False)
    pd.DataFrame(history).to_csv(folder/'validation_history.csv',index=False)
    test.to_csv(args.output,index=False)
    print(summary.to_string(index=False))
    print(f'Validation-selected model: {selected}; validation Brier={best_overall:.8f}')
    (folder/'selected.txt').write_text(selected+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plot=pd.DataFrame({'game_id':test.game_id,'minute':(test.time_remaining/60).astype(int)})
    for name,col in [('M1','m1_probability')]+[(n,f'rl_{n}_probability') for n,_,_ in configs]:
        plot[name]=(test.home_win-test[col])**2
    plot.groupby(['minute','game_id']).mean().groupby('minute').mean().plot(figsize=(12,6))
    plt.gca().invert_xaxis(); plt.xlabel('Minutes remaining'); plt.ylabel('Brier score'); plt.tight_layout()
    plt.savefig(Path(args.output).with_suffix('.png'),dpi=200); plt.close()
    print(f'Saved {args.output} and comparison graph')

if __name__=='__main__': main()
