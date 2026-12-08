"""Chronological M1+ and contextual-bandit probability correction.
Input: CSV of point-in-time snapshots; see --help and accompanying response.
"""
import argparse
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import brier_score_loss, log_loss, accuracy_score

FEATURES = ['score_diff','pregame_home_prob','possession_owner','home_fouls','away_fouls','home_bonus','away_bonus']
ACTIONS = np.array([-1., -.5, -.25, 0., .25, .5, 1.], dtype=np.float32)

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
    def fit(g, cols):
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        model.fit(g[cols], g.home_win, logisticregression__sample_weight=weights(g))
        return model
    global_cols = FEATURES + ['time_remaining']
    fallback = fit(d, global_cols)
    models = {k: fit(g, FEATURES) for k,g in d.groupby('bucket') if g.game_id.nunique() >= 200 and g.home_win.nunique()==2}
    def predict(g):
        p = fallback.predict_proba(g[global_cols])[:,1]
        for k, model in models.items():
            mask = g.bucket.to_numpy()==k
            if mask.any(): p[mask] = model.predict_proba(g.loc[mask, FEATURES])[:,1]
        return p
    return predict

def state(d,p):
    return np.column_stack([d[FEATURES+['time_remaining']].to_numpy(), logit(p)])

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv'); parser.add_argument('--epochs',type=int,default=30)
    parser.add_argument('--output',default='m1_rl_predictions.csv')
    args=parser.parse_args()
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
    # Entire dates and games stay together. M1 is frozen after first block.
    a,b,c=dates[int(n*.5)],dates[int(n*.7)],dates[int(n*.85)]
    train=d[d.game_date<a]; bandit=d[(d.game_date>=a)&(d.game_date<b)]; val=d[(d.game_date>=b)&(d.game_date<c)]; test=d[d.game_date>=c].copy()
    predict=fit_m1(train)
    pb,pv,pt=[predict(g) for g in (bandit,val,test)]
    scaler=StandardScaler().fit(state(bandit,pb))
    def tensor(g,p): return torch.tensor(scaler.transform(state(g,p)),dtype=torch.float32)
    xb,xv,xt=[tensor(g,p) for g,p in ((bandit,pb),(val,pv),(test,pt))]
    agent=nn.Sequential(nn.Linear(xb.shape[1],64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,len(ACTIONS)))
    opt=torch.optim.Adam(agent.parameters(),lr=.001)
    y=bandit.home_win.to_numpy(); w=weights(bandit); w=w/w.sum()
    def adjusted(x,p):
        with torch.no_grad(): action=agent(x).argmax(1).numpy()
        return sigmoid(logit(p)+ACTIONS[action])
    def score(g,p): return brier_score_loss(g.home_win,p,sample_weight=weights(g))
    best=score(val,pv); best_state=None
    for epoch in range(args.epochs):
        eps=max(.1,1-epoch/max(1,args.epochs-1))
        for _ in range(max(1,int(np.ceil(len(y)/256)))):
            idx=rng.choice(len(y),size=min(256,len(y)),replace=True,p=w)
            q=agent(xb[idx]); action=q.detach().argmax(1).numpy()
            explore=rng.random(len(idx))<eps; action[explore]=rng.integers(len(ACTIONS),size=explore.sum())
            p_new=sigmoid(logit(pb[idx])+ACTIONS[action]); reward=(y[idx]-pb[idx])**2-(y[idx]-p_new)**2
            chosen=q.gather(1,torch.tensor(action).long()[:,None]).squeeze(1)
            loss=nn.functional.mse_loss(chosen,torch.tensor(reward,dtype=torch.float32))
            opt.zero_grad(); loss.backward(); opt.step()
        s=score(val,adjusted(xv,pv)); print(f'Epoch {epoch+1:02d}: validation Brier={s:.6f}, epsilon={eps:.3f}')
        if s<best:
            best=s; best_state={k:v.detach().clone() for k,v in agent.state_dict().items()}
    if best_state is None:
        print('No validation improvement; retaining M1.'); pr=pt.copy()
    else:
        agent.load_state_dict(best_state); pr=adjusted(xt,pt)
    # Test data never updates either model.
    for name,p in [('M1+',pt),('M1-RL',pr)]:
        print(f'{name}: Brier={score(test,p):.6f}, log loss={log_loss(test.home_win,p,labels=[0,1],sample_weight=weights(test)):.6f}, accuracy={accuracy_score(test.home_win,p>=.5,sample_weight=weights(test)):.4f}')
    test['m1_probability']=pt; test['m1_rl_probability']=pr
    test.to_csv(args.output,index=False)
    print(f'Saved {args.output}; test games={test.game_id.nunique()}')

if __name__=='__main__': main()
