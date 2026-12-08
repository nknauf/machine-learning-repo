"""Independent reconstruction of report M0 and restricted correction models."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FEATURES=['possession_owner','home_fouls','away_fouls','home_bonus','away_bonus','time_remaining']
A=np.linspace(-.5,.5,11)
def logit(p):
    p=np.clip(p,1e-6,1-1e-6); return np.log(p/(1-p))
def sigmoid(z): return 1/(1+np.exp(-np.clip(z,-30,30)))
def weights(d):
    w=1/d.groupby('game_id').game_id.transform('size').to_numpy(); return w/w.mean()
def macro(d):
    m=d.score_diff.to_numpy(); t=d.time_remaining.to_numpy()
    return np.column_stack([m,t/1200,m/(1+t/60)])
def state(d,p): return np.column_stack([d[FEATURES].to_numpy(),logit(p)])
def metrics(d,p):
    y=d.home_win.to_numpy(); w=weights(d); q=np.clip(p,1e-7,1-1e-7)
    return dict(brier=np.average((y-p)**2,weights=w),log_loss=np.average(-y*np.log(q)-(1-y)*np.log1p(-q),weights=w),accuracy=np.average((p>=.5)==y,weights=w))
def checkpoints(d,t,tolerance):
    # Last observed state at or before target in elapsed game time: remaining >= target.
    g=d[d.time_remaining.between(t,t+tolerance)].sort_values('time_remaining')
    return g.drop_duplicates('game_id').copy()
def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('csv'); ap.add_argument('--epochs',type=int,default=50); ap.add_argument('--patience',type=int,default=8); ap.add_argument('--lr',type=float,default=.0003); ap.add_argument('--seed',type=int,default=42); ap.add_argument('--output-dir',default='m4_macro_results'); ap.add_argument('--checkpoint-tolerance',type=int,default=60); ap.add_argument('--validation-start',default='2025-02-01'); args=ap.parse_args()
    if min(args.epochs,args.patience)<1 or args.lr<=0 or args.checkpoint_tolerance<0: ap.error('Invalid training settings')
    out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(args.csv,usecols=['game_id','game_date','score_diff','home_win']+FEATURES); d.game_date=pd.to_datetime(d.game_date,utc=True).dt.normalize()
    if d.isna().any().any() or not np.isfinite(d[['score_diff','home_win']+FEATURES]).all().all() or not d.home_win.isin([0,1]).all() or not d.time_remaining.between(1,2400).all(): raise ValueError('Invalid snapshots')
    if d.duplicated(['game_id','time_remaining']).any() or (d.groupby('game_id')[['game_date','home_win']].nunique()>1).any().any(): raise ValueError('Inconsistent or duplicate game snapshots')
    # July boundaries separate NCAA seasons for these data.
    dates=[pd.Timestamp(x,tz='UTC') for x in ['2023-07-01','2024-07-01',args.validation_start,'2025-07-01','2026-07-01']]
    if not all(a<b for a,b in zip(dates,dates[1:])): raise ValueError('Validation start must fall in 2025 season')
    tr,dev,val,te=[d[(d.game_date>=a)&(d.game_date<b)].copy() for a,b in zip(dates,dates[1:])]
    for name,g in zip(['M0 train','Correction train','Validation','Test'],[tr,dev,val,te]):
        if g.empty or g.home_win.nunique()!=2: raise ValueError('Invalid split: '+name)
        print(name,len(g),g.game_id.nunique(),g.game_date.min(),g.game_date.max(),flush=True)
    m0=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000)); m0.fit(macro(tr),tr.home_win,logisticregression__sample_weight=weights(tr))
    pb,pv,pt=[m0.predict_proba(macro(g))[:,1] for g in [dev,val,te]]
    scaler=StandardScaler().fit(state(dev,pb)); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); print('Device:',device)
    xb,xv,xt=[torch.tensor(scaler.transform(state(g,p)),dtype=torch.float32) for g,p in [(dev,pb),(val,pv),(te,pt)]]
    y=torch.tensor(dev.home_win.to_numpy(),dtype=torch.float32); w=torch.tensor(weights(dev),dtype=torch.float32); z=torch.tensor(logit(pb),dtype=torch.float32)
    baseline=metrics(val,pv)['brier']; print('M0 validation Brier:',baseline)
    te['M0']=pt; val['M0']=pv; history=[]; selected={}
    for kind in ['residual','rl']:
        torch.manual_seed(args.seed); rng=np.random.default_rng(args.seed)
        net=nn.Sequential(nn.Linear(7,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1 if kind=='residual' else 11)).to(device)
        if kind=='residual': nn.init.zeros_(net[-1].weight); nn.init.zeros_(net[-1].bias)
        opt=torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=.001)
        actions=torch.tensor(A,dtype=torch.float32,device=device)
        def predict(x,p):
            net.eval()
            with torch.no_grad():
                raw=torch.cat([net(c.to(device)).cpu() for c in x.split(8192)]).numpy()
            delta=.5*np.tanh(raw[:,0]) if kind=='residual' else A[raw.argmax(1)]
            return sigmoid(logit(p)+delta)
        best=float('inf'); stale=0
        for epoch in range(1,args.epochs+1):
            net.train(); losses=[]
            for idx in np.array_split(rng.permutation(len(y)),int(np.ceil(len(y)/1024))):
                yy=y[idx].to(device); zz=z[idx].to(device); ww=w[idx].to(device); raw=net(xb[idx].to(device))
                if kind=='residual': err=(torch.sigmoid(zz+.5*torch.tanh(raw[:,0]))-yy).square()
                else:
                    rewards=(yy-torch.sigmoid(zz)).square()[:,None]-(yy[:,None]-torch.sigmoid(zz[:,None]+actions)).square()
                    err=(raw-rewards).square().mean(1)
                loss=(ww*err).mean(); opt.zero_grad(); loss.backward(); opt.step(); losses.append(loss.item())
            s=metrics(val,predict(xv,pv))['brier']; history.append(dict(model=kind,epoch=epoch,validation_brier=s,training_objective=np.mean(losses)))
            print(f'{kind} epoch {epoch}: validation Brier={s:.8f}',flush=True)
            if s<best-1e-8: best=s; stale=0; saved={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
            else: stale+=1
            if stale>=args.patience: break
        net.load_state_dict(saved); accepted=best<baseline; selected[kind]=accepted
        for g,x,p in [(val,xv,pv),(te,xt,pt)]:
            g[kind+'_raw']=predict(x,p); g[kind]=g[kind+'_raw'] if accepted else p
        torch.save({'state_dict':saved,'accepted':accepted,'actions':A.tolist()},out/(kind+'.pth')); print(kind,'best validation',best,'accepted',accepted)
    joblib.dump(dict(m0=m0,scaler=scaler,features=FEATURES+['m0_logit'],selected=selected),out/'models.joblib')
    models=['M0','residual_raw','residual','rl_raw','rl']; rows=[]; cp=[]
    for split,g in [('validation',val),('test',te)]:
        subsets=[('full_game',g)]
        for t in [600,300,120]:
            c=checkpoints(g,t,args.checkpoint_tolerance); c['checkpoint_seconds']=t; subsets.append((str(t),c));
            if split=='test': cp.append(c)
        combined=pd.concat([c for name,c in subsets[1:]],ignore_index=True); subsets.append(('combined_checkpoints',combined))
        for scope,c in subsets:
            if c.empty: continue
            for model in models: rows.append(dict(split=split,scope=scope,model=model,games=c.game_id.nunique(),snapshots=len(c),**metrics(c,c[model].to_numpy())))
    results=pd.DataFrame(rows); results.to_csv(out/'comparison.csv',index=False); te.to_csv(out/'predictions.csv',index=False); pd.concat(cp).to_csv(out/'checkpoints.csv',index=False); h=pd.DataFrame(history); h.to_csv(out/'training_history.csv',index=False)
    print(results[(results.split=='test') & results.model.isin(['M0','residual','rl'])].to_string(index=False))
    for kind,g in h.groupby('model'): plt.plot(g.epoch,g.validation_brier,label=kind)
    plt.axhline(baseline,ls='--',label='M0'); plt.xlabel('Epoch'); plt.ylabel('Validation Brier'); plt.legend(); plt.tight_layout(); plt.savefig(out/'training.png',dpi=200); plt.close()
    p=te[['game_id','time_remaining','home_win']].copy(); p['minute']=p.time_remaining//60
    for model in ['M0','residual','rl']: p[model]=(te.home_win-te[model])**2
    ax=p.groupby(['minute','game_id'])[['M0','residual','rl']].mean().groupby('minute').mean().plot(); ax.invert_xaxis(); ax.set(xlabel='Minutes remaining',ylabel='Brier score'); plt.tight_layout(); plt.savefig(out/'game_time.png',dpi=200); plt.close()
    print('Saved',out)
if __name__=='__main__': main()
