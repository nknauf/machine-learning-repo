"""M4 V4: feature selection and regularized residual ablations. Requires original m4_macro_residual.py."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import joblib
from prepare_m4_v3_data import GROUPS
from m4_macro_residual import FEATURES, macro, state, logit, sigmoid, weights, metrics, checkpoints, make_pipeline, StandardScaler, LogisticRegression, plt


def enhanced(d):
    m=d.score_diff.to_numpy(dtype=float); t=d.time_remaining.to_numpy(dtype=float)/2400
    p=logit(d.pregame_home_prob.to_numpy())
    return np.column_stack([macro(d),m**3,t**2,m/np.sqrt(1+2400*t),p,p*t])


def expanded(d):
    return np.column_stack([enhanced(d),d[sum(GROUPS.values(),[])].to_numpy()])

def inputs(d,p,extra):
    a=state(d,p); prior=logit(d.pregame_home_prob.to_numpy()); t=d.time_remaining.to_numpy()/2400
    cols={'prior':prior,'weighted_prior':prior*t,'margin':d.score_diff.to_numpy()}
    return np.column_stack([a]+[cols[k] if k in cols else d[k].to_numpy() for k in extra])


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('csv'); ap.add_argument('--epochs',type=int,default=50); ap.add_argument('--patience',type=int,default=8); ap.add_argument('--lr',type=float,default=.0003); ap.add_argument('--seed',type=int,default=42); ap.add_argument('--bootstrap',type=int,default=10000); ap.add_argument('--output-dir',default='m4_v4_results'); a=ap.parse_args()
    if min(a.epochs,a.patience,a.bootstrap)<1 or a.lr<=0: ap.error('Invalid settings')
    out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
    cols=['game_id','game_date','score_diff','home_win','pregame_home_prob']+FEATURES+sum(GROUPS.values(),[])
    d=pd.read_csv(a.csv,usecols=cols); d.game_date=pd.to_datetime(d.game_date,utc=True).dt.normalize()
    if d.isna().any().any() or not np.isfinite(d.drop(columns=['game_date'])).all().all() or not d.home_win.isin([0,1]).all() or not d.pregame_home_prob.between(0,1).all() or not d.time_remaining.between(1,2400).all(): raise ValueError('Invalid data')
    if d.duplicated(['game_id','time_remaining']).any() or (d.groupby('game_id')[['game_date','home_win']].nunique()>1).any().any(): raise ValueError('Inconsistent snapshots')
    dates=pd.to_datetime(['2023-07-01','2024-07-01','2025-02-01','2025-07-01','2026-07-01'],utc=True)
    tr,dev,val,te=[d[(d.game_date>=x)&(d.game_date<y)].copy() for x,y in zip(dates,dates[1:])]
    for name,g in zip(['M0 train','Correction train','Validation','Test'],[tr,dev,val,te]):
        if g.empty or g.home_win.nunique()!=2: raise ValueError('Invalid split '+name)
        print(name,len(g),g.game_id.nunique(),flush=True)
    del d
    bases={}; probs={}
    for name,fn in [('M0',macro),('I',enhanced)]:
        model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000)); model.fit(fn(tr),tr.home_win,logisticregression__sample_weight=weights(tr)); bases[name]=model
        probs[name]=[model.predict_proba(fn(g))[:,1] for g in [dev,val,te]]
        val[name]=probs[name][1]; te[name]=probs[name][2]
    joblib.dump(bases,out/'baselines.joblib')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); print('Device:',device)
    y=torch.tensor(dev.home_win.to_numpy(),dtype=torch.float32); w=torch.tensor(weights(dev),dtype=torch.float32)
    pace,eff,shoot,ball,rolling,historical=GROUPS.values()
    all_extra=pace+ball+rolling
    configs=[('J',[],[64,32],.5,0),
             ('V4-B',pace+ball,[64,32],.5,0),
             ('V4-C',pace+rolling,[64,32],.5,0),
             ('V4-D',ball+rolling,[64,32],.5,0),
             ('V4-E',all_extra,[64,32],.5,0),
             ('V4-F',all_extra,[32,16],.5,0),
             ('V4-G',all_extra,[16,8],.5,0),
             ('V4-H',all_extra,[64,32],.5,.01),
             ('V4-I',all_extra,[64,32],.25,0),
             ('V4-J',all_extra,[64,32],.1,0),
             ('V4-K',all_extra,[32,16],.25,.01),
             ('V4-L',all_extra,[],.5,0)]
    history=[]; names=['M0','I']; vw=weights(val); vy=val.home_win.to_numpy()
    for name,extra,hidden,limit,penalty in configs:
        base='I'; gated=False
        torch.manual_seed(a.seed); rng=np.random.default_rng(a.seed)
        pb,pv,pt=probs[base]; scaler=StandardScaler().fit(inputs(dev,pb,extra))
        xb,xv,xt=[torch.tensor(scaler.transform(inputs(g,p,extra)),dtype=torch.float32) for g,p in zip([dev,val,te],[pb,pv,pt])]
        z=torch.tensor(logit(pb),dtype=torch.float32); times=[torch.tensor(g.time_remaining.to_numpy()/2400,dtype=torch.float32) for g in [dev,val,te]]
        layers=[]; n=xb.shape[1]
        for h in hidden: layers.extend([nn.Linear(n,h),nn.ReLU()]); n=h
        layers.append(nn.Linear(n,3 if gated else 1)); net=nn.Sequential(*layers).to(device); nn.init.zeros_(net[-1].weight); nn.init.zeros_(net[-1].bias)
        opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.001)
        def correction(x,t):
            raw=net(x)
            if gated:
                # Smooth early/mid/late gates, sum to one.
                late=torch.sigmoid((.125-t)*40); early=torch.sigmoid((t-.5)*20); mid=(1-late)*(1-early); early=early*(1-late)
                return .5*(torch.tanh(raw)*torch.stack([late,mid,early],dim=1)).sum(1)
            return limit*torch.tanh(raw[:,0])
        def predict(x,p,t):
            net.eval()
            with torch.no_grad(): delta=torch.cat([correction(xx.to(device),tt.to(device)).cpu() for xx,tt in zip(x.split(8192),t.split(8192))]).numpy()
            return sigmoid(logit(p)+delta)
        baseline=np.average((vy-pv)**2,weights=vw); best=baseline; stale=0; best_epoch=0; saved={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
        history.append(dict(model=name,epoch=0,validation_brier=baseline))
        for epoch in range(1,a.epochs+1):
            net.train()
            for idx in np.array_split(rng.permutation(len(y)),int(np.ceil(len(y)/1024))):
                delta=correction(xb[idx].to(device),times[0][idx].to(device))
                pred=torch.sigmoid(z[idx].to(device)+delta)
                loss=(w[idx].to(device)*((pred-y[idx].to(device)).square()+penalty*delta.square())).mean(); opt.zero_grad(); loss.backward(); opt.step()
            score=np.average((vy-predict(xv,pv,times[1]))**2,weights=vw); history.append(dict(model=name,epoch=epoch,validation_brier=score)); print(f'{name} epoch {epoch}: validation Brier={score:.8f}',flush=True)
            if score<best-1e-8: best=score; stale=0; best_epoch=epoch; saved={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
            else: stale+=1
            if stale>=a.patience: break
        net.load_state_dict(saved); val[name]=predict(xv,pv,times[1]) if best_epoch else pv; te[name]=predict(xt,pt,times[2]) if best_epoch else pt
        torch.save(dict(state_dict=saved,base=base,extra=extra,hidden=hidden,gated=gated,best_epoch=best_epoch,limit=limit,penalty=penalty),out/f'{name}.pth'); joblib.dump(scaler,out/f'{name}_scaler.joblib'); names.append(name); print(name,'best epoch',best_epoch,'validation',best,flush=True)
    selected=min(names,key=lambda n:metrics(val,val[n].to_numpy())['brier']); (out/'selected.txt').write_text(selected+'\n'); print('Validation-selected:',selected)
    rows=[]; boot=[]; cal=[]; rng=np.random.default_rng(a.seed); testcp=[]
    for split,g in [('validation',val),('test',te)]:
        cp=[]
        for t in [600,300,120]:
            c=checkpoints(g,t,60); c['checkpoint_seconds']=t; cp.append(c)
        scopes=[('full_game',g)]+[(str(t),c) for t,c in zip([600,300,120],cp)]+[('combined_checkpoints',pd.concat(cp))]
        for scope,c in scopes:
            if c.empty: continue
            for n in names: rows.append(dict(split=split,scope=scope,model=n,games=c.game_id.nunique(),snapshots=len(c),**metrics(c,c[n].to_numpy())))
            if split!='test': continue
            yy=c.home_win.to_numpy(); ww=weights(c)
            for n in names:
                pp=c[n].to_numpy(); bins=np.minimum((pp*10).astype(int),9)
                for b in range(10):
                    mask=bins==b
                    if mask.any(): cal.append(dict(scope=scope,model=n,bin=b,count=mask.sum(),mean_probability=np.average(pp[mask],weights=ww[mask]),observed=np.average(yy[mask],weights=ww[mask])))
            for metric in ['brier','log_loss']:
                def err(n):
                    p=np.clip(c[n].to_numpy(),1e-7,1-1e-7)
                    return (yy-c[n].to_numpy())**2 if metric=='brier' else -yy*np.log(p)-(1-yy)*np.log1p(-p)
                errors=pd.DataFrame({n:err(n) for n in names}); errors['game_id']=c.game_id.to_numpy(); eg=errors.groupby('game_id').mean()
                diff=np.concatenate([eg[ref].to_numpy()[:,None]-eg[names].to_numpy() for ref in ['M0','I','J']],axis=1); samples=[]
                for start in range(0,a.bootstrap,64):
                    idx=rng.integers(len(eg),size=(min(64,a.bootstrap-start),len(eg))); samples.append(diff[idx].mean(1))
                lo,hi=np.quantile(np.concatenate(samples),[.025,.975],axis=0)
                for j,ref in enumerate(['M0','I','J']):
                    for i,n in enumerate(names):
                        k=j*len(names)+i; boot.append(dict(scope=scope,baseline=ref,model=n,metric=metric,improvement=diff[:,k].mean(),ci_low=lo[k],ci_high=hi[k]))
        if split=='test': testcp=cp
    results=pd.DataFrame(rows); results.to_csv(out/'comparison.csv',index=False); pd.DataFrame(boot).to_csv(out/'bootstrap.csv',index=False); calibration=pd.DataFrame(cal); calibration.to_csv(out/'calibration.csv',index=False); te.to_csv(out/'predictions.csv',index=False); pd.concat(testcp).to_csv(out/'checkpoints.csv',index=False)
    h=pd.DataFrame(history); h.to_csv(out/'training_history.csv',index=False)
    for n,g in h.groupby('model'): plt.plot(g.epoch,g.validation_brier,label=n)
    plt.axhline(metrics(val,val.I.to_numpy())['brier'],ls='--',label='V2-I'); plt.legend(ncol=2); plt.xlabel('Epoch'); plt.ylabel('Validation Brier'); plt.tight_layout(); plt.savefig(out/'training.png',dpi=180); plt.close()
    for n,g in calibration[(calibration.scope=='full_game') & calibration.model.isin(['M0','I','J',selected])].groupby('model'): plt.plot(g.mean_probability,g.observed,'o-',label=n)
    plt.plot([0,1],[0,1],'--'); plt.xlabel('Predicted probability'); plt.ylabel('Observed frequency'); plt.legend(); plt.tight_layout(); plt.savefig(out/'calibration.png',dpi=180); plt.close()
    print(results[(results.split=='test') & results.scope.isin(['full_game','combined_checkpoints'])].to_string(index=False)); print('Saved',out)

if __name__=='__main__': main()
