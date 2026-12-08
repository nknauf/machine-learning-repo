import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input-dir',default='m4_macro_results')
    p.add_argument('--output-dir',default='m4_analysis')
    p.add_argument('--bootstrap',type=int,default=10000)
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args(); src=Path(a.input_dir); out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
    if a.bootstrap<100: p.error('Use at least 100 resamples')
    full=pd.read_csv(src/'predictions.csv'); cp=pd.read_csv(src/'checkpoints.csv')
    models=['M0','residual','rl']; pairs=[('M0','residual'),('M0','rl'),('rl','residual')]
    scopes={'full_game':full,'combined_checkpoints':cp,**{f'{t//60}_minutes':cp[cp.checkpoint_seconds==t] for t in (600,300,120)}}
    rng=np.random.default_rng(a.seed); results=[]; cal=[]; summaries=[]
    for scope,d in scopes.items():
        d=d.copy(); y=d.home_win.to_numpy(); n=d.game_id.nunique()
        if not n or not np.isin(y,[0,1]).all(): raise ValueError(f'Invalid outcomes in {scope}')
        if (d.groupby('game_id').home_win.nunique()>1).any(): raise ValueError('Inconsistent outcomes')
        weights=1/d.groupby('game_id').game_id.transform('size').to_numpy(); weights/=weights.sum()
        losses={}
        for m in models:
            v=d[m].to_numpy(dtype=float)
            if not np.isfinite(v).all() or ((v<0)|(v>1)).any(): raise ValueError(f'Invalid probabilities: {m}')
            q=np.clip(v,1e-7,1-1e-7)
            losses[m]=np.column_stack(((y-v)**2,-y*np.log(q)-(1-y)*np.log1p(-q)))
            bins=np.minimum((v*10).astype(int),9); ece=0
            for b in range(10):
                mask=bins==b; w=weights[mask]; mass=w.sum()
                if not mass: continue
                pred=np.average(v[mask],weights=w); obs=np.average(y[mask],weights=w); ece+=mass*abs(pred-obs)
                cal.append(dict(scope=scope,model=m,bin=b,mean_probability=pred,observed_rate=obs,weight=mass,snapshots=int(mask.sum())))
            summaries.append(dict(scope=scope,model=m,games=n,snapshots=len(d),brier=np.average(losses[m][:,0],weights=weights),log_loss=np.average(losses[m][:,1],weights=weights),accuracy=np.average((v>=.5)==y,weights=weights),ece=ece))
        # Positive differences favor the candidate. Average within each game first.
        diffs=np.column_stack([losses[base]-losses[cand] for base,cand in pairs])
        game=pd.DataFrame(diffs).groupby(d.game_id.to_numpy()).mean().to_numpy()
        draws=[]
        for start in range(0,a.bootstrap,128):
            ids=rng.integers(0,n,size=(min(128,a.bootstrap-start),n))
            draws.append(game[ids].mean(axis=1))
        draws=np.concatenate(draws); lo,hi=np.quantile(draws,[.025,.975],axis=0)
        for i,(base,cand) in enumerate(pairs):
            for j,metric in enumerate(['brier','log_loss']):
                k=2*i+j; point=game[:,k].mean()
                results.append(dict(scope=scope,baseline=base,candidate=cand,metric=metric,games=n,improvement=point,ci_low=lo[k],ci_high=hi[k],conclusion='improved' if lo[k]>0 else 'worse' if hi[k]<0 else 'inconclusive'))
    r=pd.DataFrame(results); c=pd.DataFrame(cal); s=pd.DataFrame(summaries)
    r.to_csv(out/'bootstrap.csv',index=False); c.to_csv(out/'calibration.csv',index=False); s.to_csv(out/'metrics.csv',index=False)
    for scope in scopes:
        fig,ax=plt.subplots(figsize=(6,6)); ax.plot([0,1],[0,1],'k--',label='Perfect calibration')
        for m in models:
            g=c[(c.scope==scope)&(c.model==m)]; ax.plot(g.mean_probability,g.observed_rate,'o-',label=m)
        ax.set(xlim=(0,1),ylim=(0,1),xlabel='Predicted home win probability',ylabel='Observed home win rate',title=scope.replace('_',' ').title()); ax.legend(); fig.tight_layout(); fig.savefig(out/f'calibration_{scope}.png',dpi=180); plt.close(fig)
    for metric in ['brier','log_loss']:
        g=r[r.metric==metric].reset_index(drop=True); y=np.arange(len(g)); fig,ax=plt.subplots(figsize=(10,9)); ax.errorbar(g.improvement,y,xerr=[np.maximum(0,g.improvement-g.ci_low),np.maximum(0,g.ci_high-g.improvement)],fmt='o',capsize=3); ax.axvline(0,color='black',ls='--'); ax.set_yticks(y,[f'{row.scope}: {row.candidate} vs {row.baseline}' for row in g.itertuples()]); ax.invert_yaxis(); ax.set_xlabel(f'{metric} improvement (positive is better), 95% paired bootstrap CI'); fig.tight_layout(); fig.savefig(out/f'bootstrap_{metric}.png',dpi=180); plt.close(fig)
    print(s.to_string(index=False)); print('\nPaired bootstrap results (positive favors candidate):'); print(r.to_string(index=False)); print('\nSaved',out)
if __name__=='__main__': main()
