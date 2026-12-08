"""Paired game bootstrap and game-weighted reliability diagrams for V5."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',default='m1_rl_v5_results/predictions.csv')
    ap.add_argument('--output-dir',default='m1_v5_analysis')
    ap.add_argument('--bootstrap',type=int,default=10000)
    args=ap.parse_args()
    if args.bootstrap<100: ap.error('Use at least 100 replicates')
    out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True)
    cols={'M1':'m1_probability','V4-B':'rl_B_probability','V5 constant':'constant_probability','V5 time-dependent':'time_dependent_probability','V5 selected':'selected_probability'}
    d=pd.read_csv(args.input,usecols=['game_id','home_win']+list(cols.values()))
    if d.empty or d.isna().any().any() or not d.home_win.isin([0,1]).all() or not d[list(cols.values())].apply(lambda s:s.between(0,1).all()).all(): raise ValueError('Invalid predictions')
    if (d.groupby('game_id').home_win.nunique()>1).any(): raise ValueError('Inconsistent outcomes')
    losses=pd.DataFrame({name:(d.home_win-d[col])**2 for name,col in cols.items()}).groupby(d.game_id).mean()
    diffs=losses['M1'].to_numpy()[:,None]-losses.to_numpy(); n=len(losses)
    rng=np.random.default_rng(42); samples=[]
    for start in range(0,args.bootstrap,256):
        ix=rng.integers(0,n,size=(min(256,args.bootstrap-start),n)); samples.append(diffs[ix].mean(axis=1))
    boot=np.concatenate(samples); lo,hi=np.quantile(boot,[.025,.975],axis=0)
    result=pd.DataFrame({'model':losses.columns,'brier':losses.mean().to_numpy(),'improvement':diffs.mean(axis=0),'ci_low':lo,'ci_high':hi,'games':n})
    result.to_csv(out/'bootstrap.csv',index=False); print(result.to_string(index=False))
    fig,ax=plt.subplots(figsize=(9,5)); r=result.iloc[1:]; ax.errorbar(r.improvement,np.arange(len(r)),xerr=[r.improvement-r.ci_low,r.ci_high-r.improvement],fmt='o',capsize=4); ax.set_yticks(np.arange(len(r)),r.model); ax.axvline(0,linestyle='--'); ax.set_xlabel('M1 Brier minus model Brier (positive = improvement)'); ax.set_title('Paired game bootstrap: 95% percentile intervals'); fig.tight_layout(); fig.savefig(out/'bootstrap.png',dpi=300); plt.close(fig)
    w=1/d.groupby('game_id').game_id.transform('size'); rows=[]
    fig,ax=plt.subplots(figsize=(7,7)); ax.plot([0,1],[0,1],'--',label='Perfect calibration')
    for name in ['M1','V4-B','V5 constant','V5 time-dependent']:
        p=d[cols[name]]; bins=np.minimum((p*10).astype(int),9)
        g=pd.DataFrame({'bin':bins,'w':w,'wp':w*p,'wy':w*d.home_win}).groupby('bin').sum(); g['predicted']=g.wp/g.w; g['observed']=g.wy/g.w
        ax.plot(g.predicted,g.observed,marker='o',label=name)
        for i,r in g.iterrows(): rows.append({'model':name,'bin':i,'predicted':r.predicted,'observed':r.observed,'weight':r.w})
    ax.set(xlabel='Mean predicted probability',ylabel='Observed home win frequency',title='Game-weighted calibration',xlim=(0,1),ylim=(0,1)); ax.legend(); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(out/'calibration.png',dpi=300); plt.close(fig)
    pd.DataFrame(rows).to_csv(out/'calibration.csv',index=False)
    print('Saved analysis to',out)
if __name__=='__main__': main()
