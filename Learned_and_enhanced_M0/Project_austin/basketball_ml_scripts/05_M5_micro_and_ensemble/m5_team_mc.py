"""M5-V2: chronological team ratings, matchup Monte Carlo and frozen-model ensembles."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtri


def historical(pos, prior=300):
    """Same-season ratings before game date; no same-day outcomes."""
    pos=pos.copy(); pos['game_date']=pd.to_datetime(pos.game_date,utc=True).dt.normalize()
    keys=['season','game_date','team']
    frames=[]
    for side, prefix in [('offense_id','o'),('defense_id','d')]:
        f=pos.groupby(['season','game_date',side]).agg(n=('points','size'),p=('points','sum'),t=('duration','sum')).reset_index().rename(columns={side:'team','n':prefix+'n','p':prefix+'p','t':prefix+'t'})
        frames.append(f)
    daily=frames[0].merge(frames[1],on=keys,how='outer').fillna(0).sort_values(keys)
    cols=['on','op','ot','dn','dp','dt']
    daily[cols]=daily.groupby(['season','team'])[cols].cumsum()-daily[cols]
    train=pos[pos.season==2024]; mu=train.points.mean(); pace=train.duration.mean()
    if not np.isfinite(mu+pace) or min(mu,pace)<=0: raise ValueError('Missing 2024 training possessions')
    for s in ['o','d']:
        daily[s+'eff']=(daily[s+'p']+prior*mu)/(daily[s+'n']+prior)
        daily[s+'pace']=(daily[s+'t']+prior*pace)/(daily[s+'n']+prior)
    teams=pos.assign(home=np.where(pos.home_offense==1,pos.offense_id,pos.defense_id),away=np.where(pos.home_offense==1,pos.defense_id,pos.offense_id))[['game_id','season','game_date','home','away']].drop_duplicates()
    if teams.game_id.duplicated().any(): raise ValueError('Inconsistent game/team mapping')
    for side in ['home','away']:
        cols2=['oeff','deff','opace','dpace']; r=daily[keys+cols2].rename(columns={'team':side,**{c:side+'_'+c for c in cols2}})
        teams=teams.merge(r,on=['season','game_date',side],how='left',validate='many_to_one')
        for c in cols2: teams[side+'_'+c]=teams[side+'_'+c].fillna(mu if 'eff' in c else pace)
    return teams,mu,pace


def tilted(p,d,c,target,clock):
    # Newton fit of two moment constraints, with bounded updates for stability.
    x=np.column_stack([p,d/20]); goal=np.array([target,clock/20]); b=np.zeros(2); lc=np.log(c)
    for _ in range(30):
        z=lc+x@b; q=np.exp(z-z.max()); q/=q.sum(); mean=q@x; e=goal-mean
        if np.max(np.abs(e))<1e-7: break
        v=x-mean; cov=(v.T*q)@v+np.eye(2)*1e-8
        b=np.clip(b+np.clip(np.linalg.solve(cov,e),-.5,.5),-5,5)
    z=lc+x@b; q=np.exp(z-z.max()); q/=q.sum(); cdf=np.cumsum(q); cdf[-1]=1
    return cdf


def simulate(p,d,cdfs,times,margins,owners,n,seed):
    """Common random numbers; exact observed templates; symmetric OT."""
    rng=np.random.default_rng(seed); k=len(times); shape=(k,n)
    t=np.broadcast_to(np.asarray(times)[:,None],shape).copy(); m=np.broadcast_to(np.asarray(margins)[:,None],shape).copy()
    o=np.broadcast_to(np.asarray(owners)[:,None],shape).copy(); unknown=o==0; o[unknown]=rng.choice([-1,1],unknown.sum())
    for _ in range(10000):
        ix=np.where(t>0)
        if not len(ix[0]): break
        side=o[ix]; u=rng.random(len(side)); j=np.empty(len(side),int)
        for s,cdf in [(1,cdfs[0]),(-1,cdfs[1])]:
            mask=side==s; j[mask]=np.searchsorted(cdf,u[mask],side='right')
        fits=d[j]<=t[ix]; m[ix]+=side*p[j]*fits; t[ix]=np.where(fits,t[ix]-d[j],0); o[ix]=-side
    else: raise RuntimeError('Simulation did not terminate')
    return ((m>0)+.5*(m==0)).mean(axis=1)


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--possessions',default='possessions_v2.csv'); ap.add_argument('--predictions',default='m5_results/predictions.csv'); ap.add_argument('--templates',default='m5_possession_model_v2/empirical_templates.csv'); ap.add_argument('--output-dir',default='m5_team_results'); ap.add_argument('--simulations',type=int,default=2000); ap.add_argument('--bootstrap',type=int,default=10000); ap.add_argument('--prior',type=float,default=300); ap.add_argument('--seed',type=int,default=42); a=ap.parse_args()
    if min(a.simulations,a.bootstrap,a.prior)<=0: ap.error('Positive settings required')
    out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
    pos=pd.read_csv(a.possessions,usecols=['game_id','season','game_date','offense_id','defense_id','home_offense','points','duration']); ratings,mu,pace=historical(pos,a.prior); del pos
    d=pd.read_csv(a.predictions); d.game_date=pd.to_datetime(d.game_date,utc=True).dt.normalize(); d=d[d.split.isin(['development','validation','test'])].copy()
    d=d.merge(ratings,on=['game_id','game_date'],how='left',validate='many_to_one'); assert d.home.notna().all(), 'Missing team mapping'; assert not d.duplicated(['game_id','checkpoint_seconds']).any()
    temp=pd.read_csv(a.templates); p=temp.points.to_numpy(int); dur=temp.duration.to_numpy(int); c=temp['count'].to_numpy(float)
    meta=json.loads(Path(a.templates).with_name('metadata.json').read_text()); assert meta['training_season']==2024 and c.sum()==meta['training_possessions']
    assert (c>0).all() and (dur>=0).all() and (p>=0).all() and (dur>0).any()
    var=np.average((p-mu)**2,weights=c); possessions=2400/pace; sd=np.sqrt(possessions*var)
    models=['MC-B','MC-C','MC-D','MC-E','MC-F']; cache={}
    def cdf(e,t):
        key=(round(float(np.clip(e,.65,1.55)),2),round(float(np.clip(t,10,27)),1))
        if key not in cache: cache[key]=tilted(p,dur,c,*key)
        return cache[key]
    for name in models: d[name]=np.nan
    for i,(gid,g) in enumerate(d.groupby('game_id',sort=False)):
        r=g.iloc[0]; h=r.home_oeff; aw=r.away_oeff; hc=h*r.away_deff/mu; ac=aw*r.home_deff/mu
        ht=(r.home_opace+r.away_dpace)/2; at=(r.away_opace+r.home_dpace)/2
        # Heuristic pregame expected margin from normal approximation; no fitted test parameters.
        diff=ndtri(np.clip(r.pregame_home_prob,.01,.99))*sd/(possessions/2)
        configs=[(h,aw,pace,pace),(hc,ac,pace,pace),(hc,ac,ht,at),(mu+diff/2,mu-diff/2,pace,pace),(.5*hc+.5*(mu+diff/2),.5*ac+.5*(mu-diff/2),ht,at)]
        for name,(he,ae,hd,ad) in zip(models,configs):
            d.loc[g.index,name]=simulate(p,dur,[cdf(he,hd),cdf(ae,ad)],g.time_remaining.to_numpy(int),g.score_diff.to_numpy(int),g.possession_owner.to_numpy(int),a.simulations,a.seed+int(gid))
        if (i+1)%250==0: print('Games simulated:',i+1,flush=True)
    d.to_csv(out/'mc_predictions.csv',index=False)
    names=['M0','I','J','MC-A']+models; val=d[d.split=='validation']; w=1/val.groupby('game_id').game_id.transform('size').to_numpy(); y=val.home_win.to_numpy(); base=val.J.to_numpy(); mix={}
    for name in models:
        delta=val[name].to_numpy()-base; den=np.sum(w*delta**2); alpha=float(np.clip(np.sum(w*delta*(y-base))/den,0,1)) if den else 0.
        mix[name]=alpha
        for suffix,k in [('fixed',.5),('optimized',alpha)]:
            label=name+'_'+suffix; d[label]=(1-k)*d.J+k*d[name]; names.append(label)
    rows=[]; boots=[]; rng=np.random.default_rng(a.seed)
    for split in ['validation','test']:
        g=d[d.split==split]
        for scope,s in [('combined_checkpoints',g)]+[(str(t),g[g.checkpoint_seconds==t]) for t in [600,300,120]]:
            y=s.home_win.to_numpy()[:,None]; pp=s[names].to_numpy(); q=np.clip(pp,1e-7,1-1e-7)
            errors={'brier':(y-pp)**2,'log_loss':-y*np.log(q)-(1-y)*np.log1p(-q),'accuracy':(pp>=.5)==y}
            eg={k:pd.DataFrame(v,columns=names).assign(game_id=s.game_id.to_numpy()).groupby('game_id').mean() for k,v in errors.items()}
            for name in names: rows.append(dict(split=split,scope=scope,model=name,games=s.game_id.nunique(),snapshots=len(s),**{k:v[name].mean() for k,v in eg.items()}))
            if split=='test':
                for metric in ['brier','log_loss']:
                    v=eg[metric]; diff=v.J.to_numpy()[:,None]-v.to_numpy(); samples=[]
                    for j in range(0,a.bootstrap,32): samples.append(diff[rng.integers(len(v),size=(min(32,a.bootstrap-j),len(v)))].mean(1))
                    lo,hi=np.quantile(np.concatenate(samples),[.025,.975],axis=0)
                    for j,name in enumerate(names): boots.append(dict(scope=scope,baseline='J',model=name,metric=metric,improvement=diff[:,j].mean(),ci_low=lo[j],ci_high=hi[j]))
    r=pd.DataFrame(rows); r.to_csv(out/'comparison.csv',index=False); pd.DataFrame(boots).to_csv(out/'bootstrap.csv',index=False); d.to_csv(out/'predictions.csv',index=False)
    selected=r[(r.split=='validation')&(r.scope=='combined_checkpoints')].sort_values('brier').iloc[0].model
    (out/'ensemble_weights.json').write_text(json.dumps(dict(mc_weights=mix,selected=selected,simulations=a.simulations,prior=a.prior),indent=2)); print('Selected:',selected); print(r[(r.split=='test')&(r.scope=='combined_checkpoints')].to_string(index=False)); print('Saved',out)

if __name__=='__main__': main()
