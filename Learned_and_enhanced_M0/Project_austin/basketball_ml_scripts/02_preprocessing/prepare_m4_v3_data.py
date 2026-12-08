"""Reproduce original event selection and enrich existing snapshots without future events."""
import argparse
from collections import defaultdict, Counter, deque
from pathlib import Path
import numpy as np
import pandas as pd
from prepare_m1_rl_data import load, snapshots, FIELDS

GROUPS={'pace':['pace','remaining_possessions'], 'efficiency':['home_ppp','away_ppp'], 'shooting':['home_fg','away_fg','home_ft','away_ft','home_three','away_three'], 'control':['home_turnovers','away_turnovers','home_orb','away_orb'], 'rolling':['margin_120','margin_300'], 'historical':['home_rating','away_rating','home_allowed','away_allowed']}

def enrich(g,events):
    es=sorted({e.get('sourceId') or e['id']:e for e in events}.values(),key=lambda e:(int(e['period']),-int(e['secondsRemaining']),int(e.get('sourceId') or e['id'])))
    c=[Counter(),Counter()]; rows={}; history=deque([(0,0)]); h=a=0
    for e in es:
        q,t=int(e['period']),int(e['secondsRemaining'])
        if q>2: break
        elapsed=(q-1)*1200+1200-t; remaining=2400-elapsed
        h,a=int(e['homeScore']),int(e['awayScore']); margin=h-a
        typ=str(e.get('playType','')).lower().replace(' ',''); side=0 if e.get('teamId')==g['homeTeamId'] else 1 if e.get('teamId')==g['awayTeamId'] else None
        if side is not None:
            s=c[side]; shot=e.get('shotInfo') or {}; ft='freethrow' in typ; three=e.get('scoreValue')==3 or 'three' in typ or 'three' in str(shot.get('range','')).lower()
            if e.get('shootingPlay') or ft:
                made=bool(shot.get('made')) if shot.get('made') is not None else bool(e.get('scoringPlay'))
                k='ft' if ft else 'fg'; s[k+'a']+=1; s[k+'m']+=made
                if three and not ft: s['3a']+=1; s['3m']+=made
            if typ in ('lostballturnover','foulturnover','offensivecharge'): s['to']+=1
            if typ=='offensiverebound': s['orb']+=1
        history.append((elapsed,margin))
        while len(history)>1 and history[1][0]<=elapsed-300: history.popleft()
        def old(window): return next((m for tt,m in reversed(history) if tt<=elapsed-window),0)
        poss=[max(0,s['fga']+.44*s['fta']-s['orb']+s['to']) for s in c]; pace=(sum(poss)/2+70*5/40)/(elapsed/60+5)*40
        r={'pace':pace,'remaining_possessions':pace*remaining/2400,'margin_120':margin-old(120),'margin_300':margin-old(300)}
        for label,s,p,pts in zip(['home','away'],c,poss,[h,a]):
            r.update({label+'_ppp':(pts+10)/(p+10),label+'_fg':(s['fgm']+4.5)/(s['fga']+10),label+'_ft':(s['ftm']+7)/(s['fta']+10),label+'_three':(s['3m']+3.3)/(s['3a']+10),label+'_turnovers':s['to']/(p+10),label+'_orb':s['orb']/(s['fga']-s['fgm']+10)})
        if remaining>0: rows[remaining]=r
    return rows

def main():
    p=argparse.ArgumentParser(); p.add_argument('--input',default='basketball_data'); p.add_argument('--snapshots',default='game_snapshots_clean.csv'); p.add_argument('--output',default='game_snapshots_v3.csv'); a=p.parse_args(); root=Path(a.input)
    base=pd.read_csv(a.snapshots); assert not base.duplicated(['game_id','time_remaining']).any(); parts=[]
    for year in [2024,2025,2026]:
        games={g['id']:g for g in load(root/f'games_{year}.json.gz')}; subset=base[base.game_id.isin(games)]; wanted=set(subset.game_id); batches=defaultdict(list)
        # Historical scoring ratings: only earlier calendar dates, including games outside snapshot cohort.
        totals=defaultdict(lambda:[0,0,0]); ratings={}; days=defaultdict(list)
        for g in games.values():
            if g.get('status')=='final' and g.get('homePoints') is not None and g.get('awayPoints') is not None: days[g['startDate'][:10]].append(g)
        for day,gg in sorted(days.items()):
            for g in gg:
                h,v=[totals[g[k]] for k in ['homeTeamId','awayTeamId']]; ratings[g['id']]=dict(zip(GROUPS['historical'],[(h[0]+350)/(h[2]+5),(v[0]+350)/(v[2]+5),(h[1]+350)/(h[2]+5),(v[1]+350)/(v[2]+5)]))
            for g in gg:
                for k,x,y in [('homeTeamId','homePoints','awayPoints'),('awayTeamId','awayPoints','homePoints')]:
                    s=totals[g[k]]; s[0]+=g[x]; s[1]+=g[y]; s[2]+=1
        for folder in ['plays_date','plays_game']:
            for path in sorted((root/'raw'/str(year)/folder).glob('*.json.gz')):
                group=defaultdict(list)
                for e in load(path):
                    if e.get('gameId') in wanted: group[e['gameId']].append({k:e.get(k) for k in ['sourceId','id','period','secondsRemaining','homeScore','awayScore','playType','teamId','shootingPlay','scoringPlay','scoreValue','shotInfo']})
                for gid,ev in group.items(): batches[gid].append((folder,ev))
        for gid,b in subset.groupby('game_id',sort=False):
            candidates=[]
            for folder,ev in batches.get(gid,[]):
                rows=snapshots(games[gid],ev,float(b.pregame_home_prob.iloc[0]))
                if rows: candidates.append((len(rows),folder=='plays_game',rows,ev))
            if not candidates: raise ValueError(f'No valid events for {gid}')
            _,_,rows,ev=max(candidates,key=lambda x:x[:2]); ref=pd.DataFrame(rows,columns=FIELDS).drop_duplicates('time_remaining',keep='last').set_index('time_remaining'); bb=b.set_index('time_remaining')
            if set(ref.index)!=set(bb.index) or not np.allclose(ref.loc[bb.index,['score_diff','possession_owner','home_fouls','away_fouls','home_bonus','away_bonus']],bb[['score_diff','possession_owner','home_fouls','away_fouls','home_bonus','away_bonus']]): raise ValueError(f'Snapshot mismatch {gid}')
            extra=pd.DataFrame.from_dict(enrich(games[gid],ev),orient='index'); extra.index.name='time_remaining'; joined=bb.join(extra); 
            for k,v in ratings[gid].items(): joined[k]=v
            parts.append(joined.reset_index())
        print(year,len(subset),subset.game_id.nunique(),flush=True)
        del batches
    result=pd.concat(parts,ignore_index=True); assert len(result)==len(base) and not result.isna().any().any(); result.to_csv(a.output,index=False); print('Saved',a.output,len(result))
if __name__=='__main__': main()
