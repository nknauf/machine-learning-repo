"""Conservative possession extraction; ambiguous intervals are excluded and audited."""
import argparse, csv, json
from pathlib import Path
from collections import defaultdict, Counter
import pandas as pd
from prepare_m1_rl_data import load, snapshots, FIELDS

FIELDS_OUT='game_id season game_date period offense_id defense_id home_offense start_clock end_clock time_remaining duration points margin ending'.split()
def extract(g, events, year, audit):
    es=sorted({e.get('sourceId') or e['id']:e for e in events}.values(),key=lambda e:(int(e['period']),-int(e['secondsRemaining']),int(e.get('sourceId') or e['id'])))
    home,away=g['homeTeamId'],g['awayTeamId']; other={home:away,away:home}
    owner=None; start=0; sh=sa=h=a=0; period=0; pending=None; out=[]; technical=False
    neutral={'personalfoul','substitution','regulartimeout','shorttimeout','officialtvtimeout','deadballrebound','blockshot','notavailable'}
    def begin(team,t):
        nonlocal owner,start,sh,sa,pending
        owner=team; start=t; sh=h; sa=a; pending=None
    def discard(reason):
        nonlocal owner,pending
        if owner is not None: audit[reason]+=1
        owner=None; pending=None
    def finish(t,ending):
        nonlocal owner,pending
        if owner is not None:
            pts=h-sh if owner==home else a-sa; opp=a-sa if owner==home else h-sh
            if opp or not 0<=pts<=8 or not 0<=start-t<=1200:
                audit['excluded_invalid_interval']+=1
            else:
                out.append([g['id'],year,g['startDate'][:10],period,owner,other[owner],int(owner==home),start,t,start+(1200 if period==1 else 0),start-t,pts,(sh-sa)*(1 if owner==home else -1),ending]); audit['accepted']+=1
                audit['accepted_points']+=pts; audit['accepted_duration']+=start-t
                if start==t: audit['accepted_zero_duration']+=1
                if ending.startswith('free_throw'): audit['accepted_free_throw_end']+=1
        owner=None; pending=None
    for e in es:
        q,t,nh,na=map(int,(e['period'],e['secondsRemaining'],e['homeScore'],e['awayScore']))
        if q>2: break
        if q!=period:
            if pending and pending[1]: finish(pending[0],pending[2])
            discard('excluded_period_boundary'); period=q; technical=False
        team=e.get('teamId'); typ=str(e.get('playType','')).lower().replace(' ',''); shot=e.get('shotInfo') or {}; ft='freethrow' in typ or shot.get('range')=='free_throw'
        dh,da=nh-h,na-a; scoring=home if dh>0 and da==0 else away if da>0 and dh==0 else None
        if typ=='technicalfoul':
            discard('excluded_technical'); technical=True; h,a=nh,na; continue
        if technical:
            if ft or typ in neutral: h,a=nh,na; continue
            technical=False
        if pending:
            pt,made,ending=pending
            # Same-clock attempts by the same offense may be a multi-shot trip or and-one.
            if not (ft and team==owner and t==pt) and typ not in neutral:
                if made:
                    if typ=='offensiverebound' and team==owner:
                        discard('excluded_conflicting_rebound')
                    else:
                        prev=owner; finish(pt,ending); begin(other[prev],pt)
                else: pending=None
        if typ=='jumpball': discard('excluded_ambiguous'); h,a=nh,na; continue
        if scoring is not None and owner is not None and scoring!=owner:
            discard('excluded_opponent_scoring')
        if ft:
            audit['free_throw_events']+=1
            if owner!=team or team not in other:
                discard('excluded_unknown_free_throw'); h,a=nh,na; continue
            made=shot.get('made'); delta=dh if team==home else da
            if made is None: made=delta==1
            if delta!=int(bool(made)) or (da if team==home else dh)!=0:
                discard('excluded_free_throw_score_conflict'); h,a=nh,na; continue
            h,a=nh,na; pending=(t,bool(made),'free_throw_made'); continue
        h,a=nh,na
        if typ in ('endperiod','endgame'):
            discard('excluded_censored'); continue
        if team not in other: continue
        if typ in ('defensiverebound','steal'):
            if owner==other[team]: finish(t,typ)
            elif owner==team: continue
            begin(team,t)
        elif typ in ('lostballturnover','foulturnover','offensivecharge'):
            if owner==team: finish(t,'turnover')
            elif owner is not None: audit['excluded_conflicting_turnover']+=1
            begin(other[team],t)
        elif scoring==team:
            if owner==team: pending=(t,True,'made_field_goal')
            else: audit['excluded_unknown_scoring']+=1; begin(other[team],t)
        elif typ=='offensiverebound' and owner!=team:
            discard('excluded_conflicting_rebound'); begin(team,t)
    if pending and pending[1]: finish(pending[0],pending[2])
    discard('excluded_censored')
    audit['regulation_points']+=sum(g['homePeriodPoints'][:2])+sum(g['awayPeriodPoints'][:2])
    audit['regulation_seconds']+=2400
    return out

def main():
    p=argparse.ArgumentParser(); p.add_argument('--input',default='basketball_data'); p.add_argument('--snapshots',default='game_snapshots_clean.csv'); p.add_argument('--output',default='possessions_v2.csv'); a=p.parse_args(); root=Path(a.input)
    base=pd.read_csv(a.snapshots); audit=Counter(); summary=[]
    with open(a.output,'w',newline='') as f:
        w=csv.writer(f); w.writerow(FIELDS_OUT)
        for year in (2024,2025,2026):
            games={g['id']:g for g in load(root/f'games_{year}.json.gz')}; sub=base[base.game_id.isin(games)]; wanted=set(sub.game_id); batches=defaultdict(list); counts=Counter()
            for folder in ('plays_date','plays_game'):
                for path in sorted((root/'raw'/str(year)/folder).glob('*.json.gz')):
                    group=defaultdict(list)
                    for e in load(path):
                        if e.get('gameId') in wanted: group[e['gameId']].append({k:e.get(k) for k in ('sourceId','id','period','secondsRemaining','homeScore','awayScore','playType','teamId','shootingPlay','shotInfo')})
                    for gid,ev in group.items(): batches[gid].append((folder,ev))
            for gid,b in sub.groupby('game_id',sort=False):
                valid=[]
                for folder,ev in batches.get(gid,[]):
                    rows=snapshots(games[gid],ev,float(b.pregame_home_prob.iloc[0]))
                    if rows: valid.append((len(rows),folder=='plays_game',rows,ev))
                if not valid: raise ValueError(f'No valid events: {gid}')
                _,_,rows,ev=max(valid,key=lambda x:x[:2]); ref=pd.DataFrame(rows,columns=FIELDS).drop_duplicates('time_remaining',keep='last').set_index('time_remaining'); bb=b.set_index('time_remaining')
                cols=['score_diff','possession_owner','home_fouls','away_fouls','home_bonus','away_bonus']
                if set(ref.index)!=set(bb.index) or not (ref.loc[bb.index,cols].to_numpy()==bb[cols].to_numpy()).all(): raise ValueError(f'Snapshot mismatch {gid}')
                rr=extract(games[gid],ev,year,counts); w.writerows(rr); counts['games_processed']+=1; counts['games_with_possessions']+=bool(rr)
            summary.append({'season':year,**counts}); audit.update(counts); print(year,dict(counts),flush=True)
    Path(a.output).with_suffix('.audit.json').write_text(json.dumps({'seasons':summary,'total':dict(audit)},indent=2)); print('Saved',a.output)
if __name__=='__main__': main()
