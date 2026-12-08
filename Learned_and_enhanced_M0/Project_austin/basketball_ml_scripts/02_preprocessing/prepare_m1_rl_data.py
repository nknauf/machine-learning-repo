import argparse, csv, gzip, json, statistics
from pathlib import Path
from collections import defaultdict, Counter

def load(p):
    with gzip.open(p,'rt') as f: x=json.load(f)
    return x['data'] if isinstance(x,dict) else x

def implied(x):
    x=float(x)
    if abs(x)<100: raise ValueError('invalid moneyline')
    return -x/(-x+100) if x<0 else 100/(x+100)

def prior(g):
    ps=[]
    for l in g.get('lines',[]):
        try:
            h,a=implied(l['homeMoneyline']),implied(l['awayMoneyline'])
            ps.append(h/(h+a))
        except (KeyError,TypeError,ValueError): pass
    return statistics.median(ps) if ps else None

FIELDS='game_id game_date time_remaining score_diff pregame_home_prob possession_owner home_fouls away_fouls home_bonus away_bonus home_win'.split()

def snapshots(g, events, p):
    unique={}
    for e in events:
        k=e.get('sourceId') or e.get('id')
        if k is None: return None
        if k in unique and any(e.get(f)!=unique[k].get(f) for f in ('period','secondsRemaining','homeScore','awayScore','playType','teamId')): return None
        unique[k]=e
    try:
        es=sorted(unique.values(),key=lambda e:(int(e['period']),-int(e['secondsRemaining']),int(e.get('sourceId') or e['id'])))
        hp,ap=g['homePeriodPoints'],g['awayPeriodPoints']
        if len(hp)<2 or len(ap)<2 or sum(hp)!=g['homePoints'] or sum(ap)!=g['awayPoints']: return None
        h=a=hf=af=owner=period=0
        ends={}; rows={}
        for e in es:
            q,t,nh,na=map(int,(e['period'],e['secondsRemaining'],e['homeScore'],e['awayScore']))
            if q<1 or not 0<=t<=(1200 if q<=2 else 300) or nh<h or na<a: return None
            if q!=period:
                owner=0
                if q<=2: hf=af=0
                period=q
            side=1 if e.get('teamId')==g['homeTeamId'] else -1 if e.get('teamId')==g['awayTeamId'] else 0
            typ=str(e.get('playType','')).lower().replace(' ','')
            if typ in ('personalfoul','technicalfoul','offensivecharge'):
                if side==1: hf+=1
                elif side==-1: af+=1
                else: return None
                owner=0
            elif typ in ('offensiverebound','defensiverebound','steal'): owner=side
            elif typ in ('lostballturnover','foulturnover'): owner=-side
            elif typ in ('jumpball','deadballrebound','endperiod','endgame'): owner=0
            elif e.get('shootingPlay'):
                # During shot/free-throw sequences control is uncertain.
                owner=0
            elif typ not in ('substitution','regulartimeout','shorttimeout','officialtvtimeout','blockshot'): owner=0
            h,a=nh,na; ends[q]=(h,a)
            if q<=2:
                remaining=t+(1200 if q==1 else 0)
                if remaining>0:
                    rows[(q,t)]=[g['id'],g['startDate'][:10],remaining,h-a,p,owner,hf,af,int(af>=7),int(hf>=7),int(g['homeWinner'])]
        if ends.get(1)!=(hp[0],ap[0]) or ends.get(2)!=(sum(hp[:2]),sum(ap[:2])) or (h,a)!=(g['homePoints'],g['awayPoints']): return None
        return list(rows.values())
    except (KeyError,TypeError,ValueError): return None

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--input',type=Path,required=True); parser.add_argument('--output',type=Path,required=True); parser.add_argument('--seasons',nargs='+',type=int,default=[2024,2025,2026]); args=parser.parse_args()
    with args.output.open('w',newline='') as f:
        w=csv.writer(f); w.writerow(FIELDS)
        for year in args.seasons:
            root=args.input; counts=Counter(); games={g['id']:g for g in load(root/f'games_{year}.json.gz') if g.get('status')=='final' and isinstance(g.get('homeWinner'),bool) and g.get('homeConferenceId') is not None and g.get('awayConferenceId') is not None}
            priors={g['gameId']:prior(g) for g in load(root/f'lines_{year}.json.gz')}
            with (root/f'coverage_{year}.csv').open() as cf:
                eligible={int(r['game_id']) for r in csv.DictReader(cf) if not r['issues'].strip() and r['box_score_teams']=='2'}
            batches=defaultdict(list)
            for folder in ('plays_date','plays_game'):
                for path in sorted((root/'raw'/str(year)/folder).glob('*.json.gz')):
                    grouped=defaultdict(list)
                    for e in load(path):
                        gid=e.get('gameId')
                        if gid in games and gid in eligible and priors.get(gid) is not None:
                            # Keep only fields needed, to limit memory usage.
                            grouped[gid].append({k:e.get(k) for k in ('sourceId','id','period','secondsRemaining','homeScore','awayScore','playType','teamId','shootingPlay')})
                    for gid,ev in grouped.items():
                        # Store compact candidate sequences, not merged daily/repair events.
                        batches[gid].append((folder,ev))
            for gid,candidates in batches.items():
                valid=[]
                for folder,ev in candidates:
                    rows=snapshots(games[gid],ev,priors[gid])
                    if rows: valid.append((len(rows),folder=='plays_game',rows))
                if not valid: counts['rejected']+=1; continue
                rows=max(valid,key=lambda x:(x[0],x[1]))[2]
                w.writerows(rows); counts['games']+=1; counts['rows']+=len(rows)
            print(year,dict(counts),flush=True)
            if not counts['rows']: print('WARNING: no eligible snapshots for season',year,flush=True)
    print('Saved',args.output)

if __name__=='__main__': main()
