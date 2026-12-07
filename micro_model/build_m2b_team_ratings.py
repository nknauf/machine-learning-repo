"""Build same-season snapshots from game evidence available before tipoff."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd

from m3_2026_core import sha256, write_csv, write_json
from m3_live_common import CLEAN, EVENTS, add_paths
from prepare_m2_training import game_key, interval_decisions, load_validation, load_joint_intervals

META = CLEAN / 'halftime_base.csv'
MATCH = EVENTS / 'm2_training/models/team_strengths/m2_matchup_intervals.csv'
DURATION = EVENTS / 'm2_training/m2_duration.csv'
POSSESSIONS = EVENTS / 'possessions/possessions.csv'
VALIDATION = EVENTS / 'validation/validation_audit.csv'
METADATA = ['season', 'game_id', 'tipoff_utc', 'home_team_id', 'away_team_id']
SIDES = ['season', 'game_id', 'offense_team_id', 'defense_team_id']
LAG_HOURS = 48


def aggregate_intervals(intervals):
    return (intervals.groupby(SIDES, sort=False, observed=True)
            .agg(n=('capped_points', 'size'), points=('capped_points', 'sum'),
                 duration=('duration_upper_bound_seconds', 'sum')).reset_index())


def aggregate_holdout(metadata, possessions, validation_path):
    """Apply the historical joint eligibility rules to 2026 feature evidence."""
    validation = load_validation(validation_path)
    teams = {r.game_id: (r.home_team_id, r.away_team_id) for r in metadata.itertuples()}
    totals = defaultdict(lambda: np.zeros(3))
    seen = set()
    with possessions.open(newline='', encoding='utf-8') as file:
        for row in csv.DictReader(file):
            season, game, candidate = game_key(row)
            if season != '2026' or game not in teams:
                continue
            if not validation.get((season, game, candidate), (False,))[0]:
                continue
            if interval_decisions(row) != (True, True):
                continue
            identity = (game, candidate, row['possession_number'])
            if identity in seen:
                raise ValueError(f'Duplicate eligible interval: {identity}')
            seen.add(identity)
            offense = row['offense_team_id']
            home, away = teams[game]
            if offense not in (home, away):
                raise ValueError(f'Invalid offense team in {identity}')
            defense = away if offense == home else home
            seconds = float(row['duration_upper_bound_seconds'])
            if not np.isfinite(seconds):
                raise ValueError(f'Nonfinite duration in {identity}')
            totals[(2026, game, offense, defense)] += (
                1, min(float(row['points_offense']), 4), seconds)
    if not totals:
        raise ValueError('No jointly eligible 2026 intervals')
    return pd.DataFrame([(*key, *stats) for key, stats in totals.items()],
                        columns=SIDES + ['n', 'points', 'duration'])


def compute_snapshots(metadata, game_sides, prior_strength=120.):
    if prior_strength <= 0 or not np.isfinite(prior_strength):
        raise ValueError('Invalid prior strength')
    g = metadata[METADATA].copy()
    g['tipoff_utc'] = pd.to_datetime(g.tipoff_utc, utc=True, errors='raise')
    if (g.isna().any().any() or g.duplicated(['season', 'game_id']).any()
            or g.home_team_id.eq(g.away_team_id).any()):
        raise ValueError('Invalid or duplicate game metadata')
    if not g.season.isin([2024, 2025, 2026]).all():
        raise ValueError('Unsupported season')
    grouped = {key: list(part.itertuples(index=False))
               for key, part in game_sides.groupby(['season', 'game_id'], sort=False)}
    lag = pd.Timedelta(hours=LAG_HOURS)
    output = []
    for season, games in g.groupby('season', sort=True):
        team = defaultdict(lambda: np.zeros(6))
        league = np.zeros(3)
        pending = deque()
        ordered = games.sort_values(['tipoff_utc', 'game_id'], kind='stable')
        for tipoff, group in ordered.groupby('tipoff_utc', sort=True):
            while pending and pending[0][0] <= tipoff:
                _, evidence = pending.popleft()
                for o, d, n, pts, seconds, adj_off, adj_def in evidence:
                    team[o][:3] += (n, adj_off, seconds)
                    team[d][3:5] += (n, adj_def)
                    league += (n, pts, seconds)
            base = max(.5, league[1] / league[0]) if league[0] else 1.
            base_d = max(2., league[2] / league[0]) if league[0] else 18.

            def rating(team_id):
                off_n, off_points, duration, def_n, def_points, _ = team[team_id]
                return {
                    'off_eff_100': 100 * (off_points + prior_strength * base) / (off_n + prior_strength),
                    'def_eff_100': 100 * (def_points + prior_strength * base) / (def_n + prior_strength),
                    'tempo_seconds': (duration + prior_strength * base_d) / (off_n + prior_strength),
                    'known_off_intervals': int(off_n), 'known_def_intervals': int(def_n),
                }

            evidence = []
            for game in group.itertuples(index=False):
                home, away = game.home_team_id, game.away_team_id
                ratings = {home: rating(home), away: rating(away)}
                row = dict(zip(METADATA, game))
                row['tipoff_utc'] = tipoff.isoformat()
                row.update(league_points_per_interval=base, league_duration_seconds=base_d)
                for side, team_id in (('home', home), ('away', away)):
                    row.update({side + '_' + k: v for k, v in ratings[team_id].items()})
                output.append(row)
                for stats in grouped.get((season, game.game_id), ()):
                    o, d = stats.offense_team_id, stats.defense_team_id
                    if {o, d} != {home, away}:
                        raise ValueError(f'Team identities differ for {game.game_id}')
                    opp_def = max(ratings[d]['def_eff_100'] / 100, 1e-6)
                    opp_off = max(ratings[o]['off_eff_100'] / 100, 1e-6)
                    evidence.append((o, d, stats.n, stats.points, stats.duration,
                                     stats.points * np.clip(base / opp_def, .5, 2.),
                                     stats.points * np.clip(base / opp_off, .5, 2.)))
            pending.append((tipoff + lag, evidence))
    result = pd.DataFrame(output)
    if len(result) != len(g) or not np.isfinite(result.select_dtypes('number')).all().all():
        raise ValueError('Invalid or incomplete pregame snapshots')
    return result



def build_ratings(data_root, work, cohort):
    clean = data_root / 'clean'
    events = clean / 'events'
    sources = {'games': clean / 'halftime_base.csv',
               'possessions': events / 'possessions/possessions.csv',
               'validation': events / 'validation/validation_audit.csv'}
    seasons = (2024, 2025) if cohort == 'historical' else (2026,)
    meta = pd.read_csv(sources['games'], usecols=METADATA,
                       dtype={key: str for key in METADATA if key.endswith('_id')})
    meta = meta.loc[meta.season.isin(seasons)]
    if set(meta.season) != set(seasons):
        raise ValueError(f'Missing canonical game metadata for {seasons}')
    if cohort == 'historical':
        training = events / 'm2_training'
        sources.update(scoring=training / 'm2_scoring.csv', duration=training / 'm2_duration.csv')
        evidence = aggregate_intervals(load_joint_intervals(training, sources['possessions'], sources['games']))
    else:
        evidence = aggregate_holdout(meta, sources['possessions'], sources['validation'])
    ratings = compute_snapshots(meta, evidence)
    work.mkdir(parents=True, exist_ok=True)
    output = work / f'ratings_{cohort}.csv'
    write_csv(output, ratings)
    write_json(output.with_suffix('.json'), {
        'seasons': list(seasons), 'prior_intervals': 120, 'availability_lag_hours': LAG_HOURS,
        'previous_season_evidence_carryover': 0, 'source_intervals': int(evidence.n.sum()),
        'game_counts': {str(s): len(g) for s, g in ratings.groupby('season')},
        'ratings_sha256': sha256(output),
        'input_sha256': {name: sha256(path) for name, path in sources.items()},
    })
    print('[RATINGS]', output, len(ratings))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_paths(parser)
    parser.add_argument('--cohort', choices=['historical', 'holdout'], default='historical')
    args = parser.parse_args()
    build_ratings(args.data_root, args.work_dir, args.cohort)


if __name__ == '__main__':
    main()
