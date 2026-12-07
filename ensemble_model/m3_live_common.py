"""Shared, deliberately small utilities for M3 v0.1 (2024 train / 2025 exploratory)."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CLEAN = ROOT / 'project' / 'basketball_data' / 'clean'
EVENTS = CLEAN / 'events'
REPORT = ROOT / 'project' / 'reports' / 'm3_v01'
M2_RUN = ROOT / 'project' / 'reports' / 'm2b_2025_full' / 'allgames_2000draws_seed2024_chunk20'
M2B_V02 = ROOT / 'project/reports/m2b_v02'
M3_RELEASE_V02 = ROOT / 'project/reports/m3_2026_release_v02'
M3_RELEASE_V01 = ROOT / 'project/reports/m3_2026_release_v01'
FORWARD_V01 = ROOT / 'project/reports/m3_forward_v01'
M2B_RELEASE_FITS = M2B_V02 / 'release_scoring'
RATINGS_HISTORICAL = M2B_V02 / 'team_ratings/pregame_team_ratings_2024_2025_season_reset.csv'
RATINGS_HOLDOUT = M2B_V02 / 'team_ratings/pregame_team_ratings_2026_season_reset.csv'
MATCHED_2024 = FORWARD_V01 / 'm3_forward_full/2000draws_seed2024_matchup_chunk40_limit0/matched_states.csv'
STATES_2025 = REPORT / 'states_2025.csv'
MATCHED_2025 = REPORT / 'm3_2025_matched_v01.csv'
STATES_2026 = M3_RELEASE_V01 / 'holdout_2026/states_outcome_blind.csv'
CHECKPOINTS = (600, 300, 120)


def require_columns(df, names, path):
    missing = [x for x in names if x not in df.columns]
    if missing:
        raise ValueError(f'{path}: missing {missing}; available columns: {list(df.columns)}')


def column(df, choices, label):
    for name in choices:
        if name in df.columns:
            return name
    raise ValueError(f'Cannot find {label}. Tried {choices}. Available columns: {list(df.columns)}')


def optional_column(df, choices):
    return next((n for n in choices if n in df.columns), None)


def read_games(clean=CLEAN, seasons=None):
    path = clean / 'halftime_base.csv'
    if seasons is None:
        games = pd.read_csv(path, dtype={'game_id': str}, low_memory=False)
    else:
        with path.open(newline='', encoding='utf-8') as file:
            games = pd.DataFrame(row for row in csv.DictReader(file) if int(row['season']) in seasons)
        games['home_win'] = pd.to_numeric(games.home_win, errors='raise')
        games['halftime_margin'] = pd.to_numeric(games.halftime_margin, errors='raise')
    require_columns(games, ['season', 'game_id', 'home_win'], path)
    games['season'] = pd.to_numeric(games['season'], errors='raise').astype(int)
    games['game_id'] = games['game_id'].astype(str)
    if games.duplicated(['season', 'game_id']).any():
        raise ValueError('Duplicate (season, game_id) rows in canonical game metadata')
    return games


def get_team_cols(games):
    return (column(games, ['home_team_id', 'homeTeamId', 'home_team'], 'home ID'),
            column(games, ['away_team_id', 'awayTeamId', 'away_team'], 'away ID'))


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False, default=str), encoding='utf-8')


def equal_game_losses(df, name, y='home_win'):
    if df.empty:
        raise ValueError('No rows for evaluation')
    p = np.clip(pd.to_numeric(df[name], errors='raise').to_numpy(float), 1e-12, 1 - 1e-12)
    target = pd.to_numeric(df[y], errors='raise').to_numpy(float)
    if not (np.isfinite(p).all() and np.isin(target, [0, 1]).all()):
        raise ValueError('Invalid probabilities or outcomes')
    loss = pd.DataFrame({'game_id': df['game_id'].astype(str).to_numpy(),
                         'brier': (p - target) ** 2,
                         'log_loss': -(target * np.log(p) + (1 - target) * np.log1p(-p))})
    per_game = loss.groupby('game_id', sort=False)[['brier', 'log_loss']].mean()
    return {'games': int(len(per_game)), 'states': int(len(df)),
            'brier': float(per_game['brier'].mean()),
            'log_loss': float(per_game['log_loss'].mean())}


def build_features(df, kind):
    """Only state-visible inputs; no outcomes, teams, future scores or M2 forecasts."""
    margin = (pd.to_numeric(df['home_score'], errors='raise') -
              pd.to_numeric(df['away_score'], errors='raise')).to_numpy(float)
    seconds = pd.to_numeric(df['actual_seconds'], errors='raise').to_numpy(float)
    if not (np.isfinite(margin).all() and np.isfinite(seconds).all() and
            ((seconds >= 0) & (seconds <= 1200)).all()):
        raise ValueError('Bad clock/margin in live-state features')
    remaining = seconds / 1200.0
    urgency = 1.0 / np.sqrt(1.0 + seconds / 60.0)
    base = {
        'margin': margin,
        'remaining': remaining,
        'margin_urgency': margin * urgency,
    }
    if kind == 'm0':
        return pd.DataFrame(base)
    if kind == 'm1':
        # Nonlinear yet compact; learns late-game effects without clock buckets.
        base.update({
            'margin_remaining': margin * remaining,
            'margin_abs_margin': margin * np.abs(margin) / 20.0,
            'margin_cubed': (margin / 20.0) ** 3,
            'margin_urgency_squared': margin * urgency ** 2,
            'abs_margin': np.abs(margin),
            'remaining_squared': remaining ** 2,
            'margin_sq_remaining': margin * np.abs(margin) * remaining / 20.0,
        })
        return pd.DataFrame(base)
    raise ValueError(f'Unknown model kind: {kind}')


def candidate_path(value, events=EVENTS):
    raw = str(value).strip().replace('\\', '/')
    p = Path(raw)
    candidates = [p, ROOT / raw, ROOT / 'project' / raw,
                  events / raw, events / 'candidates' / raw]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    # For paths recorded on another machine, match their suffix beneath candidates.
    parts = p.parts
    for idx, part in enumerate(parts):
        if part == 'candidates':
            candidate = events.joinpath(*parts[idx:])
            if candidate.is_file():
                return candidate
    return None


def build_2024_training_states(force=False, max_games=0, *, clean=CLEAN, report=REPORT):
    """Sample historical *source after-event scoreboards* at <= checkpoints.

    Historical candidate selection is retrospective: suitable for exploratory
    2025 season-separated testing, not a certified live-prefix backtest.
    """
    report.mkdir(parents=True, exist_ok=True)
    output = report / 'train_states_2024.csv'
    if output.exists() and not force and not max_games:
        states = pd.read_csv(output, dtype={'game_id': str})
        require_columns(states, ['game_id', 'home_score', 'away_score', 'actual_seconds', 'home_win'], output)
        print(f'[TRAIN] Reusing cached states: {output} ({len(states):,} rows)')
        return states

    events_dir = clean / 'events'
    index_path = events_dir / 'selected_events.csv'
    idx = pd.read_csv(index_path, dtype=str, low_memory=False)
    season_key = column(idx, ['season', 'season_year'], 'season in selected events')
    game_key = column(idx, ['game_id', 'gameId'], 'game ID in selected events')
    file_key = column(idx, ['candidate_file', 'file_path', 'candidate_path'], 'candidate file in selected events')
    idx = idx.loc[pd.to_numeric(idx[season_key], errors='coerce').eq(2024)].copy()
    status_key = optional_column(idx, ['selection_status', 'status', 'selected'])
    if status_key:
        values = idx[status_key].astype(str).str.lower()
        # Only filter if the column contains an explicitly recognized selection status.
        allowed = values.isin(['selected', 'true', '1', 'accepted', 'pass'])
        if allowed.any():
            idx = idx.loc[allowed]
    if idx.duplicated(game_key).any():
        raise ValueError('Multiple selected event candidates for some 2024 games; inspect selected_events.csv')
    idx = idx.sort_values(game_key, kind='stable')
    if max_games:
        idx = idx.head(max_games)

    games = read_games(clean, seasons=(2024,))
    games = games.loc[games['season'].eq(2024)].copy()
    home_col, away_col = get_team_cols(games)
    meta = games.set_index('game_id')
    records, missing_files, failures = [], 0, 0
    for j, (_, item) in enumerate(idx.iterrows(), 1):
        gid = str(item[game_key])
        if gid not in meta.index:
            continue
        path = candidate_path(item[file_key], events_dir)
        if path is None:
            missing_files += 1
            if missing_files <= 3:
                print(f'[TRAIN] Missing candidate file for game {gid}: {item[file_key]}')
            continue
        events = pd.read_csv(path, compression='infer', low_memory=False)
        period_col = column(events, ['period', 'period_number'], 'period in candidate file')
        order_col = column(events, ['event_order', 'order'], 'event order in candidate file')
        sec_col = column(events, ['regulation_seconds', 'regulation_seconds_remaining', 'seconds_remaining_regulation', 'regulation_seconds_left', 'regulation_seconds_remaining_at_event'], 'regulation seconds in candidate file')
        hs_col = column(events, ['home_score_after', 'home_after_score', 'score_home_after', 'home_score_after_event', 'home_score', 'homeScoreAfter'], 'after-event home score')
        as_col = column(events, ['away_score_after', 'away_after_score', 'score_away_after', 'away_score_after_event', 'away_score', 'awayScoreAfter'], 'after-event away score')
        period = pd.to_numeric(events[period_col], errors='coerce')
        valid = events.loc[period.eq(2), [order_col, sec_col, hs_col, as_col]].copy()
        for c in valid.columns:
            valid[c] = pd.to_numeric(valid[c], errors='coerce')
        valid = valid.dropna().sort_values(order_col, kind='stable')
        valid = valid.loc[valid[sec_col].between(0, 1200) &
                          valid[hs_col].ge(0) & valid[as_col].ge(0)]
        if valid.empty:
            failures += 1
            continue
        if not valid[sec_col].is_monotonic_decreasing:
            failures += 1
            continue
        info = meta.loc[gid]
        if info['home_win'] not in (0, 1):
            failures += 1
            continue
        for checkpoint in CHECKPOINTS:
            eligible = valid.loc[valid[sec_col].le(checkpoint)]
            if eligible.empty:
                continue
            chosen = eligible.iloc[0]
            records.append({
                'season': 2024, 'game_id': gid, 'checkpoint': checkpoint,
                'actual_seconds': float(chosen[sec_col]),
                'home_score': int(chosen[hs_col]), 'away_score': int(chosen[as_col]),
                'home_team': str(info[home_col]), 'away_team': str(info[away_col]),
                'home_win': int(info['home_win']),
                'event_order': int(chosen[order_col]),
                'state_source': '2024_selected_candidate_after_event',
            })
        if j % 750 == 0:
            print(f'[TRAIN] Read {j:,}/{len(idx):,} candidate files; {len(records):,} states')
    if not records:
        raise RuntimeError(f'No 2024 states; missing_files={missing_files}, invalid={failures}. Check candidate index and schema.')
    states = pd.DataFrame(records)
    if states.duplicated(['season', 'game_id', 'checkpoint']).any():
        raise ValueError('Duplicate training state key')
    if not max_games:
        states.to_csv(output, index=False)
        save_json({'source': '2024 selected candidate event after-score',
                   'files_indexed': len(idx), 'candidate_files_missing': missing_files,
                   'invalid_or_empty_candidates': failures,
                   'games': int(states.game_id.nunique()), 'states': len(states),
                   'notes': 'Retrospective candidate selection; 2024 all-season fit valid only for 2025 exploratory scoring. No 2024 forward-valid claims.'},
                  report / 'train_states_2024_manifest.json')
    print(f'[TRAIN] 2024 states={len(states):,}, games={states.game_id.nunique():,}, missing_files={missing_files}, invalid={failures}')
    return states

# Production outputs are separate from the archived reference runs.
DATA_ROOT = ROOT / 'project/basketball_data'
WORK = ROOT / 'project/reports/m3_reproduction'
RELEASE = ROOT / 'project/reports/m3_2026_release_all_models'
REPLAY_RELEASE = ROOT / 'project/reports/m3_2026_release_replay_all_models'
V03_HISTORY = ROOT / 'project/reports/m2b_v03'
V03_RELEASE = ROOT / 'project/reports/m3_2026_release_v03'
STATE_COLUMNS = ['season', 'game_id', 'checkpoint', 'actual_seconds', 'delay_seconds',
                 'home_score', 'away_score', 'home_team', 'away_team', 'offense', 'cursor']
FIT_NAMES = {2024: ('jan_2024', 'feb_2024', 'mar_2024'),
             2025: ('full_2024',), 2026: ('full_2024_2025',)}
EXPECTED_STATES = {2024: 7143, 2025: 13286, 2026: 10599}
ARCHIVE_STATES = {2024: MATCHED_2024, 2025: STATES_2025, 2026: STATES_2026}
DRAWS, SEED = 2000, 2026
MICRO = 'p_m2b'
COHORTS = {
    'jan_2024': ('2024-01-01', '2024-02-01'),
    'feb_2024': ('2024-02-01', '2024-03-01'),
    'mar_2024': ('2024-03-01', '2024-04-01'),
}


def add_paths(parser: argparse.ArgumentParser):
    parser.add_argument('--data-root', type=Path, default=DATA_ROOT)
    parser.add_argument('--work-dir', type=Path, default=WORK)


def release_seed(season, game_id, checkpoint):
    payload = f'{SEED}|{season}|{game_id}|{int(checkpoint)}|new_duration'
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:4], 'big')
