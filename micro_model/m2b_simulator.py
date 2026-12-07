"""M2-B simulator core. Requires validated 2024 empirical pools and frozen scorer.

Does not infer team strength coefficients or eligibility from raw events.
The provided scorer callback must return probabilities for buckets 0,1,2,3,4+.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Callable
import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from build_m2_scoring_tilt import CLOCKS, CLOCK_MIN, WORKERS, JointStratum, clock_index, matchup_factors
from m3_2026_core import STATE_KEY, join_matched_states, read_states, sha256, write_csv, write_json
from m3_live_common import (ARCHIVE_STATES, CHECKPOINTS, COHORTS, DRAWS, EXPECTED_STATES, FIT_NAMES,
                            MICRO, RATINGS_HISTORICAL, RATINGS_HOLDOUT, ROOT, STATE_COLUMNS,
                            V03_HISTORY, add_paths, candidate_path, release_seed)

import numpy as np

BUCKETS = (0, 1, 2, 3, 4)


def validate_probs(p, label='probabilities'):
    """Check that probabilities are usable: nonnegative and add to 100%.

    Return a NumPy array so later sampling functions can use it directly.
    """
    a = np.asarray(p, dtype=float)
    if a.ndim != 1 or not len(a) or not np.isfinite(a).all() or (a < 0).any():
        raise ValueError(f'{label}: expected finite nonnegative 1D vector')
    if not np.isclose(a.sum(), 1.0, atol=1e-9):
        raise ValueError(f'{label}: mass sums to {a.sum():.12f}, not 1')
    return a


@dataclass(frozen=True)
class State:
    home_team: str
    away_team: str
    home_score: int
    away_score: int
    seconds_remaining: float
    offense: str  # 'home' or 'away'; must be established from visible prefix
    cursor: str   # immutable event cursor identifying this visible state

    def validate(self):
        """Reject impossible or incomplete starting game states.

        IMPORTANT: the caller must separately verify this state was knowable
        at the event cursor; this function cannot reconstruct game history.
        """
        if not self.home_team or not self.away_team or not self.cursor:
            raise ValueError('missing team or visible event cursor')
        if self.home_team == self.away_team or self.offense not in ('home', 'away'):
            raise ValueError('bad teams or offense')
        if self.seconds_remaining < 0 or not np.isfinite(self.seconds_remaining):
            raise ValueError('invalid game clock')
        if self.home_score < 0 or self.away_score < 0:
            raise ValueError('negative score')


@dataclass
class Cell:
    """One scoring/duration bucket with paired historical 2024 outcomes.

    A pair keeps the points and clock time from the SAME observed interval.
    """
    scoring_bucket: int
    duration_bucket: int
    count: int
    pairs: list[tuple[int, float]]  # observed exact points, duration proxy


class EmpiricalPool:
    """Frozen smoothed joint probabilities + observed paired 2024 draws per cell."""
    def __init__(self, joint: np.ndarray, cells: list[Cell]):
        """Load and check the league probability table and observed samples.

        The joint table controls which bucket is sampled. Actual 2024 pairs
        then supply exact points (including 4+) and time spent.
        """
        joint = np.asarray(joint, dtype=float)
        if joint.ndim != 2 or joint.shape[0] != 5:
            raise ValueError('joint must be five scoring rows x duration columns')
        self.joint = validate_probs(joint.ravel(), 'joint').reshape(joint.shape)
        self.marginal = self.joint.sum(axis=1)
        if (self.marginal <= 0).any():
            raise ValueError("frozen smoothed marginal must have positive mass in each scoring bucket")
        self.conditional_duration = self.joint / self.marginal[:, None]
        self.cells = {(c.scoring_bucket, c.duration_bucket): c for c in cells}
        expected = {(s, d) for s in BUCKETS for d in range(joint.shape[1])}
        if set(self.cells) != expected:
            raise ValueError(f'cell support mismatch: missing {expected - set(self.cells)}')
        for key, c in self.cells.items():
            if c.count != len(c.pairs) or c.count <= 0:
                raise ValueError(f'bad empirical count in cell {key}')
            for points, duration in c.pairs:
                if points < 0 or min(points, 4) != key[0] or duration <= 0 or not np.isfinite(duration):
                    raise ValueError(f'invalid exact-points/duration pair in {key}')

    def sample(self, rng: np.random.Generator, n: int, mode: str,
               scorer_p: np.ndarray | None = None):
        """Generate n simulated possessions, returning (points, seconds).

        League mode draws a joint bucket directly. Matchup mode draws a
        team-adjusted scoring bucket first, then league duration given score.
        Both modes sample real paired outcomes within their chosen cell.
        """
        if mode == 'league':
            idx = rng.choice(self.joint.size, n, p=self.joint.ravel())
            s, d = np.divmod(idx, self.joint.shape[1])
        elif mode == 'matchup':
            if scorer_p is None or len(scorer_p) != 5:
                raise ValueError('matchup mode needs frozen scorer probabilities')
            s = rng.choice(5, n, p=validate_probs(scorer_p, 'scorer'))
            d = np.empty(n, dtype=np.int64)
            for bucket in BUCKETS:
                mask = s == bucket
                d[mask] = rng.choice(self.joint.shape[1], mask.sum(),
                                     p=self.conditional_duration[bucket])
        else:
            raise ValueError('mode must be league or matchup')
        points = np.empty(n, dtype=np.int64)
        duration = np.empty(n, dtype=float)
        for bucket in BUCKETS:
            for db in range(self.joint.shape[1]):
                mask = (s == bucket) & (d == db)
                if not mask.any():
                    continue
                pairs = self.cells[(bucket, db)].pairs
                picks = rng.integers(len(pairs), size=mask.sum())
                values = np.asarray(pairs)[picks]
                points[mask] = values[:, 0].astype(np.int64)
                duration[mask] = values[:, 1]
        return points, duration


def simulate(state: State, pool: EmpiricalPool, mode: str, draws: int,
             seed: int, scorer: Callable[[str, str], np.ndarray] | None = None,
             max_steps: int = 10000):
    """Simulate many possible finishes from one supported game state.

    Each draw starts at the same score, clock and offense. At each iteration
    the currently offensive team gets one sampled interval; clocks and
    ownership update independently across draws. A late interval does not
    score if it finishes after the horn. Ties use a fair coin for winner.

    This is a baseline approximation, NOT a full basketball rule engine.
    """
    state.validate()
    if draws < 1 or max_steps < 1:
        raise ValueError('draws and max_steps must be positive')
    if mode == 'matchup' and scorer is None:
        raise ValueError('matchup mode requires frozen scorer callback')
    rng = np.random.default_rng(seed)
    remaining = np.full(draws, state.seconds_remaining, dtype=float)
    home, away = np.full(draws, state.home_score), np.full(draws, state.away_score)
    offense_home = np.full(draws, state.offense == 'home', dtype=bool)
    intervals = np.zeros(draws, dtype=int)
    # Cache once per ordered offense/defense matchup.
    cache = {}
    if scorer is not None and mode == 'matchup':
        for off, defense in ((state.home_team, state.away_team),
                             (state.away_team, state.home_team)):
            cache[(off, defense)] = validate_probs(scorer(off, defense), 'frozen scorer')
            if len(cache[(off, defense)]) != 5:
                raise ValueError('scorer must return exactly 5 buckets')
    for step in range(max_steps):
        active = remaining > 0
        if not active.any():
            break
        start_offense = offense_home.copy()
        for is_home in (True, False):
            idx = np.flatnonzero(active & (start_offense == is_home))
            if not len(idx):
                continue
            p = cache.get((state.home_team, state.away_team) if is_home else
                          (state.away_team, state.home_team))
            pts, secs = pool.sample(rng, len(idx), mode, p)
            # First approximation: interval ending after horn does not score.
            credited = np.where(secs <= remaining[idx], pts, 0)
            if is_home:
                home[idx] += credited
            else:
                away[idx] += credited
            remaining[idx] = np.maximum(remaining[idx] - secs, 0)
            intervals[idx] += 1
            offense_home[idx] = ~offense_home[idx]
    else:
        raise RuntimeError('max_steps reached; inspect empirical duration distribution')
    ties = home == away
    win = (home > away) | (ties & (rng.random(draws) < 0.5))
    prob = float(np.mean(win))
    return {
        'home_win_prob': prob,
        'home_win_mc_se': float(np.sqrt(prob * (1 - prob) / draws)),
        'expected_remaining_home_points': float(np.mean(home - state.home_score)),
        'expected_remaining_away_points': float(np.mean(away - state.away_score)),
        'expected_final_margin': float(np.mean(home - away)),
        'mean_simulated_intervals': float(np.mean(intervals)),
        'regulation_tie_rate': float(np.mean(ties)),
        'draws': draws, 'seed': seed, 'mode': mode,
        'model_version': 'm2b-core-v0.1-unvalidated',
        'state': asdict(state),
        'unsupported_state_reason': None,
    }


def load_pool(path: str) -> EmpiricalPool:
    """JSON contract: {'joint': [[...],...], 'cells': [{bucket, duration_bucket, pairs}]}.

    The cells MUST be constructed from the actual 2024 interval source, not
    fabricated or independently shuffled points/durations.
    """
    with open(path, encoding='utf-8') as f:
        obj = json.load(f)
    cells = [Cell(int(c['scoring_bucket']), int(c['duration_bucket']),
                  len(c['pairs']), [tuple(p) for p in c['pairs']]) for c in obj['cells']]
    return EmpiricalPool(np.array(obj['joint']), cells)


class JointEngine:
    def __init__(self, folder):
        self.model = json.loads((folder / 'distribution.json').read_text(encoding='utf-8'))
        path = folder / 'pairs.npz'
        if (self.model['model'] not in ('m2b-v0.3', 'm2b-joint') or sha256(path) != self.model['pairs_sha256']
                or sha256(folder / 'training_games.csv') != self.model['training_games_sha256']):
            raise ValueError(f'Empirical bundle provenance mismatch: {folder}')
        self.strata = {}
        with np.load(path, allow_pickle=False) as pool:
            self.points, self.seconds = pool['points'], pool['seconds']
            for key, info in self.model['strata'].items():
                self.strata[key] = JointStratum(info, pool[key])
        if (len(self.points) != self.model['fit_intervals'] or len(self.points) != len(self.seconds)
                or not np.isfinite(self.seconds).all() or (self.seconds <= 0).any()):
            raise ValueError('Invalid empirical point-duration pairs')
        self.pool_ids = np.concatenate([s.indices for s in self.strata.values()])
        self.start = {}
        offset = 0
        for key, stratum in self.strata.items():
            self.start[key] = offset
            offset += stratum.n

    def select(self, clock):
        for key in (str(clock), 'second_half', 'regulation'):
            stratum = self.strata[key]
            if stratum.hull is not None and (stratum.n >= CLOCK_MIN or key == 'regulation'):
                return key, stratum
        raise ValueError('No supported regulation joint distribution')

    def kernels(self, rating, clocks, *, league=False):
        cdf = np.repeat(np.arange(1, 42, dtype=float)[:, None], 40, axis=1)
        transitions, diagnostics = [], []
        counts = np.zeros((41, 40), dtype=int)
        offsets = counts.copy()
        for side, (offense, defense) in enumerate((('home', 'away'), ('away', 'home'))):
            x = cdf.copy()
            factor = np.ones(2) if league else matchup_factors(rating, offense, defense)
            for clock in clocks:
                key, stratum = ('regulation', self.strata['regulation']) if league else self.select(clock)
                requested = stratum.reference * factor
                if league:
                    p = np.where(stratum.count > 0, stratum.count + 1., 0.)
                    p /= p.sum()
                    adjusted = achieved = p[stratum.support] @ stratum.moments
                    requested = adjusted
                    projected, fallback = False, 'none'
                else:
                    p, adjusted, achieved, projected, fallback = stratum.tilt(requested)
                x[clock] = np.minimum(p.cumsum(), 1.) + clock
                last = np.flatnonzero(p > 0)[-1]
                x[clock, last:] = clock + 1.
                counts[clock] = stratum.count
                offsets[clock] = self.start[key] + stratum.offset
                row = {'offense': offense, 'clock_seconds': int(clock) * 30, 'selected_stratum': key,
                       'stratum_fallback': key != str(clock), 'projected': projected,
                       'solver_fallback': fallback}
                for name, values in (('baseline', stratum.reference), ('requested', requested),
                                     ('adjusted', adjusted), ('achieved', achieved)):
                    row.update({name + '_points': float(values[0]), name + '_seconds': float(values[1])})
                diagnostics.append(row)
            transitions.append(x.ravel())
        return (transitions, counts, offsets), diagnostics

    def predict(self, state, kernels, draws, seed):
        transitions, counts, offsets = kernels
        rng = np.random.default_rng(seed)
        remaining = np.full(draws, float(state['actual_seconds']))
        margin = np.full(draws, state['home_score'] - state['away_score'], dtype=int)
        side = int(state['offense'] == 'away')
        visits = np.zeros((2, 41), dtype=np.int64)
        for _ in range(10000):
            active = np.flatnonzero(remaining > 0)
            if not len(active):
                break
            left = remaining[active]
            clock = clock_index(left)
            visits[side] += np.bincount(clock, minlength=41)
            quantile = np.minimum(clock + rng.random(len(active)), np.nextafter(clock + 1., 0.))
            cell = np.searchsorted(transitions[side], quantile, side='right') % 40
            row = self.pool_ids[offsets[clock, cell] + rng.integers(counts[clock, cell])]
            duration = self.seconds[row]
            margin[active] += (1 - 2 * side) * self.points[row] * (duration <= left)
            remaining[active] = left - duration
            side = 1 - side
        else:
            raise RuntimeError('Simulation step limit exceeded')
        ties = margin == 0
        p = float(((margin > 0) | (ties & (rng.random(draws) < .5))).mean())
        return {MICRO: p, 'm2_mc_se': float(np.sqrt(p * (1 - p) / draws)),
                'm2_tie_rate': float(ties.mean()), 'm2_mean_intervals': float(visits.sum() / draws),
                'm2_seed': seed}, visits



_engines = {}


def predict_chunk(task):
    folder, games, league = task
    key = (folder, league)
    if key not in _engines:
        _engines[key] = JointEngine(folder)
    engine = _engines[key]
    predictions, diagnostic = [], []
    for rating, states in games:
        season, game = states[0]['season'], states[0]['game_id']
        max_clock = max(state['actual_seconds'] for state in states)
        clocks = [i for i in CLOCKS if i <= clock_index(max_clock)]
        kernels, moments = engine.kernels(rating, clocks, league=league)
        visits = np.zeros((2, 41), dtype=np.int64)
        for state in states:
            seed = release_seed(season, game, state['checkpoint'])
            result, used = engine.predict(state, kernels, DRAWS, seed)
            if league:
                result['p_m2a'] = result.pop(MICRO)
            visits += used
            predictions.append({**state, **result})
        if not league:
            for moment in moments:
                side = int(moment['offense'] == 'away')
                clock = moment['clock_seconds'] // 30
                diagnostic.append({'season': season, 'game_id': game, **moment,
                                   'simulated_intervals': int(visits[side, clock])})
    return predictions, diagnostic


def simulate_cohort(states, ratings, folders, *, league=False):
    tasks = []
    by_id = ratings.set_index('game_id', verify_integrity=True).to_dict('index')
    for fit, block in states.groupby('fold', sort=True):
        games_used = pd.read_csv(folders[fit] / 'training_games.csv', dtype={'game_id': str})
        if set(games_used.loc[games_used.season.eq(int(block.season.iloc[0])), 'game_id']) & set(block.game_id):
            raise ValueError(f'Training and forecast games overlap for {fit}')
        games = []
        for game, part in block.groupby('game_id', sort=True):
            rating = {} if league else by_id[game]
            if not league and not (part.home_team.eq(rating['home_team_id']).all()
                                   and part.away_team.eq(rating['away_team_id']).all()):
                raise ValueError(f'Pregame ratings disagree with teams for {game}')
            games.append((rating, part[STATE_COLUMNS].to_dict('records')))
        tasks.extend((folders[fit], games[i:i + 24], league) for i in range(0, len(games), 24))
    predictions, diagnostics = [], []
    for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = '1'
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for i, (pred, diag) in enumerate(pool.map(predict_chunk, tasks), 1):
            predictions.extend(pred)
            diagnostics.extend(diag)
            if i % 30 == 0 or i == len(tasks):
                print(f'[SIM] {len(predictions):,}/{len(states):,} states', flush=True)
    return pd.DataFrame(predictions), pd.DataFrame(diagnostics), time.perf_counter() - start

def choose_col(cols, alternatives, label):
    result=next((name for name in alternatives if name in cols),None)
    if result is None:
        raise ValueError(f'Missing {label}: options={alternatives}; available={list(cols)}')
    return result


def resolve_candidate(name, candidate_id, event_dir, season):
    raw=Path(str(name))
    season_dir=event_dir/'candidates'/str(season)
    candidates=[event_dir/raw,raw,ROOT/raw,season_dir/raw.name,
                season_dir/(str(candidate_id)+'.csv.gz'),
                season_dir/(str(candidate_id)+'.csv')]
    valid=[p for p in candidates if p.is_file()]
    if not valid:raise FileNotFoundError(f'Candidate source missing: {name} (candidate {candidate_id})')
    return valid[0]


def load_owned_possessions(path, game_ids, season):
    cols=pd.read_csv(path,nrows=0).columns
    req=['season','game_id','candidate_id','period','start_event_order','start_clock',
         'offense_team_id','ownership_verified']
    if set(req)-set(cols):raise ValueError(f'Missing possession columns: {set(req)-set(cols)}')
    parts=[]
    for chunk in pd.read_csv(path,usecols=req,dtype={'game_id':str,'candidate_id':str,'offense_team_id':str},
                             chunksize=150_000,low_memory=False):
        sub=chunk.loc[pd.to_numeric(chunk.season,errors='coerce').eq(season) &
                      chunk.game_id.isin(game_ids) &
                      pd.to_numeric(chunk.period,errors='coerce').eq(2)].copy()
        if not sub.empty:parts.append(sub)
    if not parts:
        raise ValueError('No reconstructed second-half possession rows; run possession reconstruction first')
    data=pd.concat(parts,ignore_index=True)
    data['start_clock']=pd.to_numeric(data.start_clock,errors='coerce')
    data['start_event_order']=pd.to_numeric(data.start_event_order,errors='coerce')
    data=data.loc[data.start_clock.between(0,1200) & data.start_event_order.notna()]
    data=data.loc[data.ownership_verified.astype(str).str.lower().isin(['true','1','yes'])]
    return {(gid,cid):v.sort_values('start_event_order',kind='stable') for (gid,cid),v in
            data.groupby(['game_id','candidate_id'],sort=False)}


def source_score_map(path):
    source=pd.read_csv(path,low_memory=False)
    fields=source.columns
    order=choose_col(fields,['event_order','order'],'source event order')
    clock=choose_col(fields,['seconds_remaining_regulation','regulation_seconds','regulation_seconds_remaining',
                             'regulation_seconds_left','regulation_seconds_remaining_at_event'],'source seconds remaining')
    h=choose_col(fields,['home_score_after','home_after_score','score_home_after',
                         'home_score_after_event','home_score','homeScoreAfter'],'home score after event')
    a=choose_col(fields,['away_score_after','away_after_score','score_away_after',
                         'away_score_after_event','away_score','awayScoreAfter'],'away score after event')
    out=source[[order,clock,h,a]].copy()
    for key in (order,clock,h,a):out[key]=pd.to_numeric(out[key],errors='coerce')
    if out[order].duplicated().any():raise ValueError('Duplicate event orders')
    return out.set_index(order),[clock,h,a]


def make_states(games, selected, possessions, event_dir, season):
    states=[];missing=[]
    common=sorted(set(games.index)&set(selected.index))
    for gid in sorted(set(games.index)-set(selected.index)):
        missing.extend({'game_id':gid,'checkpoint':cp,'reason':'no_selected_event_source'} for cp in CHECKPOINTS)
    print(f'[POPULATION] games_metadata={len(games):,}; selected_sources={len(selected):,}; intersection={len(common):,}; missing_selected={len(games)-len(common):,}')
    for i,gid in enumerate(common,1):
        info=games.loc[gid]
        idx=selected.loc[gid]
        cid=str(idx.candidate_id)
        p=possessions.get((gid,cid))
        if p is None or p.empty:
            missing.extend({'game_id':gid,'checkpoint':cp,'reason':'no_supported_possession'} for cp in CHECKPOINTS)
            continue
        try:
            source_path=resolve_candidate(idx.candidate_file,cid,event_dir,season)
            table,cols=source_score_map(source_path)
        except (ValueError,FileNotFoundError,KeyError) as exc:
            missing.extend({'game_id':gid,'checkpoint':cp,'reason':'source_error:'+str(exc)[:120]} for cp in CHECKPOINTS)
            continue
        home,away=str(info.home_team_id),str(info.away_team_id)
        for cp in CHECKPOINTS:
            choices=p.loc[p.start_clock.le(cp)]
            if choices.empty:
                missing.append({'game_id':gid,'checkpoint':cp,'reason':'no_supported_boundary'});continue
            boundary=choices.iloc[0]
            owner=str(boundary.offense_team_id)
            if owner not in (home,away):
                missing.append({'game_id':gid,'checkpoint':cp,'reason':'offense_not_home_or_away'});continue
            order=int(boundary.start_event_order)
            if order not in table.index:
                missing.append({'game_id':gid,'checkpoint':cp,'reason':'source_event_order_missing'});continue
            vals=[table.loc[order,c] for c in cols]
            if not np.isfinite(np.asarray(vals,dtype=float)).all():
                missing.append({'game_id':gid,'checkpoint':cp,'reason':'nonfinite_source_score_clock'});continue
            secs,hs,aws=map(float,vals)
            if abs(secs-float(boundary.start_clock))>0.001 or not float(hs).is_integer() or not float(aws).is_integer():
                missing.append({'game_id':gid,'checkpoint':cp,'reason':'source_boundary_mismatch'});continue
            states.append({'season':season,'game_id':gid,'checkpoint':cp,
                           'actual_seconds':secs,'delay_seconds':cp-secs,
                           'home_score':int(hs),'away_score':int(aws),
                           'home_team':home,'away_team':away,
                           'offense':'home' if owner==home else 'away',
                           'cursor':f'{cid}:{order}'})
        if i%300==0:print(f'[STATES] processed_games={i:,}/{len(common):,}, states={len(states):,}, exclusions={len(missing):,}')
    if not states:raise ValueError('No supported 2026 states')
    frame=pd.DataFrame(states).sort_values(['game_id','checkpoint']).reset_index(drop=True)
    if frame.duplicated(['season','game_id','checkpoint']).any():raise ValueError('Duplicate forecast request key')
    return frame,pd.DataFrame(missing,columns=['game_id','checkpoint','reason'])


SAFE_BOUNDARY_REASONS = {
    "made_basket", "defensive_rebound", "turnover", "steal",
    "offensive_foul", "shot_clock_violation", "dead_ball_turnover",
}


def truthy(value):
    """Understand the True/False strings stored in CSVs."""
    return str(value).strip().lower() in {"true", "1"}


def build_game_states(game, info):
    """Find the first defensible second-half boundary at/below each checkpoint.

    A boundary is accepted only if the immediately prior interval ends at the
    same event order/clock and identifies the possession change. The row's
    own later end event, points, and future ownership are NOT used to choose
    its starting state. Scores use completed earlier reconstructed intervals
    added to the trusted halftime scoreboard, and are flagged as proxies.
    """
    result = []
    h, a = str(info.home_team_id), str(info.away_team_id)
    if h == a or pd.isna(info.halftime_home) or pd.isna(info.halftime_away):
        return [], [{"game_id": str(info.game_id), "checkpoint": cp, "reason": "missing_halftime_or_teams"} for cp in CHECKPOINTS]
    candidates = game.candidate_id.dropna().unique()
    if len(candidates) != 1:
        return [], [{"game_id": str(info.game_id), "checkpoint": cp, "reason": "ambiguous_candidate"} for cp in CHECKPOINTS]
    half = game.loc[game.period.eq(2)].sort_values("possession_number").reset_index(drop=True)
    if len(half) < 2:
        return [], [{"game_id": str(info.game_id), "checkpoint": cp, "reason": "insufficient_second_half_intervals"} for cp in CHECKPOINTS]

    # Running score represents information from *completed* intervals only.
    # We do not use an interval's own eventual scoring when evaluating its start.
    home_score, away_score = int(info.halftime_home), int(info.halftime_away)
    candidates_found = []
    score_prefix_defects = 0
    for i, row in half.iterrows():
        if i:
            prev = half.iloc[i - 1]
            # Count prior points only if the prior interval has a valid finish.
            # Otherwise we cannot safely infer the current score.
            ph, pa = prev.points_home, prev.points_away
            if pd.isna(ph) or pd.isna(pa) or ph < 0 or pa < 0:
                score_prefix_defects += 1
            elif pd.notna(prev.end_event_order) and pd.notna(row.start_event_order) and prev.end_event_order <= row.start_event_order:
                home_score += int(ph)
                away_score += int(pa)
            else:
                score_prefix_defects += 1
        if i == 0 or score_prefix_defects:
            continue
        prev = half.iloc[i - 1]
        start = row.start_clock
        if pd.isna(start) or not (0 < start <= 1200):
            continue
        if any(pd.isna(z) for z in (row.start_event_order, prev.end_event_order, prev.end_clock)):
            continue
        if row.start_event_order != prev.end_event_order or abs(start - prev.end_clock) > 0.001:
            continue
        if truthy(row.start_left_censored) or truthy(prev.end_right_censored):
            continue
        reason = str(row.start_reason).strip().lower()
        if reason not in SAFE_BOUNDARY_REASONS or reason != str(prev.end_reason).strip().lower():
            continue
        if not truthy(row.ownership_verified):
            continue
        owner = str(row.offense_team_id)
        prior_owner = str(prev.offense_team_id)
        if owner not in (h, a) or prior_owner not in (h, a) or owner == prior_owner:
            continue
        # A made shot or defensive rebound for the other side establishes the
        # ordinary alternating-possession transition. Other causes need the
        # same strict previous-boundary agreement above.
        state = State(home_team=h, away_team=a, home_score=home_score,
                      away_score=away_score, seconds_remaining=float(start),
                      offense="home" if owner == h else "away",
                      cursor=f"{row.candidate_id}:{int(row.start_event_order)}")
        state.validate()
        candidates_found.append((i, state, row))

    exclusions = []
    for cp in CHECKPOINTS:
        selected = next((item for item in candidates_found if item[1].seconds_remaining <= cp), None)
        if selected is None:
            exclusions.append({"game_id": str(info.game_id), "checkpoint": cp,
                               "reason": "no_supported_visible_boundary"})
            continue
        i, state, row = selected
        result.append({"game_id": str(info.game_id), "checkpoint": cp,
                       "actual_seconds": state.seconds_remaining,
                       "delay_seconds": cp - state.seconds_remaining,
                       "score_prefix_is_reconstructed": True,
                       "score_attribution_verified_at_boundary": truthy(row.score_attribution_verified),
                       "state": state})
    return result, exclusions




def extract_states(data_root, work, season):
    """Write a forecast cohort without loading final outcome labels."""
    clean = data_root / 'clean'
    events = clean / 'events'
    metadata = clean / 'halftime_base.csv'
    selection = events / 'selected_events.csv'
    possession_file = events / 'possessions/possessions.csv'
    fields = ['season', 'game_id', 'home_team_id', 'away_team_id', 'tipoff_utc']
    if season == 2025:
        fields.extend(['halftime_home', 'halftime_away'])
    games = pd.read_csv(metadata, usecols=fields, dtype={c: str for c in fields if c.endswith('_id')})
    games = games.loc[games.season.eq(season)]
    chosen = pd.read_csv(selection, dtype=str)
    chosen = chosen.loc[chosen.season.eq(str(season))].set_index('game_id', verify_integrity=True)
    if season == 2024:
        dates = pd.to_datetime(games.tipoff_utc, utc=True)
        games['fold'] = pd.NA
        for fold, (begin, end) in COHORTS.items():
            mask = dates.ge(pd.Timestamp(begin, tz='UTC')) & dates.lt(pd.Timestamp(end, tz='UTC'))
            games.loc[mask, 'fold'] = fold
        games = games.dropna(subset='fold')
    games = games.set_index('game_id', verify_integrity=True)
    if season == 2025:
        cols = ['season', 'game_id', 'candidate_id', 'possession_number', 'period', 'offense_team_id',
                'start_event_order', 'end_event_order', 'start_clock', 'end_clock', 'start_reason',
                'end_reason', 'start_left_censored', 'end_right_censored', 'ownership_verified',
                'points_home', 'points_away', 'score_attribution_verified']
        pos = pd.read_csv(possession_file, usecols=cols,
                          dtype={c: str for c in ('game_id', 'candidate_id', 'offense_team_id')})
        pos = pos.loc[pos.season.eq(2025)]
        records, misses = [], []
        for gid, block in pos.groupby('game_id', sort=True):
            if gid not in chosen.index or gid not in games.index:
                continue
            game = games.loc[gid].copy()
            game['game_id'] = gid
            rows, omitted = build_game_states(block.loc[block.candidate_id.eq(chosen.loc[gid, 'candidate_id'])], game)
            for row in rows:
                state = row['state']
                records.append({'season': season, 'game_id': gid, 'checkpoint': int(row['checkpoint']),
                                'actual_seconds': row['actual_seconds'], 'delay_seconds': row['delay_seconds'],
                                'home_score': state.home_score, 'away_score': state.away_score,
                                'home_team': state.home_team, 'away_team': state.away_team,
                                'offense': state.offense, 'cursor': state.cursor})
            misses.extend(omitted)
        missing_games = set(games.index) - set(pos.game_id)
        misses.extend({'game_id': gid, 'checkpoint': cp, 'reason': 'no_reconstructed_possessions'}
                      for gid in sorted(missing_games) for cp in CHECKPOINTS)
        states, excluded = pd.DataFrame(records), pd.DataFrame(misses)
    else:
        possessions = load_owned_possessions(possession_file, set(games.index) & set(chosen.index), season)
        states, excluded = make_states(games, chosen, possessions, events, season)
    if season == 2024:
        states = states.loc[states.groupby('game_id').checkpoint.transform('size').eq(len(CHECKPOINTS))].copy()
        states['fold'] = states.game_id.map(games.fold)
    fields = STATE_COLUMNS + (['fold'] if season == 2024 else [])
    if states.empty or states.duplicated(STATE_KEY).any() or states[fields].isna().any().any():
        raise ValueError(f'Incomplete or duplicated states for {season}')
    work.mkdir(parents=True, exist_ok=True)
    out = work / f'states_{season}.csv'
    write_csv(out, states[fields].sort_values(['game_id', 'checkpoint']))
    write_csv(work / f'excluded_states_{season}.csv', excluded)
    write_json(out.with_suffix('.json'), {
        'season': season, 'states': len(states), 'games': int(states.game_id.nunique()),
        'outcome_labels_read': False, 'states_sha256': sha256(out),
        'input_sha256': {p.name: sha256(p) for p in (metadata, selection, possession_file)},
    })
    print(f'[STATES] {season}: {len(states):,} states in {states.game_id.nunique():,} games')
    return out


def bundle_hashes(folder):
    return {name: sha256(folder / name) for name in ('distribution.json', 'pairs.npz', 'training_games.csv')}


def forecast_cohort(work, season, *, replay=False, final_bundle=None, league=False, freeze_hash=None):
    stem = f'm2a_{season}' if league else f'predictions_{season}'
    out = work / f'{stem}.csv'
    if out.with_suffix('.json').exists():
        raise FileExistsError(f'Forecast already committed: {out}')
    base = ARCHIVE_STATES[season] if replay else work / f'states_{season}.csv'
    fields = STATE_COLUMNS + (['fold'] if season == 2024 else [])
    states = read_states(base, fields)
    if states.empty or states.duplicated(STATE_KEY).any() or not states.season.eq(season).all():
        raise ValueError(f'Invalid forecast states for {season}')
    reference = V03_HISTORY / f'predictions_{season}.csv'
    if replay:
        info = json.loads(reference.with_suffix('.json').read_text(encoding='utf-8'))
        if sha256(base) != info['states_sha256'] or sha256(reference) != info['predictions_sha256'] or len(states) != EXPECTED_STATES[season]:
            raise ValueError('Archived forecast cohort fingerprint differs')
        ratings_file = RATINGS_HOLDOUT if season == 2026 else RATINGS_HISTORICAL
        rating_manifest = ratings_file.with_suffix('.json')
        if not league:
            for name, path in (('ratings_sha256', ratings_file), ('ratings_manifest_sha256', rating_manifest)):
                if sha256(path) != info['ratings'][name]:
                    raise ValueError('Archived rating fingerprint differs')
    else:
        info = json.loads(base.with_suffix('.json').read_text(encoding='utf-8'))
        if info['states_sha256'] != sha256(base) or info['outcome_labels_read']:
            raise ValueError('Uncommitted forecast state input')
        cohort = 'holdout' if season == 2026 else 'historical'
        ratings_file = work / f'ratings_{cohort}.csv'
        if not league and sha256(ratings_file) != json.loads(ratings_file.with_suffix('.json').read_text())['ratings_sha256']:
            raise ValueError('Pregame ratings changed after generation')
    if season != 2024:
        states['fold'] = FIT_NAMES[season][0]
    if set(states.fold) != set(FIT_NAMES[season]):
        raise ValueError('Incorrect forecast folds')
    root = V03_HISTORY / 'empirical_fits' if replay else work / 'empirical_fits'
    folders = {name: root / name for name in FIT_NAMES[season]}
    if final_bundle:
        folders = {FIT_NAMES[2026][0]: final_bundle}
    elif league and not replay:
        folders = {FIT_NAMES[2025][0]: work / 'm2a/empirical_pool'}
    hashes = {name: bundle_hashes(path) for name, path in folders.items()}
    if replay and hashes != info['bundles']:
        raise ValueError('Archived empirical bundle fingerprint differs')
    if league:
        bundle = folders[FIT_NAMES[season][0]]
        fit = json.loads((bundle / 'distribution.json').read_text(encoding='utf-8'))
        if fit['fit_seasons'] != list(range(2024, season)):
            raise ValueError('League distribution uses unexpected training seasons')
        ratings = pd.DataFrame({'game_id': []})
    else:
        ratings = pd.read_csv(ratings_file, dtype={c: str for c in ('game_id', 'home_team_id', 'away_team_id')})
        ratings = ratings.loc[ratings.season.eq(season)]
    pred, moments, elapsed = simulate_cohort(states, ratings, folders, league=league)
    pred = pred.sort_values(STATE_KEY)
    col = 'p_m2a' if league else MICRO
    if not pred[col].between(0, 1).all():
        raise ValueError('Invalid simulation probabilities')
    if replay and not league:
        old = read_states(reference, STATE_COLUMNS + ['p_m2b_v03', 'm2_seed'])
        match = join_matched_states(pred, old, [c for c in STATE_COLUMNS if c not in STATE_KEY])
        if not np.allclose(match[MICRO], match.p_m2b_v03, rtol=0, atol=2e-16) or not match.m2_seed_x.eq(match.m2_seed_y).all():
            raise ValueError('Archived Monte Carlo forecasts did not reproduce')
    write_csv(out, pred)
    if not league:
        write_csv(work / f'moments_{season}.csv', moments)
    write_json(out.with_suffix('.json'), {
        'season': season, 'states': len(pred), 'games': int(pred.game_id.nunique()),
        'states_sha256': sha256(base), 'predictions_sha256': sha256(out), 'bundles': hashes,
        'outcome_labels_read': False, 'draws': DRAWS, 'freeze_sha256': freeze_hash,
        'ratings_sha256': None if league else sha256(ratings_file),
        'runtime_seconds': elapsed,
    })
    print(f'[COMMITTED] {col}, {season}: {len(pred):,} forecasts in {elapsed:.2f}s')
    return out


def main():
    parser = argparse.ArgumentParser(description='Build states or simulate M2-A/M2-B forecasts')
    add_paths(parser)
    parser.add_argument('stage', choices=['states', 'predict'])
    parser.add_argument('--season', type=int, choices=[2024, 2025, 2026], required=True)
    parser.add_argument('--league', action='store_true', help='Predict 2025 with unadjusted M2-A')
    args = parser.parse_args()
    if args.stage == 'states' and args.season != 2026 and not args.league:
        extract_states(args.data_root, args.work_dir, args.season)
    elif args.stage == 'predict' and args.season != 2026 and (not args.league or args.season == 2025):
        forecast_cohort(args.work_dir, args.season, league=args.league)
    else:
        parser.error('Use the frozen holdout runner for 2026; --league is for the 2025 prediction stage.')


if __name__ == '__main__':
    main()
