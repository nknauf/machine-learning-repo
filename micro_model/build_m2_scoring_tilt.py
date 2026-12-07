"""Construct empirical scoring-duration bundles and solve the M2-B joint tilt."""
from __future__ import annotations

import argparse
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull, QhullError
from scipy.special import logsumexp

from m3_2026_core import sha256, write_csv, write_json
from m3_live_common import COHORTS, add_paths
from prepare_m2_training import load_joint_intervals

BUNDLE_FILES = ('distribution.json', 'pairs.npz', 'training_games.csv')
CLOCKS = tuple(range(0, 41, 2))
CLOCK_MIN = 1000
SCALE = np.array([1., 20.])
TOLERANCE = np.array([1e-8, 1e-6])
BOUNDARY_FRACTION = .99
MAX_NEWTON = 50
MAX_BACKTRACK = 24
WORKERS = 6


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def clock_index(seconds):
    return np.minimum(np.rint(np.floor(np.asarray(seconds) / 30) + .5).astype(int), 40)


def save_bundle(folder, train, provenance):
    games = train[['season', 'game_id']].drop_duplicates().sort_values(['season', 'game_id'])
    if train.empty or not games.season.isin([2024, 2025]).all():
        raise ValueError(f'Empty or temporally invalid empirical training support: {folder}')
    cells = train.score_bucket.to_numpy(int) * 8 + train.duration_bucket.to_numpy(int)
    points = train.points_offense.to_numpy(np.int16)
    seconds = train.duration_upper_bound_seconds.to_numpy(np.float32)
    order = np.argsort(cells, kind='stable')
    clock = clock_index(np.clip(train.start_clock.to_numpy(float), 0, 1200))
    second = train.period.to_numpy() == 2
    masks = {'regulation': np.ones(len(train), dtype=bool)}
    if not provenance.get('league_only'):
        masks.update({str(i): second & (clock == i) for i in CLOCKS})
        masks['second_half'] = second
    strata, pool_index = {}, {}
    for key, mask in masks.items():
        indices = order[mask[order]]
        cell = cells[indices]
        count = np.bincount(cell, minlength=40)
        total = len(cell)
        capped = np.bincount(cell, weights=np.minimum(points[indices], 4), minlength=40)
        duration = np.bincount(cell, weights=seconds[indices], minlength=40)
        strata[key] = {
            'observations': total, 'counts': count.tolist(),
            'probabilities': (count / max(total, 1)).tolist(),
            'mean_capped_points': [float(capped[i] / n) if n else None for i, n in enumerate(count)],
            'mean_duration_seconds': [float(duration[i] / n) if n else None for i, n in enumerate(count)],
        }
        pool_index[key] = indices.astype(np.int32)

    folder.mkdir(parents=True)
    write_csv(folder / 'training_games.csv', games)
    np.savez_compressed(folder / 'pairs.npz', points=points, seconds=seconds, **pool_index)
    write_json(folder / 'distribution.json', {
        'model': 'm2b-joint', 'fit_seasons': sorted(map(int, games.season.unique())),
        'fit_games': len(games), 'fit_intervals': len(train), 'strata': strata,
        'training_games_sha256': sha256(folder / 'training_games.csv'),
        'pairs_sha256': sha256(folder / 'pairs.npz'),
        **provenance,
    })


class JointStratum:
    def __init__(self, info, indices):
        self.count = np.asarray(info['counts'], dtype=int)
        self.full_p = np.asarray(info['probabilities'], dtype=float)
        self.indices = indices
        self.offset = np.r_[0, self.count.cumsum()[:-1]]
        self.support = self.count > 0
        if (self.count.shape != (40,) or self.count.sum() != len(indices)
                or (len(indices) and not np.array_equal(self.full_p, self.count / len(indices)))):
            raise ValueError('Inconsistent empirical distribution')
        self.n = len(indices)
        self.moments = np.column_stack([np.asarray(info[key], dtype=float)[self.support]
                                        for key in ('mean_capped_points', 'mean_duration_seconds')])
        self.p = self.full_p[self.support]
        self.reference = self.p @ self.moments
        self.x = (self.moments - self.reference) / SCALE
        self.logp = np.log(self.p)
        self.hull = None
        if len(self.p) >= 3:
            try:
                self.hull = ConvexHull(self.x).equations
            except QhullError:
                pass

    def solve(self, target):
        theta = np.zeros(2)
        for _ in range(MAX_NEWTON):
            logq = self.logp + self.x @ theta
            normalizer = logsumexp(logq)
            q = np.exp(logq - normalizer)
            mean = q @ self.x
            error = mean - target
            if (np.abs(error * SCALE) <= TOLERANCE).all():
                return q
            centered = self.x - mean
            hessian = (centered.T * q) @ centered
            try:
                step = np.linalg.solve(hessian, error)
            except np.linalg.LinAlgError:
                return None
            slope = float(error @ step)
            if not np.isfinite(slope) or slope <= 0:
                return None
            objective = normalizer - theta @ target
            for cut in range(MAX_BACKTRACK):
                fraction = .5 ** cut
                proposal = theta - fraction * step
                new = logsumexp(self.logp + self.x @ proposal) - proposal @ target
                if np.isfinite(new) and new <= objective - 1e-4 * fraction * slope + 1e-15:
                    theta = proposal
                    break
            else:
                return None
        return None

    def tilt(self, requested):
        if not np.isfinite(requested).all() or self.hull is None:
            raise ValueError('Invalid matchup target or degenerate empirical support')
        target = (requested - self.reference) / SCALE
        slope = self.hull[:, :2] @ target
        outward = slope > 0
        boundary = np.min(-self.hull[outward, 2] / slope[outward], initial=np.inf)
        projected = boundary <= 1. + 1e-12
        adjusted = target * (BOUNDARY_FRACTION * boundary) if projected else target
        fallback = 'none'
        if (np.abs(adjusted * SCALE) <= TOLERANCE).all():
            q = self.p
        else:
            q = self.solve(adjusted)
            if q is None:
                adjusted = .5 * adjusted
                q = self.solve(adjusted)
                fallback = 'halfway'
            if q is None:
                adjusted = np.zeros(2)
                q = self.p
                fallback = 'baseline'
        full = np.zeros(40)
        full[self.support] = q
        achieved = q @ self.moments
        adjusted_raw = self.reference + adjusted * SCALE
        if (not np.isfinite(full).all() or (full < 0).any() or not np.isclose(full.sum(), 1., atol=1e-12, rtol=0)
                or (np.abs(achieved - adjusted_raw) > TOLERANCE * 1.01).any()):
            raise ValueError('Tilt did not realize the supported moments')
        return full, adjusted_raw, achieved, bool(projected), fallback


def matchup_factors(rating, offense, defense):
    league_points = float(rating['league_points_per_interval'])
    league_duration = float(rating['league_duration_seconds'])
    values = np.array([float(rating[offense + '_off_eff_100']), float(rating[defense + '_def_eff_100']),
                       float(rating['home_tempo_seconds']), float(rating['away_tempo_seconds']),
                       league_points, league_duration])
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError('Invalid pregame ratings')
    # Bound only unrepresentably large float ratios. Such targets still lie
    # far beyond the empirical hull and go through the recorded projection.
    off, de, home, away, _, _ = values
    with np.errstate(over='ignore', divide='ignore'):
        point_factor = (off / 100 / league_points) * (de / 100 / league_points)
        tempo_factor = (home / 2 + away / 2) / league_duration
    return np.minimum([point_factor, tempo_factor], 1e100)



def build_bundles(data_root, work):
    clean = data_root / 'clean'
    events = clean / 'events'
    training = events / 'm2_training'
    games = clean / 'halftime_base.csv'
    possessions = events / 'possessions/possessions.csv'
    output = work / 'empirical_fits'
    if output.exists():
        raise FileExistsError(f'Choose a new work directory: {output}')
    source = {p.name: sha256(p) for p in
              (games, possessions, training / 'm2_scoring.csv', training / 'm2_duration.csv')}
    intervals = load_joint_intervals(training, possessions, games)
    intervals = intervals.loc[intervals.period.isin([1, 2]) & intervals.start_clock.between(0, 2400)]
    historical = intervals.loc[intervals.season.eq(2024)]
    tipoffs = pd.to_datetime(historical.tipoff_utc, utc=True)
    work.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='empirical_', dir=work) as scratch:
        target = Path(scratch) / 'fits'
        for fold, (begin, _) in COHORTS.items():
            cutoff = pd.Timestamp(begin, tz='UTC') - timedelta(hours=48)
            save_bundle(target / fold, historical.loc[tipoffs.le(cutoff)],
                        {'fold': fold, 'cutoff_utc': cutoff.isoformat(), 'input_sha256': source})
        save_bundle(target / 'full_2024', historical, {'input_sha256': source})
        save_bundle(target / 'full_2024_2025', intervals, {'input_sha256': source})
        target.rename(output)
    print('[EMPIRICAL]', output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_paths(parser)
    args = parser.parse_args()
    build_bundles(args.data_root, args.work_dir)


if __name__ == '__main__':
    main()
