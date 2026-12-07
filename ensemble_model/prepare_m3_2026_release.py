"""Fit and freeze the joint-tilt M3 release from historical forecasts."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd

from build_m2_scoring_tilt import BOUNDARY_FRACTION, CLOCK_MIN, MAX_BACKTRACK, MAX_NEWTON, SCALE, TOLERANCE
from m2b_simulator import bundle_hashes, forecast_cohort
from m3_2026_core import (STATE_BOUNDARY, STATE_KEY, constant_fit, fit_clock_gate, fit_m0,
                          join_matched_states, read_states, sha256, train_network, write_json)
from m3_live_common import (ARCHIVE_STATES, CHECKPOINTS, DRAWS, EXPECTED_STATES, FIT_NAMES, MICRO,
                            RELEASE, REPLAY_RELEASE, ROOT, SEED, STATE_COLUMNS, V03_HISTORY,
                            V03_RELEASE, add_paths)
from train_m0_live import fit_macro_history
from train_m1_live import fit_m1

RELEASE_ID = 'm3-2026-joint-tilt-all-models'
FINAL_FIT = FIT_NAMES[2026][0]
SCRIPTS = ('prepare_m3_2026_release.py', 'run_m3_2026_holdout.py', 'm2b_simulator.py',
           'build_m2_scoring_tilt.py', 'build_m2b_team_ratings.py', 'm3_2026_core.py',
           'm3_live_common.py', 'prepare_m2_training.py', 'train_m0_live.py', 'train_m1_live.py')


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def source_hashes():
    return {name: sha256(Path(__file__).with_name(name)) for name in SCRIPTS}


def recorded_path(path):
    absolute = path.resolve()
    return absolute.relative_to(ROOT).as_posix() if absolute.is_relative_to(ROOT) else str(absolute)


def verified_micro(path, season, freeze_sha=None, *, probability=MICRO):
    record = load_json(path.with_suffix('.json'))
    if (record['predictions_sha256'] != sha256(path) or record['outcome_labels_read']
            or record['draws'] != DRAWS or record['freeze_sha256'] != freeze_sha
            or record['season'] != season):
        raise ValueError(f'Micro forecast commitment failed: {path}')
    frame = pd.read_csv(path, dtype={k: str for k in ('game_id', 'home_team', 'away_team', 'cursor')})
    if (len(frame) != record['states'] or frame.duplicated(STATE_KEY).any()
            or not frame.season.eq(season).all() or not frame[probability].between(0, 1).all()
            or any(c == 'home_win' or 'final' in c for c in frame)):
        raise ValueError(f'Invalid outcome-free micro forecasts: {path}')
    return frame, record


def fit_blends(states):
    weight = constant_fit(states, 'p_m0', MICRO)
    return {'macro_weight': weight,
            'clock': fit_clock_gate(states, 'p_m0', MICRO, weight),
            'neural': train_network(states, 'p_m0', MICRO, 8, .001, [11, 23, 37, 47, 59], 350)}


def freeze_release(data_root, work, release, replay):
    if release.exists():
        raise FileExistsError(f'Release already exists: {release}')
    work.mkdir(parents=True, exist_ok=True)
    archive = load_json(V03_RELEASE / 'freeze_manifest.json') if replay else None
    if replay:
        fit_macro_history(data_root, work, replay=True)
        for season in (2024, 2025):
            path = work / f'predictions_{season}.csv'
            if not path.with_suffix('.json').exists():
                forecast_cohort(work, season, replay=True)
    empirical = (V03_HISTORY / 'empirical_fits' if replay else work / 'empirical_fits')
    history, lineage, support = [], {}, {}
    for season in (2024, 2025):
        macro_path = work / f'macro_{season}.csv'
        micro_path = work / f'predictions_{season}.csv'
        macro_record = load_json(macro_path.with_suffix('.json'))
        if sha256(macro_path) != macro_record['predictions_sha256']:
            raise ValueError('Historical macro commitment changed')
        macro = read_states(macro_path, STATE_KEY + STATE_BOUNDARY + ['home_win', 'p_m0'])
        micro, record = verified_micro(micro_path, season)
        expected = {name: bundle_hashes(empirical / name) for name in FIT_NAMES[season]}
        state_path = ARCHIVE_STATES[season] if replay else work / f'states_{season}.csv'
        if (record['bundles'] != expected or record['states_sha256'] != sha256(state_path)
                or not macro.home_win.isin([0, 1]).all() or not macro.p_m0.between(0, 1).all()):
            raise ValueError('Historical forecast cohorts or fit provenance changed')
        if replay:
            if (len(micro) != EXPECTED_STATES[season]
                    or expected != archive['historical_inputs'][str(season)]['bundles']):
                raise ValueError('Archived historical forecast provenance changed')
            reference = read_states(V03_HISTORY / f'predictions_{season}.csv',
                                    STATE_COLUMNS + ['p_m2b_v03'])
            checked = join_matched_states(micro, reference, [c for c in STATE_COLUMNS if c not in STATE_KEY])
            if not np.allclose(checked[MICRO], checked.p_m2b_v03, atol=2e-16, rtol=0):
                raise ValueError('Cached replay forecasts differ from archived forecasts')
        else:
            if sha256(work / 'ratings_historical.csv') != record['ratings_sha256']:
                raise ValueError('Historical rating commitment changed')
        joined = join_matched_states(macro, micro, STATE_BOUNDARY)
        support[str(season)] = {'states': len(joined), 'games': int(joined.game_id.nunique())}
        joined['game_key'] = joined.season.astype(str) + ':' + joined.game_id
        joined['game_id'] = joined.game_key
        history.append(joined)
        lineage[str(season)] = {'macro_sha256': sha256(macro_path), 'micro_sha256': sha256(micro_path),
                                'ratings_sha256': record['ratings_sha256'], 'bundles': expected}

    states = pd.concat(history, ignore_index=True)
    m0 = fit_m0(states)
    m1 = fit_m1(states)
    blends = fit_blends(states)
    weight = blends['macro_weight']
    development_blends = fit_blends(history[0])
    final = empirical / FINAL_FIT
    if replay:
        final = V03_RELEASE / 'm2b' / FINAL_FIT
        if any(sha256(final / k) != archive['artifact_sha256'][f'm2b/{FINAL_FIT}/{k}']
               for k in bundle_hashes(final)):
            raise ValueError('Archived final empirical pool changed')
        for name in ('m0_model.json', 'm3a_weight.json', 'm3c_model.json'):
            if sha256(V03_RELEASE / name) != archive['artifact_sha256'][name]:
                raise ValueError('Archived reference model changed')
        saved = load_json(V03_RELEASE / 'm0_model.json')
        for key in ('scale_mean', 'scale_std', 'coefficients', 'intercept'):
            if not np.allclose(m0[key], saved[key], rtol=0, atol=1e-12):
                raise ValueError(f'Refitted M0 differs from archive: {key}')
        old_weight = load_json(V03_RELEASE / 'm3a_weight.json')['macro_weight']
        if abs(weight - old_weight) > 1e-7:
            raise ValueError('Refitted constant weight differs from archive')
    empirical_meta = load_json(final / 'distribution.json')
    if empirical_meta['fit_seasons'] != [2024, 2025]:
        raise ValueError('Final empirical distribution must use 2024 and 2025')
    release.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='freeze_', dir=release.parent) as scratch:
        pending = Path(scratch) / 'release'
        pending.mkdir()
        write_json(pending / 'm0_model.json', m0)
        joblib.dump(m1, pending / 'm1_model.joblib')
        write_json(pending / 'm3a_weight.json', {'macro_weight': weight, 'micro_weight': 1 - weight})
        write_json(pending / 'm3b_clock.json', blends['clock'])
        write_json(pending / 'm3c_model.json', {'final_fit': blends['neural'], 'fit_seasons': [2024, 2025]})
        write_json(pending / 'development_blends.json', {'fit_seasons': [2024], **development_blends})
        shutil.copytree(final, pending / 'm2b' / FINAL_FIT)
        artifacts = {p.relative_to(pending).as_posix(): sha256(p)
                     for p in sorted(pending.rglob('*')) if p.is_file()}
        write_json(pending / 'freeze_manifest.json', {
            'release': RELEASE_ID, 'mode': 'replay' if replay else 'fresh',
            'evaluation': 'retrospective 2026 evaluation', 'fit_seasons': [2024, 2025],
            'evaluation_season': 2026, 'artifact_sha256': artifacts, 'script_sha256': source_hashes(),
            'history': lineage, 'training_support': support, 'work_dir': recorded_path(work),
            'data_root': recorded_path(data_root), 'macro_weight': weight, 'fixed50_macro_weight': .5,
            'rating_policy': {'prior_intervals': 120, 'lag_hours': 48, 'season_carryover': 0,
                              'initial_points': 1, 'initial_seconds': 18},
            'simulation': {'draws': DRAWS, 'seed': SEED, 'checkpoints': list(CHECKPOINTS),
                           'ties': 'fair coin', 'clock': 'v0.3 collapsed 30-second clock index'},
            'tilt': {'model': 'two-moment exponential joint tilt', 'min_stratum_size': CLOCK_MIN,
                     'strata': ['clock', 'second_half', 'regulation'], 'scale': SCALE.tolist(),
                     'tolerance': TOLERANCE.tolist(), 'boundary_fraction': BOUNDARY_FRACTION,
                     'newton_iterations': MAX_NEWTON, 'max_backtracks': MAX_BACKTRACK,
                     'points': 'clock mean times offense and opposing defense ratios to league points',
                     'duration': 'clock mean times average team tempo divided by league duration',
                     'solver_fallback': ['halfway', 'baseline']},
            'empirical_fit': {k: empirical_meta[k] for k in ('fit_games', 'fit_intervals')},
            'm1': {'features': m1.feature_names_in_.tolist(), 'C': .2, 'max_iter': 3000},
            'holdout_states_sha256': archive['holdout_states_sha256'] if replay else None,
            'reference_freeze_sha256': sha256(V03_RELEASE / 'freeze_manifest.json') if replay else None,
            'replay_tolerances': {'constant_weight': 1e-7, 'ensemble_probability': 5e-8,
                                  'metric': 1e-9} if replay else None,
        })
        pending.rename(release)
    print(f'[FROZEN] {release}, {len(states):,} states, M3-A macro weight {weight:.9f}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_paths(parser)
    parser.add_argument('--replay', action='store_true')
    parser.add_argument('--release-dir', type=Path)
    args = parser.parse_args()
    release = args.release_dir or (REPLAY_RELEASE if args.replay else RELEASE)
    work = release.with_name(release.name + '_work') if args.replay else args.work_dir
    freeze_release(args.data_root, work, release, args.replay)


if __name__ == '__main__':
    main()

