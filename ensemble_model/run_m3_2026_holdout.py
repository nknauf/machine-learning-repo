"""Commit 2026 predictions, evaluate separately, and publish verified summaries."""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from build_m2b_team_ratings import build_ratings
from m2b_simulator import bundle_hashes, extract_states, forecast_cohort
from m3_2026_core import (STATE_BOUNDARY, STATE_KEY, evaluate_equal_game, join_matched_states,
                          paired_bootstrap, predict_clock_gate, predict_ensemble, predict_m0,
                          read_states, sha256, write_csv, write_json)
from m3_live_common import (ARCHIVE_STATES, EXPECTED_STATES, FORWARD_V01, M2B_V02,
                            M3_RELEASE_V01, M3_RELEASE_V02, MICRO, RELEASE, REPORT, ROOT, STATE_COLUMNS,
                            V03_RELEASE, read_games)
from prepare_m3_2026_release import (FINAL_FIT, RELEASE_ID, fit_blends, load_json, recorded_path,
                                    source_hashes, verified_micro)
from train_m1_live import predict_m1

COLUMNS = {'M0': 'p_m0', 'M1': 'p_m1', 'M2-A': 'p_m2a', 'M2-B': 'p_m2b',
           'M3-Fixed50': 'p_fixed50', 'M3-A': 'p_m3a', 'M3-B': 'p_m3b', 'M3-C': 'p_m3c'}
PUBLISHED = {'M0': 'M0', 'M2-B': 'M2-B', 'M3-Fixed50': 'Fixed50', 'M3-A': 'M3-A', 'M3-C': 'M3-C'}
BOUNDARIES = [c for c in STATE_COLUMNS if c not in STATE_KEY]
ARCHIVE = V03_RELEASE / 'holdout_2026'
BASELINES = ROOT / 'project/reports/baselines/halftime'


def verify_release(release):
    freeze = load_json(release / 'freeze_manifest.json')
    required = {'m0_model.json', 'm1_model.joblib', 'm3a_weight.json', 'm3b_clock.json', 'm3c_model.json',
                'development_blends.json',
                *(f'm2b/{FINAL_FIT}/{k}' for k in ('distribution.json', 'pairs.npz', 'training_games.csv'))}
    if (freeze['release'] != RELEASE_ID or freeze['mode'] not in ('fresh', 'replay')
            or freeze['fit_seasons'] != [2024, 2025] or freeze['evaluation_season'] != 2026
            or freeze['script_sha256'] != source_hashes() or set(freeze['artifact_sha256']) != required
            or any(sha256(release / name) != digest for name, digest in freeze['artifact_sha256'].items())):
        raise ValueError('Invalid or modified release artifacts')
    if freeze['mode'] == 'replay' and freeze['reference_freeze_sha256'] != sha256(V03_RELEASE / 'freeze_manifest.json'):
        raise ValueError('Archived release changed after the replay freeze')
    return freeze


def validate_blends(pred):
    lo = np.minimum(pred.p_m0, pred.p_m2b) - 1e-12
    hi = np.maximum(pred.p_m0, pred.p_m2b) + 1e-12
    if (any(c == 'home_win' or 'final' in c for c in pred)
            or pred.duplicated(STATE_KEY).any()
            or not all(pred[c].between(0, 1).all() for c in COLUMNS.values())
            or not all(pred[COLUMNS[name]].between(lo, hi).all()
                       for name in ('M3-Fixed50', 'M3-A', 'M3-B', 'M3-C'))):
        raise ValueError('Invalid forecast states or ensemble probabilities')


def add_blends(frame, weight, clock, neural):
    frame['p_fixed50'] = .5 * (frame.p_m0 + frame.p_m2b)
    frame['p_m3a'] = weight * frame.p_m0 + (1 - weight) * frame.p_m2b
    frame['p_m3b'] = predict_clock_gate(frame, clock, 'p_m0', MICRO)
    frame['p_m3c'], frame['m3c_macro_gate'], _, _ = predict_ensemble(frame, neural, 'p_m0', MICRO)
    validate_blends(frame)
    return frame


def predict(release):
    freeze = verify_release(release)
    out = release / 'holdout_2026'
    commit = out / 'predictions_manifest.json'
    if commit.exists():
        raise FileExistsError('Holdout forecasts are already committed')
    data_root = ROOT / freeze['data_root']
    replay = freeze['mode'] == 'replay'
    out.mkdir(parents=True, exist_ok=True)
    freeze_hash = sha256(release / 'freeze_manifest.json')
    if replay:
        state = ARCHIVE_STATES[2026]
        games_hash = None
        if sha256(state) != freeze['holdout_states_sha256']:
            raise ValueError('Archived holdout states changed')
    else:
        state = out / 'states_2026.csv'
        if not (out / 'predictions_2026.json').exists():
            extract_states(data_root, out, 2026)
            build_ratings(data_root, out, 'holdout')
        games_hash = sha256(data_root / 'clean/halftime_base.csv')
        ratings_record = load_json(out / 'ratings_holdout.json')
        state_record = load_json(state.with_suffix('.json'))
        if (games_hash != state_record['input_sha256']['halftime_base.csv']
                or games_hash != ratings_record['input_sha256']['games']):
            raise ValueError('Holdout game metadata changed during state and rating construction')
    bundle = release / 'm2b' / FINAL_FIT
    micro_path = out / 'predictions_2026.csv'
    if not micro_path.with_suffix('.json').exists():
        forecast_cohort(out, 2026, replay=replay, final_bundle=bundle, freeze_hash=freeze_hash)
    frame, info = verified_micro(micro_path, 2026, freeze_hash)
    if (info['states_sha256'] != sha256(state)
            or info['bundles'] != {FINAL_FIT: bundle_hashes(bundle)}
            or (not replay and info['ratings_sha256'] != sha256(out / 'ratings_holdout.csv'))):
        raise ValueError('Micro forecasts differ from the frozen release or cohort')
    league_path = out / 'm2a_2026.csv'
    if not league_path.with_suffix('.json').exists():
        forecast_cohort(out, 2026, replay=replay, final_bundle=bundle, league=True, freeze_hash=freeze_hash)
    league, league_info = verified_micro(league_path, 2026, freeze_hash, probability='p_m2a')
    if (league_info['states_sha256'] != info['states_sha256']
            or league_info['bundles'] != info['bundles'] or league_info['ratings_sha256'] is not None):
        raise ValueError('League forecasts differ from the frozen release or cohort')
    frame = join_matched_states(frame, league[STATE_COLUMNS + ['p_m2a']], BOUNDARIES)
    frame['p_m0'] = predict_m0(frame, load_json(release / 'm0_model.json'))
    frame['p_m1'] = predict_m1(frame, joblib.load(release / 'm1_model.joblib'))
    weight = load_json(release / 'm3a_weight.json')['macro_weight']
    clock = load_json(release / 'm3b_clock.json')
    gate = load_json(release / 'm3c_model.json')['final_fit']
    add_blends(frame, weight, clock, gate)
    if replay:
        reference = load_json(ARCHIVE / 'predictions_manifest.json')
        if sha256(ARCHIVE / 'predictions.csv') != reference['predictions_sha256']:
            raise ValueError('Archived ensemble forecasts changed')
        published_columns = [COLUMNS[model] for model in PUBLISHED]
        old = read_states(ARCHIVE / 'predictions.csv', STATE_COLUMNS + published_columns)
        compared = join_matched_states(frame, old, BOUNDARIES)
        for col in published_columns:
            if not np.allclose(compared[col + '_x'], compared[col + '_y'], rtol=0,
                               atol=freeze['replay_tolerances']['ensemble_probability']):
                raise ValueError(f'Replayed ensemble forecasts differ: {col}')
    shutil.copyfile(state, out / 'states_outcome_blind.csv')
    write_csv(out / 'predictions.csv', frame.sort_values(STATE_KEY))
    write_json(commit, {
        'freeze_sha256': freeze_hash, 'predictions_sha256': sha256(out / 'predictions.csv'),
        'micro_manifest_sha256': sha256(micro_path.with_suffix('.json')),
        'league_manifest_sha256': sha256(league_path.with_suffix('.json')),
        'states_sha256': sha256(state), 'games_file_sha256': games_hash, 'outcome_labels_read': False,
        'states': len(frame), 'games': int(frame.game_id.nunique()),
    })
    print(f'[COMMITTED] {len(frame):,} outcome-free ensemble forecasts')


def verified_predictions(release):
    freeze = verify_release(release)
    out = release / 'holdout_2026'
    lock = load_json(out / 'predictions_manifest.json')
    paths = {'freeze_sha256': release / 'freeze_manifest.json', 'predictions_sha256': out / 'predictions.csv',
             'micro_manifest_sha256': out / 'predictions_2026.json',
             'league_manifest_sha256': out / 'm2a_2026.json', 'states_sha256': out / 'states_outcome_blind.csv'}
    if lock['outcome_labels_read'] or any(sha256(p) != lock[k] for k, p in paths.items()):
        raise ValueError('Holdout forecast commitment differs')
    micro, record = verified_micro(out / 'predictions_2026.csv', 2026, lock['freeze_sha256'])
    league, league_record = verified_micro(out / 'm2a_2026.csv', 2026, lock['freeze_sha256'],
                                          probability='p_m2a')
    frame = pd.read_csv(out / 'predictions.csv', dtype={k: str for k in ('game_id', 'cursor', 'home_team', 'away_team')})
    validate_blends(frame)
    check = join_matched_states(frame, micro[STATE_COLUMNS + [MICRO]], BOUNDARIES)
    league_check = join_matched_states(frame, league[STATE_COLUMNS + ['p_m2a']], BOUNDARIES)
    if (len(frame) != lock['states'] or frame.game_id.nunique() != lock['games']
            or not frame.season.eq(2026).all()
            or not np.allclose(check.p_m2b_x, check.p_m2b_y, atol=2e-16, rtol=0)
            or not np.allclose(league_check.p_m2a_x, league_check.p_m2a_y, atol=2e-16, rtol=0)
            or league_record['states_sha256'] != lock['states_sha256']
            or league_record['bundles'] != record['bundles']
            or league_record['ratings_sha256'] is not None
            or record['states_sha256'] != lock['states_sha256']
            or record['bundles'] != {FINAL_FIT: bundle_hashes(release / 'm2b' / FINAL_FIT)}):
        raise ValueError('Committed forecasts do not match the frozen simulation')
    return frame, lock, freeze


def archive_labels():
    fields = STATE_COLUMNS + ['home_win']
    original = read_states(ARCHIVE / 'evaluated_predictions.csv', fields)
    for prior in (M3_RELEASE_V01, M3_RELEASE_V02):
        compared = read_states(prior / 'holdout_2026/evaluated_predictions.csv', fields)
        join_matched_states(original, compared, BOUNDARIES + ['home_win'])
    if (len(original) != EXPECTED_STATES[2026] or original.game_id.nunique() != 3540
            or not original.home_win.isin([0, 1]).all()):
        raise ValueError('Invalid archived 2026 outcomes')
    return original


def evaluate(release):
    frame, lock, freeze = verified_predictions(release)
    out = release / 'holdout_2026'
    replay = freeze['mode'] == 'replay'
    if replay:
        joined = join_matched_states(frame, archive_labels(), BOUNDARIES)
        expected = load_json(ARCHIVE / 'benchmark_comparison.json')['metrics_v03']
    else:
        clean = ROOT / freeze['data_root'] / 'clean'
        if sha256(clean / 'halftime_base.csv') != lock['games_file_sha256']:
            raise ValueError('Game labels changed after forecast commitment')
        labels = read_games(clean, seasons=(2026,))
        joined = frame.merge(labels[['season', 'game_id', 'home_win']], on=['season', 'game_id'],
                             validate='many_to_one')
    if len(joined) != lock['states'] or not joined.home_win.isin([0, 1]).all():
        raise ValueError('Incomplete evaluation outcomes')
    metrics = {name: evaluate_equal_game(joined, col) for name, col in COLUMNS.items()}
    if replay:
        for model, key in PUBLISHED.items():
            score = metrics[model]
            if (score['states'] != expected[key]['states'] or score['games'] != expected[key]['games']
                    or any(abs(score[m] - expected[key][m]) > freeze['replay_tolerances']['metric']
                           for m in ('log_loss', 'brier'))):
                raise ValueError(f'Archived benchmark did not reproduce: {model}')
    fixed = joined.p_fixed50.to_numpy()
    comparisons = {name: paired_bootstrap(joined, fixed, joined[col].to_numpy(), 2000, 2026)
                   for name, col in COLUMNS.items() if col != 'p_fixed50'}
    calibration = []
    for name, col in COLUMNS.items():
        bins = np.minimum((joined[col] * 10).astype(int), 9)
        for idx, group in joined.groupby(bins):
            calibration.append({'model': name, 'bin': int(idx), 'states': len(group),
                                'mean_probability': group[col].mean(), 'observed_win_rate': group.home_win.mean()})
    write_csv(out / 'evaluated_predictions.csv', joined)
    write_csv(out / 'calibration.csv', pd.DataFrame(calibration))
    write_json(out / 'holdout_metrics.json', {
        'release': RELEASE_ID, 'mode': freeze['mode'], 'evaluation': freeze['evaluation'],
        'states': len(joined), 'games': int(joined.game_id.nunique()), 'predictions_sha256': lock['predictions_sha256'],
        'metrics': metrics, 'checkpoint_metrics': {
            str(int(cp)): {name: evaluate_equal_game(group, col) for name, col in COLUMNS.items()}
            for cp, group in joined.groupby('checkpoint')},
        'fixed50_paired_bootstrap': comparisons,
    })
    print('| Model | Log loss | Brier |')
    print('| --- | ---: | ---: |')
    for model, row in metrics.items():
        print(f'| {model} | {row["log_loss"]:.9f} | {row["brier"]:.9f} |')




def replay_development(release):
    freeze = verify_release(release)
    if freeze['mode'] != 'replay':
        raise ValueError('Archived development scoring requires a replay release')
    freeze_hash = sha256(release / 'freeze_manifest.json')
    out = release / 'development_2025'
    out.mkdir(exist_ok=True)
    league_path = out / 'm2a_2025.csv'
    if not league_path.with_suffix('.json').exists():
        forecast_cohort(out, 2025, replay=True, league=True, freeze_hash=freeze_hash)
    league, league_info = verified_micro(league_path, 2025, freeze_hash, probability='p_m2a')
    work = ROOT / freeze['work_dir']
    macro_path = work / 'macro_2025.csv'
    micro_path = work / 'predictions_2025.csv'
    history = freeze['history']['2025']
    micro, micro_info = verified_micro(micro_path, 2025)
    if (sha256(macro_path) != history['macro_sha256'] or sha256(micro_path) != history['micro_sha256']
            or league_info['states_sha256'] != micro_info['states_sha256']
            or league_info['bundles'] != history['bundles'] or league_info['ratings_sha256'] is not None):
        raise ValueError('Development forecast lineage differs from the frozen history')
    archived_m1 = REPORT / 'm3_2025_matched_v01.csv'
    reference = load_json(V03_RELEASE / 'freeze_manifest.json')
    if sha256(archived_m1) != reference['historical_inputs']['2025']['macro_sha256']:
        raise ValueError('Archived M1 forecasts changed')
    frame = join_matched_states(micro, league[STATE_COLUMNS + ['p_m2a']], BOUNDARIES)
    macro = read_states(macro_path, STATE_KEY + STATE_BOUNDARY + ['p_m0', 'home_win'])
    m1 = read_states(archived_m1, STATE_KEY + STATE_BOUNDARY + ['p_m1', 'home_win'])
    macro = join_matched_states(macro, m1, STATE_BOUNDARY + ['home_win'])
    frame = join_matched_states(frame, macro, STATE_BOUNDARY)
    if (len(frame) != EXPECTED_STATES[2025] or frame.game_id.nunique() != 4436
            or not frame.home_win.isin([0, 1]).all()):
        raise ValueError('Unexpected development cohort')
    blends = load_json(release / 'development_blends.json')
    labels = frame.pop('home_win')
    add_blends(frame, blends['macro_weight'], blends['clock'], blends['neural'])
    frame['home_win'] = labels
    path = out / 'evaluated_predictions.csv'
    write_csv(path, frame.sort_values(STATE_KEY))
    metrics = {model: evaluate_equal_game(frame, col) for model, col in COLUMNS.items()}
    published = load_json(ARCHIVE / 'benchmark_comparison.json')['development_2025']['v0.3']
    if any(abs(metrics['M2-B'][key] - published[key]) > 1e-9 for key in ('log_loss', 'brier')):
        raise ValueError('Archived 2025 joint-tilt score did not reproduce')
    write_json(out / 'development_metrics.json', {
        'season': 2025, 'freeze_sha256': freeze_hash, 'evaluated_sha256': sha256(path),
        'sources': {recorded_path(file): sha256(file) for file in
                    (macro_path, micro_path, archived_m1, league_path, league_path.with_suffix('.json'))},
        'metrics': metrics,
    })
    print('[DEVELOPMENT]', metrics)


def verified_scores(path, metrics, games, states):
    frame = read_states(path, STATE_COLUMNS + list(COLUMNS.values()) + ['home_win'])
    labels = frame.pop('home_win')
    validate_blends(frame)
    if (set(metrics) != set(COLUMNS) or len(frame) != states
            or frame.game_id.nunique() != games or not labels.isin([0, 1]).all()):
        raise ValueError(f'Incomplete scored cohort: {path}')
    frame['home_win'] = labels
    for model, column in COLUMNS.items():
        score = evaluate_equal_game(frame, column)
        if (any(score[key] != metrics[model][key] for key in ('games', 'states'))
                or any(abs(score[key] - metrics[model][key]) > 1e-12 for key in ('log_loss', 'brier'))):
            raise ValueError(f'Score differs from predictions for {model}: {path}')
    return frame


def historical_benchmarks():
    matched = REPORT / 'm3_2025_matched_v01.csv'
    frame = pd.read_csv(matched, dtype={'game_id': str, 'cursor': str})
    for model, col in (('M2-A archived league run', 'p_m2_league'),
                       ('M2-B v0.1', 'p_m2_matchup'), ('M3-Fixed50 with v0.1', 'p_m3_fixed50_m0')):
        yield '2025 Dev', model, evaluate_equal_game(frame, col), matched
    for folder, model, col in (
        ('m3_weight_v01', 'M3-A with v0.1', 'p_m3_learned_2024'),
        ('m3_clock_v01', 'M3-B with v0.1', 'p_m3b_clock'),
        ('m3_neural_v01', 'M3-C with v0.1', 'p_m3c_neural'),
    ):
        path = FORWARD_V01 / folder / '2025_exploratory_predictions.csv'
        other = pd.read_csv(path, dtype={'game_id': str, 'cursor': str})
        fields = [name for name in STATE_BOUNDARY + ['home_win'] if name in other]
        join_matched_states(frame[STATE_KEY + fields], other, fields)
        yield '2025 Dev', model, evaluate_equal_game(other, col), path
    path = M2B_V02 / 'simulator_2025/evaluation_2025_allgames_2000draws.json'
    experiment = load_json(path)
    yield '2025 Dev', 'M2-B v0.2 duration experiment', {
        **experiment['metrics']['new_duration'], 'games': experiment['games'], 'states': experiment['states']
    }, path
    for version, release in (('v0.1', M3_RELEASE_V01), ('v0.2', M3_RELEASE_V02)):
        path = release / 'holdout_2026/holdout_metrics.json'
        for model, score in load_json(path)['metrics'].items():
            if model != 'M0':
                name = f'M2-B {version}' if model == 'M2-B' else f'{model} with {version}'
                yield '2026 Holdout', name, score, path


def publish_summaries(replay_release, destination):
    from os.path import relpath

    predictions, lock, freeze = verified_predictions(replay_release)
    holdout_dir = replay_release / 'holdout_2026'
    development_dir = replay_release / 'development_2025'
    holdout_path = holdout_dir / 'holdout_metrics.json'
    development_path = development_dir / 'development_metrics.json'
    holdout = load_json(holdout_path)
    development = load_json(development_path)
    holdout_csv = holdout_dir / 'evaluated_predictions.csv'
    development_csv = development_dir / 'evaluated_predictions.csv'
    if (freeze['mode'] != 'replay' or holdout['mode'] != 'replay'
            or holdout['predictions_sha256'] != lock['predictions_sha256']
            or development['season'] != 2025 or development['freeze_sha256'] != lock['freeze_sha256']
            or development['evaluated_sha256'] != sha256(development_csv)
            or any(sha256(ROOT / path) != digest for path, digest in development['sources'].items())):
        raise ValueError('Benchmark publication requires a verified archived-cohort replay')
    evaluated = verified_scores(holdout_csv, holdout['metrics'], lock['games'], lock['states'])
    joined = join_matched_states(predictions, evaluated, BOUNDARIES)
    # Evaluation writes a second CSV, which adds one floating-point round trip.
    if any(not np.allclose(joined[col + '_x'], joined[col + '_y'], atol=np.finfo(float).eps, rtol=0)
           for col in COLUMNS.values()):
        raise ValueError('Evaluated scores differ from the committed holdout forecasts')
    verified_scores(development_csv, development['metrics'], 4436, EXPECTED_STATES[2025])
    published_path = ARCHIVE / 'benchmark_comparison.json'
    published = load_json(published_path)['metrics_v03']
    for model, key in PUBLISHED.items():
        if any(abs(holdout['metrics'][model][metric] - published[key][metric]) > 1e-9
               for metric in ('log_loss', 'brier')):
            raise ValueError(f'Published 2026 score differs for {model}')

    descriptions = {
        'M0': 'Three-feature logistic regression using margin, clock, and margin urgency.',
        'M1': 'Ten-feature logistic regression. The 2026 fit uses matched 2024–2025 states.',
        'M2-A': 'Unadjusted regulation 40-cell league distribution with deterministic simulation.',
        'M2-B': 'v0.3 exponential joint tilt using pregame efficiency and tempo ratings.',
        'M3-Fixed50': 'M3-50/50, equal weights on M0 and v0.3 M2-B.',
        'M3-A': 'Constant convex weights on M0 and v0.3 M2-B fitted by equal-game log loss.',
        'M3-B': 'Clock-dependent sigmoid weights on M0 and v0.3 M2-B with slope regularization.',
        'M3-C': 'Eight-neuron gate on M0 and v0.3 M2-B averaged over five seeded fits.',
    }
    files = dict(development['sources'])

    def record(phase, model, score, path, note=''):
        source = recorded_path(path)
        files[source] = sha256(path)
        return {'model': model, 'phase': phase, **score, 'notes': note, 'source': source}

    halftime_path = BASELINES / 'development_predictions.csv'
    predictions = pd.read_csv(halftime_path, dtype={'game_id': str})
    halftime = predictions.loc[predictions.cohort.eq('spread') & predictions.model.eq('margin_and_spread')]
    score = evaluate_equal_game(halftime, 'predicted_home_win_prob')
    score.pop('states')
    score['accuracy'] = float((halftime.predicted_home_win_prob.ge(.5) == halftime.home_win).mean())
    if score['games'] != 5436 or round(score['accuracy'], 4) != .8096:
        raise ValueError('Archived halftime benchmark did not reproduce')
    full = [record('2025 Dev', 'Halftime Baseline', score, halftime_path,
                   'Margin and pregame spread on 5,436 spread-eligible games. Accuracy was 80.96%.')]
    for phase, result, path in (('2025 Dev', development, development_csv),
                                ('2026 Holdout', holdout, holdout_csv)):
        full.extend(record(phase, model, result['metrics'][model], path, descriptions[model])
                    for model in COLUMNS)
    historical = [record(*benchmark) for benchmark in historical_benchmarks()]

    ref = ROOT / 'project/reports/reproduction_reference'
    ties = load_json(ref / 'tie_order_2024_2025.json')
    reconstruction = load_json(ref / 'possessions_2024_2025.json')
    validation = load_json(ref / 'validation_2024_2025.json')
    shift = M2B_V02 / 'interval_shift_audit/cohort_distributions.csv'
    for path in (*ref.glob('*.json'), shift, holdout_path, development_path, published_path,
                 replay_release / 'freeze_manifest.json', holdout_dir / 'predictions_manifest.json'):
        files[recorded_path(path)] = sha256(path)
    best = {metric: min(COLUMNS, key=lambda model: holdout['metrics'][model][metric])
            for metric in ('log_loss', 'brier')}
    report = {
        'taxonomy': descriptions,
        'protocol': {'title': 'Retrospective rerun on the original 2026 holdout',
                     'weighting': 'Equal weight per game and per checkpoint within each game',
                     'draws': freeze['simulation']['draws'], 'seed': freeze['simulation']['seed'],
                     'checkpoints': freeze['simulation']['checkpoints'],
                     'rating_policy': freeze['rating_policy'], 'tilt': freeze['tilt'],
                     'development_fit_seasons': [2024], 'holdout_fit_seasons': [2024, 2025]},
        'sample_sizes': {'halftime_2025_games': score['games'], 'development_states': EXPECTED_STATES[2025],
                         'development_games': 4436, 'replay_training': freeze['training_support'],
                         'holdout_states': lock['states'], 'holdout_games': lock['games']},
        'data_engineering': {'verified_reconstruction_2024_2025': reconstruction,
                             'verified_validation_2024_2025': validation, 'paired_tie_audit': ties,
                             'historical_summary': {
                                 'candidate_files_harvested': 11285,
                                 'reported_anomaly_reduction_percent': 83.2,
                                 'reported_intervals': 1032802,
                                 'provenance': 'Earlier project summary figures. Its anomaly denominator and interval cohort alignment were unverified.'},
                             'interval_selection_shift_audit': recorded_path(shift)},
        'evaluations': {phase: {row['model']: {k: v for k, v in row.items() if k not in ('model', 'phase')}
                                for row in full if row['phase'] == phase}
                        for phase in ('2025 Dev', '2026 Holdout')},
        'historical_benchmarks': historical,
        'best_2026_by_metric': best,
        'macro_weight': freeze['macro_weight'],
        'historical_holdout_metrics_reproduced': {model: holdout['metrics'][model] for model in PUBLISHED},
        'frozen_reference_sha256': freeze['reference_freeze_sha256'],
        'source_sha256': files,
    }

    def display_row(row):
        size = (f'{row["states"]} states ({row["games"]} games)' if 'states' in row
                else f'{row["games"]} games')
        return {'model_name': row['model'], 'eval_phase': row['phase'], 'eval_sample_size': size,
                'log_loss': f'{row["log_loss"]:.6f}', 'brier_score': f'{row["brier"]:.6f}',
                'key_findings_and_notes': row['notes']}

    def markdown_table(rows):
        lines = ['| Model | Phase | Sample | Log loss | Brier |', '| --- | --- | --- | ---: | ---: |']
        lines.extend(f'| {r["model_name"]} | {r["eval_phase"]} | {r["eval_sample_size"]} | '
                     f'{r["log_loss"]} | {r["brier_score"]} |' for r in rows)
        return chr(10).join(lines)

    def link(label, path):
        return f'[{label}]({Path(relpath(path.resolve(), destination.resolve())).as_posix()})'

    rows = [display_row(row) for row in full]
    table = markdown_table(rows)
    best_log, best_brier = best['log_loss'], best['brier']
    text = f"""# College basketball live win-probability benchmarks

## Matched 2025 and 2026 results

{table}

**Lowest 2026 log loss** was {holdout['metrics'][best_log]['log_loss']:.6f} ({best_log}).
**Lowest 2026 Brier score** was {holdout['metrics'][best_brier]['brier']:.6f} ({best_brier}).
In the original five-model v0.3 benchmark, M3-Fixed50 led both metrics
(0.236925 log loss and 0.075194 Brier).

The 2025 development scores use 2024 fits. The 2026 retrospective replay uses
models fitted through 2025 and the original holdout cohort. All 2026 forecasts
were committed before outcomes were joined. Each game receives equal weight,
with checkpoints averaged within a game. The halftime reference reached 80.96%
accuracy on spread-eligible games.

M2-A samples the regulation league distribution over five scoring and eight
duration buckets. M2-B v0.3 tilts the joint distribution within training-only
clock strata using point-in-time efficiency and tempo. Both use 2,000 seeded
draws per state. M3-Fixed50 is the equal-weight M3-50/50 blend. M3-A learns a
constant weight, M3-B uses a sigmoid clock gate, and M3-C averages five seeded
eight-neuron gates.

{link('2025 development metrics', development_path)} ·
{link('2026 holdout metrics', holdout_path)} ·
{link('Original v0.3 benchmark', published_path)}

## Earlier simulator versions

{markdown_table([display_row(row) for row in historical])}

## Data engineering

The paired 2024–2025 audit found **{ties['provider_order_decreases']:,}** adjacent
score decreases in provider order and **{ties['numeric_source_id_order_decreases']:,}**
after sorting tied clocks by exact numeric source ID
({ties['relative_reduction_percent']:.2f}% fewer). The verified run reconstructed
**{reconstruction['intervals']:,} intervals** across **{reconstruction['games']:,}
selected games**. Of those games, **{validation['score_conserved_games']:,}**
passed the score conservation check.

The earlier project summary reported 11,285 harvested candidate files, an 83.2%
anomaly reduction, and 1,032,802 reconstructed intervals. The original anomaly
denominator and the alignment of the interval count with the audited cohort
remain unverified. The interval-shift audit documents changes in reconstruction
eligibility between 2025 and 2026.

{link('Historical tie-order audit', ref / 'tie_order_2024_2025.json')} ·
{link('Historical reconstruction', ref / 'possessions_2024_2025.json')} ·
{link('Interval selection audit', shift)}
"""
    destination.mkdir(parents=True, exist_ok=True)
    write_csv(destination / 'project_summary_results.csv', pd.DataFrame(rows))
    write_json(destination / 'project_summary_results.json', report)
    (destination / 'project_summary_report.md').write_text(text, encoding='utf-8')
    print(table)
    print('[SUMMARIES]', destination)


def fresh_development(work):
    macro = read_states(work / 'macro_2025.csv', STATE_KEY + STATE_BOUNDARY + ['p_m0', 'home_win'])
    frame = macro
    for path, col in (('predictions_2025.csv', 'p_m2b'), ('m2a_2025.csv', 'p_m2a'),
                      ('m1_2025.csv', 'p_m1')):
        data = read_states(work / path, STATE_KEY + STATE_BOUNDARY + [col])
        frame = join_matched_states(frame, data, STATE_BOUNDARY)
    macro_train = read_states(work / 'macro_2024.csv', STATE_KEY + STATE_BOUNDARY + ['p_m0', 'home_win'])
    micro_train, _ = verified_micro(work / 'predictions_2024.csv', 2024)
    train = join_matched_states(macro_train, micro_train, STATE_BOUNDARY)
    blends = fit_blends(train)
    labels = frame.pop('home_win')
    add_blends(frame, blends['macro_weight'], blends['clock'], blends['neural'])
    frame['home_win'] = labels
    metrics = {model: evaluate_equal_game(frame, col) for model, col in COLUMNS.items()}
    write_json(work / 'development_metrics.json', {'season': 2025, 'metrics': metrics})
    print('[DEVELOPMENT]', metrics)


def main():
    from m3_live_common import REPLAY_RELEASE, WORK
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['predict', 'evaluate', 'summary', 'development'])
    parser.add_argument('--release-dir', type=Path)
    parser.add_argument('--work-dir', type=Path, default=WORK)
    parser.add_argument('--summary-dir', type=Path, default=ROOT / 'project/data')
    args = parser.parse_args()
    release = args.release_dir or (REPLAY_RELEASE if args.stage == 'summary' else RELEASE)
    if args.stage == 'predict':
        predict(release)
    elif args.stage == 'evaluate':
        evaluate(release)
    elif args.stage == 'development':
        if args.release_dir:
            replay_development(release)
        else:
            fresh_development(args.work_dir)
    else:
        publish_summaries(release, args.summary_dir)


if __name__ == '__main__':
    main()
