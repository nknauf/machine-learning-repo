"""Verify joint-tilt mechanics and optional fresh or archived release artifacts."""
from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from build_m2_scoring_tilt import JointStratum, TOLERANCE, matchup_factors
from build_m2b_team_ratings import METADATA, SIDES, compute_snapshots
from m2b_simulator import JointEngine, clock_index
from m3_2026_core import constant_fit, fit_clock_gate, sha256
from m3_live_common import DRAWS, FIT_NAMES, FORWARD_V01, ROOT, STATE_COLUMNS, V03_HISTORY, release_seed
from run_m3_2026_holdout import (ARCHIVE, COLUMNS, PUBLISHED, load_json, verified_predictions,
                                verified_scores)


def test_rating_chronology():
    games = pd.DataFrame([
        (2024, 'a', '2023-11-01T00:00:00Z', 'H', 'A'),
        (2024, 'b', '2023-11-01T00:00:00Z', 'H', 'B'),
        (2024, 'c', '2023-11-02T23:00:00Z', 'H', 'B'),
        (2024, 'd', '2023-11-03T00:00:00Z', 'H', 'A'),
        (2025, 'e', '2024-11-03T00:00:00Z', 'H', 'A'),
    ], columns=METADATA)
    evidence = pd.DataFrame([(2024, 'a', 'H', 'A', 10, 15, 160)],
                            columns=SIDES + ['n', 'points', 'duration'])
    ratings = compute_snapshots(games, evidence).set_index('game_id')
    assert ratings.loc[['a', 'b', 'c', 'e'], 'home_off_eff_100'].eq(100).all()
    assert ratings.loc[['a', 'b', 'c', 'e'], 'home_tempo_seconds'].eq(18).all()
    assert ratings.loc['d', 'home_known_off_intervals'] == 10
    assert ratings.loc['d', 'home_off_eff_100'] > 100
    revised = evidence.assign(points=0)
    other = compute_snapshots(games, revised).set_index('game_id')
    pd.testing.assert_frame_equal(ratings.loc[['a', 'b', 'c', 'e']], other.loc[['a', 'b', 'c', 'e']])
    print('[PASS] Same-season ratings, equal tipoffs, and the 48-hour availability boundary')


def test_joint_solver():
    counts = [0] * 40
    points, seconds = [None] * 40, [None] * 40
    for cell, score, duration in ((0, 0, 2), (2, 0, 14), (16, 2, 2), (18, 2, 14)):
        counts[cell], points[cell], seconds[cell] = 10, score, duration
    fixture = {'counts': counts, 'probabilities': (np.array(counts) / 40).tolist(),
               'mean_capped_points': points, 'mean_duration_seconds': seconds}
    stratum = JointStratum(fixture, np.arange(40))
    neutral = {'home_off_eff_100': 100, 'away_def_eff_100': 100, 'home_tempo_seconds': 18,
               'away_tempo_seconds': 18, 'league_points_per_interval': 1, 'league_duration_seconds': 18}
    factors = matchup_factors(neutral, 'home', 'away')
    p, *_ = stratum.tilt(stratum.reference * factors)
    np.testing.assert_array_equal(p, stratum.full_p)
    for target in (np.array([1.2, 8.]), np.array([1., 10.]), np.array([1.2, 10.])):
        p, used, reached, projected, fallback = stratum.tilt(target)
        assert not projected and fallback == 'none'
        np.testing.assert_allclose(reached, target, rtol=0, atol=1e-8)
        assert np.isfinite(p).all() and (p >= 0).all() and np.isclose(p.sum(), 1.)
        assert (p[~stratum.support] == 0).all()
    target = np.array([8., 26.])
    first = stratum.tilt(target)
    assert first[3] and np.array_equal(first[0], stratum.tilt(target)[0])
    assert (np.abs(first[1] - first[2]) <= TOLERANCE).all()
    with patch.object(stratum, 'solve', return_value=None):
        p, _, _, _, fallback = stratum.tilt(target)
        assert fallback == 'baseline' and np.array_equal(p, stratum.full_p)
    print('[PASS] Neutral, monotonic, feasible and projected moments, support and fallback')


def test_real_state():
    from m3_live_common import RATINGS_HISTORICAL
    source = V03_HISTORY / 'predictions_2025.csv'
    types = {k: str for k in ('game_id', 'cursor', 'home_team', 'away_team')}
    row = pd.read_csv(source, nrows=1, dtype=types).iloc[0]
    ratings = pd.read_csv(RATINGS_HISTORICAL, dtype={'game_id': str})
    rating = ratings.loc[ratings.season.eq(2025) & ratings.game_id.eq(row.game_id)].iloc[0]
    eng = JointEngine(V03_HISTORY / 'empirical_fits' / FIT_NAMES[2025][0])
    kernels, _ = eng.kernels(rating, range(0, int(clock_index(row.actual_seconds)) + 1, 2))
    seed = release_seed(2025, row.game_id, row.checkpoint)
    state = {col: row[col] for col in STATE_COLUMNS}
    first, seen = eng.predict(state, kernels, DRAWS, seed)
    second, seen_two = eng.predict(state, kernels, DRAWS, seed)
    assert first == second and np.array_equal(seen, seen_two)
    assert abs(first['p_m2b'] - row.p_m2b_v03) < 2e-16
    print('[PASS] Deterministic simulation reproduces a real archived development state')


def test_archived_clock_fit():
    source = FORWARD_V01 / 'm3_forward_full/2000draws_seed2024_matchup_chunk40_limit0/predictions.csv'
    frame = pd.read_csv(source, dtype={'game_id': str})
    weight = constant_fit(frame, 'p_m0_forward', 'p_m2')
    fit = fit_clock_gate(frame, 'p_m0_forward', 'p_m2', weight)
    reference = load_json(FORWARD_V01 / 'm3_clock_v01/m3b_2024_model.json')['fit']
    for field in ('intercept', 'slope'):
        assert abs(fit[field] - reference[field]) < 1e-5
    print('[PASS] Clock-gate objective reproduces the archived coefficients')


def test_release(release):
    pred, lock, freeze = verified_predictions(release)
    folder = release / 'holdout_2026'
    record = load_json(folder / 'holdout_metrics.json')
    assert record['predictions_sha256'] == lock['predictions_sha256']
    verified_scores(folder / 'evaluated_predictions.csv', record['metrics'], lock['games'], lock['states'])
    assert set(COLUMNS.values()).issubset(pred)
    assert len(pred) == lock['states'] and not {'home_win', 'final_home_score', 'final_away_score'} & set(pred)
    if freeze['mode'] == 'replay':
        assert lock['states'] == 10599 and lock['games'] == 3540
        assert freeze['training_support'] == {'2024': {'states': 7143, 'games': 2381},
                                              '2025': {'states': 13286, 'games': 4436}}
        assert lock['states_sha256'] == freeze['holdout_states_sha256']
        assert sha256(folder / 'states_outcome_blind.csv') == lock['states_sha256']
        published = load_json(ARCHIVE / 'benchmark_comparison.json')['metrics_v03']
        for model, key in PUBLISHED.items():
            for metric in ('log_loss', 'brier'):
                assert abs(record['metrics'][model][metric] - published[key][metric]) < 1e-9
        development = release / 'development_2025'
        if development.exists():
            dev_record = load_json(development / 'development_metrics.json')
            scored = development / 'evaluated_predictions.csv'
            assert dev_record['freeze_sha256'] == lock['freeze_sha256']
            assert sha256(scored) == dev_record['evaluated_sha256']
            verified_scores(scored, dev_record['metrics'], 4436, 13286)
    print('[PASS]', freeze['mode'], 'release hashes, outcome-free forecasts, convex ensembles and evaluated results')


def test_summary(directory):
    report = load_json(directory / 'project_summary_results.json')
    table = pd.read_csv(directory / 'project_summary_results.csv', dtype=str)
    text = (directory / 'project_summary_report.md').read_text(encoding='utf-8')
    assert len(table) == 17 and not table.duplicated(['model_name', 'eval_phase']).any()
    assert set(report['evaluations']['2025 Dev']) == set(COLUMNS) | {'Halftime Baseline'}
    assert set(report['evaluations']['2026 Holdout']) == set(COLUMNS)
    for row in table.itertuples():
        score = report['evaluations'][row.eval_phase][row.model_name]
        assert row.log_loss == f'{score["log_loss"]:.6f}'
        assert row.brier_score == f'{score["brier"]:.6f}'
        assert f'| {row.model_name} | {row.eval_phase} | {row.eval_sample_size} | {row.log_loss} | {row.brier_score} |' in text
    holdout = report['evaluations']['2026 Holdout']
    for metric, model in report['best_2026_by_metric'].items():
        assert holdout[model][metric] == min(row[metric] for row in holdout.values())
    for path, expected in report['source_sha256'].items():
        assert sha256(ROOT / path) == expected
    print('[PASS] 16 model-season benchmarks and the halftime reference agree across CSV, JSON and Markdown')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release-dir', type=Path, action='append', default=[])
    parser.add_argument('--summary', action='store_true')
    parser.add_argument('--real-state', action='store_true')
    args = parser.parse_args()
    test_rating_chronology()
    test_joint_solver()
    if args.real_state:
        test_real_state()
        test_archived_clock_fit()
    for directory in args.release_dir:
        test_release(directory)
    if args.summary:
        test_summary(ROOT / 'project/data')
    print('[PASS] All selected release checks')

