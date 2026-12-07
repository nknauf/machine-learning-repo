"""Fit the three-feature M0 and the historical halftime baseline."""
from __future__ import annotations

import argparse
from datetime import timedelta

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from m3_2026_core import (STATE_KEY, evaluate_equal_game, fit_m0, predict_m0, read_states,
                          sha256, write_csv, write_json)
from m3_live_common import (ARCHIVE_STATES, COHORTS, MATCHED_2025, REPORT, V03_RELEASE,
                            add_paths, build_2024_training_states, read_games)


def fit_macro_history(data_root, work, *, replay=False):
    clean = data_root / 'clean'
    if replay:
        raw = REPORT / 'train_states_2024.csv'
        from m3_live_common import FORWARD_V01, RATINGS_HISTORICAL
        import json
        record = json.loads((FORWARD_V01 / 'states_2024_forward_manifest.json').read_text())
        if sha256(raw) != record['source_states_sha256']:
            raise ValueError('Archived M0 training states changed')
        train = pd.read_csv(raw, dtype={'game_id': str})
        saved_sources = {2024: ARCHIVE_STATES[2024], 2025: MATCHED_2025}
        freeze = json.loads((V03_RELEASE / 'freeze_manifest.json').read_text())
        for season, file in saved_sources.items():
            if sha256(file) != freeze['historical_inputs'][str(season)]['macro_sha256']:
                raise ValueError(f'Archived model inputs changed: {season}')
        key = ['season', 'game_id']
        if sha256(RATINGS_HISTORICAL) != freeze['ratings']['historical']['ratings_sha256']:
            raise ValueError('Archived M0 tipoffs changed')
        tipoffs = pd.read_csv(RATINGS_HISTORICAL, usecols=key + ['tipoff_utc'],
                              dtype={'game_id': str})
        train = train.merge(tipoffs.loc[tipoffs.season.eq(2024)], on=key, validate='many_to_one')
    else:
        train = build_2024_training_states(clean=clean, report=work)
        games = read_games(clean, seasons=(2024, 2025))
        train = train.merge(games[['season', 'game_id', 'tipoff_utc']],
                            on=['season', 'game_id'], validate='many_to_one')
    train['game_key'] = train.game_id
    if (train.empty or not train.season.eq(2024).all() or not train.home_win.isin([0, 1]).all()):
        raise ValueError('Invalid M0 training data')
    times = pd.to_datetime(train.tipoff_utc, utc=True)
    for season in (2024, 2025):
        source = saved_sources[season] if replay else work / f'states_{season}.csv'
        fields = STATE_KEY + ['cursor', 'actual_seconds', 'home_score', 'away_score']
        if season == 2024:
            fields.append('fold')
        if replay:
            fields += ['home_win', 'p_m0_forward' if season == 2024 else 'p_m0']
        states = read_states(source, fields)
        if not replay:
            states = states.merge(games[['season', 'game_id', 'home_win']],
                                  on=['season', 'game_id'], validate='many_to_one')
        if season == 2024:
            predictions = pd.Series(index=states.index, dtype=float)
            for fold, (start, _) in COHORTS.items():
                cutoff = pd.Timestamp(start, tz='UTC') - timedelta(hours=48)
                eligible = train.loc[times.le(cutoff)]
                target = states.loc[states.fold.eq(fold)]
                if not set(eligible.game_id).isdisjoint(target.game_id):
                    raise ValueError(f'M0 cutoff overlaps its target games for {fold}')
                predictions.loc[target.index] = predict_m0(target, fit_m0(eligible))
            if replay and not np.allclose(predictions, states.p_m0_forward, rtol=0, atol=1e-10):
                raise ValueError('Archived M0 cutoff forecasts did not reproduce')
            # Keep the recorded historical probabilities after checking the refit.
            states['p_m0'] = states.pop('p_m0_forward') if replay else predictions
        elif not replay:
            states['p_m0'] = predict_m0(states, fit_m0(train))
        else:
            refit = predict_m0(states, fit_m0(train))
            if not np.allclose(refit, states.p_m0, rtol=0, atol=1e-10):
                raise ValueError('Archived M0 development forecasts did not reproduce')
        if not states.p_m0.between(0, 1).all():
            raise ValueError('Missing valid historical M0 predictions')
        path = work / f'macro_{season}.csv'
        write_csv(path, states)
        write_json(path.with_suffix('.json'), {'source_sha256': sha256(source),
                                               'predictions_sha256': sha256(path),
                                               'metrics': evaluate_equal_game(states, 'p_m0')})
        print('[M0]', season, len(states))


def fit_halftime(data_root, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_auc_score

    clean = data_root / 'clean'
    base = read_games(clean, seasons=(2024, 2025))
    games = {2024: base.loc[base.season.eq(2024)], 2025: base.loc[base.season.eq(2025)]}
    # Spread eligibility comes from the score-validated metadata export.
    fields = ['season', 'game_id', 'espn_bet_spread']
    spread = pd.read_csv(clean / 'halftime_spread.csv', dtype={'game_id': str}, usecols=fields)
    spread = base.merge(spread, on=['season', 'game_id'], validate='one_to_one')
    spread = spread.dropna(subset=['espn_bet_spread'])
    cohorts = {'base': { 'constant': (), 'margin_only': ('halftime_margin',)},
               'spread': {'constant': (), 'margin_only': ('halftime_margin',),
                          'spread_only': ('espn_bet_spread',),
                          'margin_and_spread': ('halftime_margin', 'espn_bet_spread')}}
    out.mkdir(parents=True, exist_ok=True)
    pred, metrics, calibration = [], [], []
    for name, variants in cohorts.items():
        train = games[2024] if name == 'base' else spread.loc[spread.season.eq(2024)]
        dev = games[2025] if name == 'base' else spread.loc[spread.season.eq(2025)]
        for model, features in variants.items():
            if features:
                reg = make_pipeline(StandardScaler(), LogisticRegression(C=1., max_iter=2000))
                reg.fit(train[list(features)], train.home_win)
                prob = reg.predict_proba(dev[list(features)])[:, 1]
                if model == 'margin_and_spread':
                    joblib.dump(reg, out / 'halftime.joblib')
            else:
                prob = np.full(len(dev), train.home_win.mean())
            values = dev[['season', 'game_id', 'home_win']].assign(
                cohort=name, model=model, predicted_home_win_prob=prob)
            pred.append(values)
            score = evaluate_equal_game(values, 'predicted_home_win_prob')
            metrics.append({'cohort': name, 'model': model, 'games': len(dev),
                            'brier_score': score['brier'], 'log_loss': score['log_loss'],
                            'accuracy': float(((prob >= .5) == dev.home_win).mean()),
                            'roc_auc': float(roc_auc_score(dev.home_win, prob))})
            bins = np.minimum((prob * 10).astype(int), 9)
            for index, group in values.groupby(bins):
                mean, actual = group.predicted_home_win_prob.mean(), group.home_win.mean()
                calibration.append({'cohort': name, 'model': model, 'bin': int(index),
                                    'bin_lower': index / 10, 'bin_upper': (index + 1) / 10,
                                    'games': len(group), 'mean_prediction': mean, 'actual_win_rate': actual,
                                    'calibration_error': actual - mean})
    for name in cohorts:
        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1], linestyle='--', color='gray')
        series = pd.DataFrame(calibration)
        for model, group in series.loc[series.cohort.eq(name)].groupby('model'):
            ax.plot(group.mean_prediction, group.actual_win_rate, marker='o', label=model.replace('_', ' '))
        ax.set(xlabel='Mean forecast', ylabel='Observed win rate', title=f'2025 halftime calibration ({name})')
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / f'{name}_calibration.png')
        plt.close(fig)
        fig, ax = plt.subplots()
        scores = [row for row in metrics if row['cohort'] == name]
        ax.bar([row['model'].replace('_', '\n') for row in scores], [row['brier_score'] for row in scores])
        ax.set(ylabel='Brier score', title=f'2025 halftime comparison ({name})')
        fig.tight_layout()
        fig.savefig(out / f'{name}_brier_comparison.png')
        plt.close(fig)
    for name, data in (('predictions', pd.concat(pred)), ('metrics', pd.DataFrame(metrics)),
                       ('calibration', pd.DataFrame(calibration))):
        write_csv(out / f'development_{name}.csv', data)
    print('[HALFTIME]', next(row for row in metrics if row['model'] == 'margin_and_spread'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_paths(parser)
    args = parser.parse_args()
    fit_macro_history(args.data_root, args.work_dir)
    fit_halftime(args.data_root, args.work_dir / 'halftime')


if __name__ == '__main__':
    main()

