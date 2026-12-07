"""Fit and evaluate the retired ten-feature M1 macro model."""
import argparse

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from m3_2026_core import evaluate_equal_game, write_csv, write_json
from m3_live_common import add_paths, build_2024_training_states, build_features


def fit_m1(states):
    model = make_pipeline(StandardScaler(), LogisticRegression(C=.2, max_iter=3000))
    return model.fit(build_features(states, 'm1'), states.home_win.astype(int))


def predict_m1(states, model):
    return model.predict_proba(build_features(states, 'm1'))[:, 1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_paths(parser)
    args = parser.parse_args()
    work = args.work_dir
    train = build_2024_training_states(clean=args.data_root / 'clean', report=work)
    dev = pd.read_csv(work / 'macro_2025.csv', dtype={'game_id': str})
    model = fit_m1(train)
    dev['p_m1'] = predict_m1(dev, model)
    joblib.dump(model, work / 'm1.joblib')
    write_csv(work / 'm1_2025.csv', dev)
    metrics = evaluate_equal_game(dev, 'p_m1')
    write_json(work / 'm1_2025.json', {'features': model.feature_names_in_.tolist(), 'metrics': metrics,
                                       'deployment_status': 'Retired exploratory macro model'})
    print('[M1]', metrics)


if __name__ == '__main__':
    main()

