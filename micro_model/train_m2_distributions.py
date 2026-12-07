"""Fit a transparent M2-A empirical joint points/duration baseline.

Run from repository root:
  python project/scripts/train_m2_distributions.py --test
  python project/scripts/train_m2_distributions.py

Uses 2024 for fitting and 2025 for holdout evaluation. Duration is an
EVENT-CLOCK UPPER BOUND, not an exact possession duration.
"""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from build_m2_scoring_tilt import save_bundle
from m3_live_common import add_paths
from prepare_m2_training import load_joint_intervals

DATA_DIR = Path('project/basketball_data/clean/events/m2_training')
SCORING_FILE = DATA_DIR / 'm2_scoring.csv'
DURATION_FILE = DATA_DIR / 'm2_duration.csv'
OUTPUT_DIR = DATA_DIR / 'models'
TRAIN_SEASONS = {'2024'}
TEST_SEASONS = {'2025'}
DURATION_EDGES = (5, 10, 15, 20, 25, 30, 45)
ALPHA = 1.0  # Laplace smoothing on the JOINT cells
MAX_POINTS = 4  # 4 means 4+; rare exact outcomes must be handled separately later


def key(row):
    return (row['season'], row['game_id'], row['candidate_id'], row['possession_number'])


def parse_points(value):
    x = float(value)
    if not math.isfinite(x) or x < 0 or not x.is_integer():
        raise ValueError('Invalid offensive points: ' + str(value))
    return min(int(x), MAX_POINTS)


def parse_duration(value):
    x = float(value)
    if not math.isfinite(x) or x < 0:
        raise ValueError('Invalid duration: ' + str(value))
    return x


def duration_bucket(seconds):
    for index, edge in enumerate(DURATION_EDGES):
        if seconds < edge:
            return index
    return len(DURATION_EDGES)


def duration_label(index):
    if index == 0:
        return '0-<5'
    if index == len(DURATION_EDGES):
        return '45+'
    return f'{DURATION_EDGES[index-1]}-<{DURATION_EDGES[index]}'


def read_scoring(path):
    """Read only scoring-eligible rows, preserving the interval identity."""
    result = {}
    with path.open(newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            k = key(row)
            if k in result:
                raise ValueError(f'Duplicate scoring interval: {k}')
            result[k] = parse_points(row['points_offense'])
    return result


def read_joint(scoring_path, duration_path):
    """Keep intervals eligible for BOTH scoring and duration."""
    scores = read_scoring(scoring_path)
    seen = set()
    counts = defaultdict(Counter)
    matched = 0
    with duration_path.open(newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            k = key(row)
            if k in seen:
                raise ValueError(f'Duplicate duration interval: {k}')
            seen.add(k)
            if k not in scores:
                continue
            cell = (scores[k], duration_bucket(parse_duration(row['duration_upper_bound_seconds'])))
            counts[row['season']][cell] += 1
            matched += 1
    return counts, {'scoring_rows': len(scores), 'duration_rows': len(seen), 'joint_rows': matched}


def fit(counts):
    """Add one pseudocount to each cell so no valid cell has zero probability."""
    cells = [(p, d) for p in range(MAX_POINTS + 1) for d in range(len(DURATION_EDGES) + 1)]
    total = sum(counts.values()) + ALPHA * len(cells)
    return {cell: (counts[cell] + ALPHA) / total for cell in cells}


def score_model(probabilities, counts):
    """Average held-out negative log-likelihood; lower is better."""
    n = sum(counts.values())
    return None if n == 0 else -sum(v * math.log(probabilities[cell]) for cell, v in counts.items()) / n


def marginal(probabilities, dimension):
    out = Counter()
    for (points, duration), probability in probabilities.items():
        out[points if dimension == 'points' else duration] += probability
    return out


def run(scoring_file, duration_file, output_dir):
    by_season, coverage = read_joint(scoring_file, duration_file)
    train = Counter()
    test = Counter()
    for season, values in by_season.items():
        if season in TRAIN_SEASONS:
            train.update(values)
        elif season in TEST_SEASONS:
            test.update(values)
    if not train or not test:
        raise ValueError('Need nonempty 2024 training and 2025 holdout intervals. Check season labels.')
    probabilities = fit(train)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / 'm2_joint_probabilities.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['points_bucket', 'duration_bucket', 'probability', 'train_count'])
        for (points, duration), prob in sorted(probabilities.items()):
            writer.writerow([f'{points}+' if points == MAX_POINTS else str(points),
                             duration_label(duration), f'{prob:.12f}', train[(points, duration)]])
    point_probs = marginal(probabilities, 'points')
    duration_probs = marginal(probabilities, 'duration')
    summary = {
        'model': 'M2-A joint empirical categorical baseline',
        'train_seasons': sorted(TRAIN_SEASONS), 'test_seasons': sorted(TEST_SEASONS),
        'training_joint_intervals': sum(train.values()),
        'holdout_joint_intervals': sum(test.values()),
        'input_coverage': coverage,
        'holdout_mean_negative_log_likelihood': round(score_model(probabilities, test), 6),
        'training_mean_negative_log_likelihood': round(score_model(probabilities, train), 6),
        'point_probabilities': {f'{p}+' if p == MAX_POINTS else str(p): round(point_probs[p], 6)
                                for p in range(MAX_POINTS + 1)},
        'duration_probabilities': {duration_label(d): round(duration_probs[d], 6)
                                   for d in range(len(DURATION_EDGES) + 1)},
        'warnings': [
            'Duration is an event-clock upper bound, not exact elapsed possession time.',
            '4+ is a capped point bucket; simulation needs an explicit tail rule.',
            'Only intervals eligible for both outcomes are used; selection bias is possible.',
            'These are reconstructed possession intervals, not independently verified NCAA possessions.',
            '2025 is holdout data and is not used to fit probabilities.',
            'This is a league-wide baseline, not yet team-, opponent-, or state-conditioned.',
        ],
    }
    (output_dir / 'm2_model_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


def test():
    assert duration_bucket(0) == 0
    assert duration_bucket(5) == 1
    assert duration_bucket(45) == 7
    assert parse_points('5') == 4
    counts = Counter({(0, 0): 3, (2, 2): 2})
    model = fit(counts)
    assert abs(sum(model.values()) - 1) < 1e-10
    assert model[(0, 0)] > model[(2, 2)] > model[(1, 1)]
    assert score_model(model, counts) > 0
    print('All tests passed.')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--test', action='store_true')

    add_paths(parser)
    args = parser.parse_args()
    if args.test:
        test()
        return
    events = args.data_root / 'clean/events'
    training = events / 'm2_training'
    out = args.work_dir / 'm2a'
    run(training / 'm2_scoring.csv', training / 'm2_duration.csv', out)
    eligible = load_joint_intervals(training, events / 'possessions/possessions.csv',
                                    args.data_root / 'clean/halftime_base.csv', seasons=(2024,))
    save_bundle(out / 'empirical_pool', eligible, {'league_only': True})


if __name__ == '__main__':
    main()
