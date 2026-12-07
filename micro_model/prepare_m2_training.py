"""Filter validated CBBD possession intervals into M2-B modeling datasets.

Run from the repository root:
    python project/scripts/prepare_m2_training.py
    python project/scripts/prepare_m2_training.py --test

This prepares candidate observations, NOT independently verified NCAA possessions.
A filtered scoring sample may underrepresent free throws and late-game situations.
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from m3_2026_core import EDGES

# Edit these paths if your project structure differs.
POSSESSIONS_FILE = Path("project/basketball_data/clean/events/possessions/possessions.csv")
VALIDATION_FILE = Path("project/basketball_data/clean/events/validation/validation_audit.csv")
OUTPUT_DIR = Path("project/basketball_data/clean/events/m2_training")

# Explicitly avoid training on intervals whose reconstruction is questionable.
SCORING_BLOCKED_ISSUES = {
    "free_throw_trip_unresolved", "made_basket_and_one_unresolved",
    "score_on_opponent_possession", "both_teams_scored",
    "score_on_non_scoring_event", "home_score_actor_mismatch",
    "away_score_actor_mismatch", "missing_or_invalid_score_delta",
    "scoring_on_unknown_offense", "opponent_action_inferred",
    "retained_possession_possible", "free_throw_actor_mismatch",
}
DURATION_BLOCKED_ISSUES = {
    "invalid_clock_span", "boundary_order_corrected",
    "opponent_action_inferred", "retained_possession_possible",
}

SCORING_COLUMNS = [
    "season", "game_id", "candidate_id", "possession_number", "period",
    "offense_team_id", "points_offense", "duration_upper_bound_seconds",
    "start_reason", "end_reason", "issues",
]
DURATION_COLUMNS = [
    "season", "game_id", "candidate_id", "possession_number", "period",
    "offense_team_id", "duration_upper_bound_seconds", "points_offense",
    "start_reason", "end_reason", "issues",
]
AUDIT_COLUMNS = [
    "season", "game_id", "candidate_id", "game_accepted", "game_reason",
    "intervals", "scoring_kept", "duration_kept",
    "scoring_excluded", "duration_excluded",
]


def truth(value):
    """Read CSV boolean fields safely; bool('False') is incorrectly True."""
    return str(value).strip().lower() in {"true", "1", "yes"}


def game_key(row):
    """Identify a game and selected event candidate without losing ID precision."""
    return (str(row["season"]).strip(), str(row["game_id"]).strip(),
            str(row["candidate_id"]).strip())


def load_validation(path):
    """Build an allowlist of games that passed BOTH validation checks."""
    decisions = {}
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            key = game_key(row)
            if key in decisions:
                raise ValueError(f"Duplicate validation game/candidate: {key}")
            reasons = []
            if not truth(row["game_score_conserved"]):
                reasons.append("score_not_conserved")
            if not truth(row["game_structure_clean"]):
                reasons.append("structure_not_clean")
            decisions[key] = (not reasons, ";".join(reasons) or "passed")
    return decisions


def interval_decisions(row):
    """Apply separate, conservative eligibility rules for scoring and duration."""
    flags = set(filter(None, str(row.get("issues", "")).split(";")))
    ownership = truth(row["ownership_eligible"])
    scoring = (ownership and truth(row["scoring_eligible"])
               and not flags.intersection(SCORING_BLOCKED_ISSUES))
    duration = (ownership and truth(row["duration_eligible"])
                and not flags.intersection(DURATION_BLOCKED_ISSUES))

    # A valid points label must be a nonnegative integer.
    try:
        points = float(row["points_offense"])
        scoring = scoring and points >= 0 and points.is_integer()
    except (ValueError, TypeError):
        scoring = False

    # Zero and negative elapsed times are not usable duration observations.
    try:
        seconds = float(row["duration_upper_bound_seconds"])
        duration = duration and seconds > 0
    except (ValueError, TypeError):
        duration = False
    return scoring, duration


def write_subset(writer, row, columns):
    """Write only the fields required by a downstream modeling dataset."""
    writer.writerow({name: row.get(name, "") for name in columns})


def prepare(possessions_path, validation_path, output_dir, seasons=None):
    """Stream possessions by game; filter, write outputs, and summarize exclusions."""
    validation = load_validation(validation_path)
    if seasons:
        validation = {k: v for k, v in validation.items() if int(k[0]) in seasons}
    output_dir.mkdir(parents=True, exist_ok=True)
    totals = Counter()
    rejected = Counter()
    seen = set()
    current_key = None
    current_stats = None

    with (possessions_path.open(newline="", encoding="utf-8") as source,
          (output_dir / "m2_scoring.csv").open("w", newline="", encoding="utf-8") as sf,
          (output_dir / "m2_duration.csv").open("w", newline="", encoding="utf-8") as df,
          (output_dir / "m2_game_audit.csv").open("w", newline="", encoding="utf-8") as af):
        reader = csv.DictReader(source)
        scoring_writer = csv.DictWriter(sf, fieldnames=SCORING_COLUMNS)
        duration_writer = csv.DictWriter(df, fieldnames=DURATION_COLUMNS)
        audit_writer = csv.DictWriter(af, fieldnames=AUDIT_COLUMNS)
        for writer in (scoring_writer, duration_writer, audit_writer):
            writer.writeheader()

        def flush_game():
            """Record counts for the previous game, including excluded intervals."""
            if current_stats is not None:
                audit_writer.writerow(current_stats)

        for row in reader:
            key = game_key(row)
            if seasons and int(key[0]) not in seasons:
                continue
            if key != current_key:
                flush_game()
                if key in seen:
                    raise ValueError(f"Possession rows are not grouped by game: {key}")
                seen.add(key)
                current_key = key
                accepted, reason = validation.get(key, (False, "missing_validation"))
                current_stats = {
                    "season": key[0], "game_id": key[1], "candidate_id": key[2],
                    "game_accepted": accepted, "game_reason": reason,
                    "intervals": 0, "scoring_kept": 0, "duration_kept": 0,
                    "scoring_excluded": 0, "duration_excluded": 0,
                }
                totals["games_with_intervals"] += 1
                totals["accepted_games_with_intervals"] += int(accepted)
                rejected[reason] += int(not accepted)

            totals["total_intervals"] += 1
            current_stats["intervals"] += 1
            accepted = current_stats["game_accepted"]
            scoring, duration = interval_decisions(row) if accepted else (False, False)
            if scoring:
                write_subset(scoring_writer, row, SCORING_COLUMNS)
                current_stats["scoring_kept"] += 1
                totals["scoring_intervals"] += 1
            else:
                current_stats["scoring_excluded"] += 1
                totals["scoring_excluded"] += 1
            if duration:
                write_subset(duration_writer, row, DURATION_COLUMNS)
                current_stats["duration_kept"] += 1
                totals["duration_intervals"] += 1
            else:
                current_stats["duration_excluded"] += 1
                totals["duration_excluded"] += 1
        flush_game()

    totals["validation_games"] = len(validation)
    totals["validation_games_without_intervals"] = len(validation) - len(seen)
    totals["validated_accepted_games"] = sum(ok for ok, _ in validation.values())
    summary = {
        "counts": dict(totals),
        "rejected_game_reasons_with_intervals": dict(rejected),
        "notes": [
            "Outputs are candidate reconstructed intervals, not verified NCAA possessions.",
            "Filtering ambiguous free throws may bias points-per-possession distributions.",
            "Do not treat duration_upper_bound_seconds as an exact elapsed time.",
            "Split chronologically by game date/season before fitting any parameters.",
        ],
    }
    (output_dir / "m2_preparation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Outputs: {output_dir}")


def test():
    """Check eligibility parsing and game acceptance without external files."""
    base = {
        "ownership_eligible": "True", "scoring_eligible": "True",
        "duration_eligible": "True", "points_offense": "2",
        "duration_upper_bound_seconds": "14", "issues": "",
    }
    assert interval_decisions(base) == (True, True)
    assert interval_decisions({**base, "scoring_eligible": "False"}) == (False, True)
    assert interval_decisions({**base, "issues": "free_throw_trip_unresolved"}) == (False, True)
    assert interval_decisions({**base, "duration_upper_bound_seconds": "0"}) == (True, False)
    assert interval_decisions({**base, "points_offense": ""}) == (False, True)
    assert truth("False") is False and truth("True") is True
    print("Synthetic tests passed")


def main():
    """Parse optional file paths and run preparation or synthetic tests."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--possessions", type=Path, default=POSSESSIONS_FILE)
    parser.add_argument("--validation", type=Path, default=VALIDATION_FILE)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--seasons", nargs="+", type=int, default=[2024, 2025])
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    if args.test:
        test()
    else:
        prepare(args.possessions, args.validation, args.output_dir, args.seasons)



INTERVAL_KEY = ['season', 'game_id', 'candidate_id', 'possession_number']


def load_joint_intervals(training, possessions, games, seasons=(2024, 2025)):
    """Join the intersection of scoring and duration eligibility to game sides and clocks."""
    types = {c: str for c in ('game_id', 'candidate_id', 'offense_team_id')}
    score = pd.read_csv(training / 'm2_scoring.csv', dtype=types,
                        usecols=INTERVAL_KEY + ['offense_team_id', 'points_offense'])
    duration = pd.read_csv(training / 'm2_duration.csv', dtype=types,
                           usecols=INTERVAL_KEY + ['offense_team_id', 'points_offense',
                                                   'duration_upper_bound_seconds'])
    score = score.loc[score.season.isin(seasons)]
    duration = duration.loc[duration.season.isin(seasons)]
    joined = score.merge(duration, on=INTERVAL_KEY, validate='one_to_one', suffixes=('', '_duration'))
    for col in ('offense_team_id', 'points_offense'):
        if not joined[col].eq(joined.pop(col + '_duration')).all():
            raise ValueError(f'Inconsistent scoring and duration {col}')
    clock = pd.read_csv(possessions, usecols=INTERVAL_KEY + ['period', 'start_clock'], dtype=types)
    clock = clock.loc[clock.season.isin(seasons)]
    metadata = pd.read_csv(games, usecols=['season', 'game_id', 'home_team_id', 'away_team_id', 'tipoff_utc'],
                           dtype={c: str for c in ('game_id', 'home_team_id', 'away_team_id')})
    joined = joined.merge(clock, on=INTERVAL_KEY, validate='one_to_one')
    if len(joined) != len(score.merge(duration[INTERVAL_KEY], on=INTERVAL_KEY, validate='one_to_one')):
        raise ValueError('Missing start clocks for jointly eligible intervals')
    joined = joined.merge(metadata, on=['season', 'game_id'], how='left', validate='many_to_one')
    home = joined.offense_team_id.eq(joined.home_team_id)
    away = joined.offense_team_id.eq(joined.away_team_id)
    if (joined.empty or not (home ^ away).all() or joined.tipoff_utc.isna().any()
            or not np.isfinite(joined[['points_offense', 'duration_upper_bound_seconds']]).all().all()
            or not joined.points_offense.ge(0).all() or not joined.duration_upper_bound_seconds.gt(0).all()):
        raise ValueError('Invalid joint interval identities or outcomes')
    joined['defense_team_id'] = np.where(home, joined.away_team_id, joined.home_team_id)
    joined['capped_points'] = joined.points_offense.clip(upper=4).astype(int)
    joined['score_bucket'] = joined.capped_points
    joined['duration_bucket'] = np.searchsorted(EDGES, joined.duration_upper_bound_seconds, side='right')
    return joined


if __name__ == "__main__":
    main()
