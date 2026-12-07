"""Validate reconstructed possession intervals against selected CBBD event ledgers.

Run from the repository root:
    python project/scripts/validate_possessions.py --test
    python project/scripts/validate_possessions.py --limit 50
    python project/scripts/validate_possessions.py

This script NEVER changes reconstruct_possessions.py or possessions.csv.
It checks score conservation and interval boundaries, then writes *audit*
files. Ledger reconciliation is NOT independent proof of true ball control.
"""
import argparse
import csv
import json
from collections import Counter
from itertools import groupby
from pathlib import Path

import pandas as pd

DATA_ROOT = Path("project/basketball_data/clean/events")
AUDIT_COLUMNS = [
    "season", "game_id", "candidate_id", "events", "intervals",
    "ledger_home_points", "ledger_away_points", "interval_home_points",
    "interval_away_points", "home_difference", "away_difference",
    "invalid_ledger_events",
    "bad_interval_rows", "nonsequential_intervals", "period_mismatches",
    "clock_mismatches", "boundary_gaps", "boundary_overlaps",
    "both_teams_scored_intervals", "opponent_scored_intervals",
    "flagged_intervals", "ledger_reconciled_intervals",
    "game_score_conserved", "game_structure_clean", "issues",
]
ISSUE_COLUMNS = [
    "season", "game_id", "candidate_id", "possession_number",
    "event_order", "issue", "detail",
]


def integer(value):
    """Parse identifiers without converting them through floating point."""
    if value is None or pd.isna(value) or str(value).strip() == "":
        return None
    s = str(value).strip()
    if s.endswith(".0"):
        s = s[:-2]
    try:
        return int(s)
    except (ValueError, TypeError):
        return None


def points(value):
    """Require nonnegative whole-number points; do not silently fill gaps."""
    if value is None or pd.isna(value) or str(value).strip() == "":
        return None
    try:
        n = float(value)
        return int(n) if n >= 0 and n.is_integer() else None
    except (ValueError, TypeError, OverflowError):
        return None


def clock(value):
    if value is None or pd.isna(value) or str(value).strip() == "":
        return None
    try:
        n = float(value)
        return n if pd.notna(n) else None
    except (ValueError, TypeError):
        return None


def truth(value):
    return str(value).strip().lower() in ("true", "1", "yes")


def issue_row(season, game, candidate, issue, detail="", possession="", event=""):
    return dict(season=season, game_id=game, candidate_id=candidate,
                possession_number=possession, event_order=event,
                issue=issue, detail=detail)


def validate_game(source, events, intervals):
    """Compare one game's intervals with its canonical event score ledger.

    We test score *conservation* (all points accounted for exactly once),
    not whether each possession really belongs to the indicated offense.
    An event at a shared boundary can appear in two interval clock spans;
    we do not use those overlapping spans to invent event-to-possession labels.
    """
    season, game = integer(source["season"]), integer(source["game_id"])
    candidate = str(source["candidate_id"])
    problems, counts = [], Counter()

    def report(code, detail="", possession="", event=""):
        counts[code] += 1
        problems.append(issue_row(season, game, candidate, code, detail, possession, event))

    # Keep event_order as a unique event identifier within the selected game.
    event_by_order = {}
    ledger_home = ledger_away = 0
    invalid_ledger = 0
    for row in events.to_dict("records"):
        order = integer(row.get("event_order"))
        if order is None or order in event_by_order:
            report("invalid_event_order", f"event_order={order}", event=order or "")
            continue
        event_by_order[order] = row
        dh, da = points(row.get("home_points_delta")), points(row.get("away_points_delta"))
        if dh is None or da is None:
            invalid_ledger += 1
            report("invalid_event_score_delta", "Missing or negative/noninteger delta", event=order)
        else:
            ledger_home += dh
            ledger_away += da

    # The source version must be exactly the one used for reconstruction.
    if not events.empty:
        first = events.iloc[0]
        if integer(first.get("season")) != season or integer(first.get("game_id")) != game:
            report("event_source_identity_mismatch")

    total_home = total_away = 0
    reconciled = 0
    bad_rows = 0
    both_teams = 0
    opponent = 0
    flagged = 0
    previous = None
    for index, p in enumerate(intervals, 1):
        n = integer(p.get("possession_number"))
        start, end = integer(p.get("start_event_order")), integer(p.get("end_event_order"))
        period = integer(p.get("period"))
        ph, pa = points(p.get("points_home")), points(p.get("points_away"))
        offense = integer(p.get("offense_team_id"))
        issue_text = str(p.get("issues") or "")
        local_bad = False

        if (integer(p.get("season")) != season or integer(p.get("game_id")) != game
                or str(p.get("candidate_id")) != candidate):
            report("interval_identity_mismatch", possession=n)
            local_bad = True
        if n != index:
            report("nonsequential_intervals", f"expected={index}, got={n}", possession=n)
            local_bad = True
        if start is None or end is None or start > end or start not in event_by_order or end not in event_by_order:
            report("invalid_interval_event_range", f"start={start}, end={end}", possession=n)
            local_bad = True
        else:
            start_row, end_row = event_by_order[start], event_by_order[end]
            if integer(start_row.get("period")) != period or integer(end_row.get("period")) != period:
                report("period_mismatch", possession=n)
                local_bad = True
            sc, ec = clock(p.get("start_clock")), clock(p.get("end_clock"))
            actual_start = clock(start_row.get("seconds_remaining_period"))
            actual_end = clock(end_row.get("seconds_remaining_period"))
            if sc != actual_start or ec != actual_end:
                report("clock_mismatch", possession=n)
                local_bad = True
            duration = clock(p.get("duration_upper_bound_seconds"))
            if sc is not None and ec is not None and sc >= ec and duration is not None:
                if abs(duration - (sc - ec)) > 0.001:
                    report("duration_mismatch", possession=n)
                    local_bad = True
        if previous is not None and start is not None:
            prev_end = integer(previous.get("end_event_order"))
            prev_period = integer(previous.get("period"))
            if prev_end is not None and period == prev_period:
                # Shared boundary event is normal; score on that event needs care.
                if start > prev_end:
                    report("boundary_gap", f"previous_end={prev_end}, start={start}", possession=n)
                elif start < prev_end:
                    report("boundary_overlap", f"previous_end={prev_end}, start={start}", possession=n)
        previous = p

        if ph is None or pa is None:
            report("invalid_interval_points", possession=n)
            local_bad = True
        else:
            total_home += ph
            total_away += pa
            if ph and pa:
                both_teams += 1
            home = integer(events.iloc[0].get("home_team_id")) if not events.empty else None
            away = integer(events.iloc[0].get("away_team_id")) if not events.empty else None
            if (offense == home and pa) or (offense == away and ph):
                opponent += 1
        if issue_text and issue_text.lower() != "nan":
            flagged += 1
        if local_bad:
            bad_rows += 1
        # Reconciled means only: valid interval endpoints, valid point fields,
        # no known scoring/ownership issue, and consistent eligibility gates.
        if (not local_bad and not issue_text and ph is not None and pa is not None
                and not (ph and pa) and truth(p.get("ownership_eligible"))
                and truth(p.get("scoring_eligible"))
                and not ((offense == home and pa) or (offense == away and ph))):
            reconciled += 1

    if not intervals:
        report("no_intervals")
    dh, da = total_home - ledger_home, total_away - ledger_away
    if dh or da:
        report("game_score_mismatch", f"home_difference={dh}, away_difference={da}")
    if invalid_ledger:
        report("invalid_ledger_events_present", str(invalid_ledger))
    if both_teams:
        report("both_teams_scored_intervals", str(both_teams))
    if opponent:
        report("opponent_scored_intervals", str(opponent))

    # "game_score_conserved" is deliberately false if any ledger delta is invalid.
    score_conserved = dh == 0 and da == 0 and invalid_ledger == 0
    structure_clean = bad_rows == 0 and counts["boundary_overlap"] == 0
    audit = dict(
        season=season, game_id=game, candidate_id=candidate, events=len(events),
        intervals=len(intervals), ledger_home_points=ledger_home,
        ledger_away_points=ledger_away, interval_home_points=total_home,
        interval_away_points=total_away, home_difference=dh, away_difference=da,
        invalid_ledger_events=invalid_ledger,
        bad_interval_rows=bad_rows, nonsequential_intervals=counts["nonsequential_intervals"],
        period_mismatches=counts["period_mismatch"],
        clock_mismatches=counts["clock_mismatch"], boundary_gaps=counts["boundary_gap"],
        boundary_overlaps=counts["boundary_overlap"],
        both_teams_scored_intervals=both_teams, opponent_scored_intervals=opponent,
        flagged_intervals=flagged, ledger_reconciled_intervals=reconciled,
        game_score_conserved=score_conserved, game_structure_clean=structure_clean,
        issues=json.dumps(dict(counts), sort_keys=True),
    )
    return audit, problems


def grouped_possessions(path):
    """Read one game at a time; never load the million-row CSV into RAM."""
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for key, group in groupby(reader, key=lambda r: (r["season"], r["game_id"])):
            yield key, list(group)


def run(data_root, output_dir, limit=None):
    manifest_path = data_root / "selected_events.csv"
    possessions_path = data_root / "possessions" / "possessions.csv"
    if not manifest_path.is_file() or not possessions_path.is_file():
        raise FileNotFoundError("Expected selected_events.csv and possessions/possessions.csv under --data-root")
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(manifest_path, dtype=str)
    # The manifest is small enough to index; the large possessions file is streamed.
    manifest_rows = manifest.to_dict("records")
    known_keys = {(str(s["season"]), str(s["game_id"])) for s in manifest_rows}
    stream = iter(grouped_possessions(possessions_path))
    next_group = next(stream, None)
    totals = Counter()
    with (output_dir / "validation_audit.csv").open("w", newline="", encoding="utf-8") as af, \
         (output_dir / "validation_issues.csv").open("w", newline="", encoding="utf-8") as ef:
        audit_writer = csv.DictWriter(af, fieldnames=AUDIT_COLUMNS)
        issue_writer = csv.DictWriter(ef, fieldnames=ISSUE_COLUMNS)
        audit_writer.writeheader()
        issue_writer.writeheader()
        for i, source in enumerate(manifest_rows):
            if limit is not None and i >= limit:
                break
            key = (str(source["season"]), str(source["game_id"]))
            if next_group is not None and next_group[0] == key:
                intervals = next_group[1]
                next_group = next(stream, None)
            else:
                # A missing group is valid to report (e.g. zero-interval game),
                # but an unexpected group signals a wrong/stale input file.
                if next_group is not None and next_group[0] not in known_keys:
                    raise ValueError(f"Unexpected possession game {next_group[0]}; check source files")
                intervals = []
            candidate_path = data_root / source["candidate_file"]
            if not candidate_path.is_file():
                raise FileNotFoundError(candidate_path)
            events = pd.read_csv(candidate_path, dtype={"event_id": str,
                "event_team_id": str, "home_team_id": str, "away_team_id": str})
            audit, problems = validate_game(source, events, intervals)
            audit_writer.writerow(audit)
            issue_writer.writerows(problems)
            totals["games"] += 1
            totals["events"] += audit["events"]
            totals["intervals"] += audit["intervals"]
            totals["score_conserved_games"] += int(audit["game_score_conserved"])
            totals["structure_clean_games"] += int(audit["game_structure_clean"])
            totals["ledger_reconciled_intervals"] += audit["ledger_reconciled_intervals"]
            totals["games_with_score_mismatch"] += int(not audit["game_score_conserved"])
            totals["issues"] += len(problems)
            if (i + 1) % 500 == 0:
                print(f"Validated {i + 1} games")
    summary = dict(totals)
    summary["note"] = "Ledger reconciliation is not independent scoring/possession verification."
    (output_dir / "validation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Outputs: {output_dir}")


def test():
    """Test clean scoring, deliberate point loss, and a bad boundary."""
    source = {"season": "2024", "game_id": "1", "candidate_id": "abc"}
    events = pd.DataFrame([
        dict(season=2024, game_id=1, event_order=0, period=1,
             seconds_remaining_period=100, home_team_id=10, away_team_id=20,
             home_points_delta=2, away_points_delta=0),
        dict(season=2024, game_id=1, event_order=1, period=1,
             seconds_remaining_period=90, home_team_id=10, away_team_id=20,
             home_points_delta=0, away_points_delta=0),
    ])
    interval = dict(season="2024", game_id="1", candidate_id="abc",
                    possession_number="1", period="1", offense_team_id="10",
                    start_event_order="0", end_event_order="1",
                    start_clock="100", end_clock="90",
                    duration_upper_bound_seconds="10", points_home="2",
                    points_away="0", ownership_eligible="True",
                    scoring_eligible="True", issues="")
    audit, _ = validate_game(source, events, [interval])
    assert audit["game_score_conserved"]
    assert audit["ledger_reconciled_intervals"] == 1
    bad = dict(interval, points_home="0")
    audit, problems = validate_game(source, events, [bad])
    assert not audit["game_score_conserved"]
    assert any(p["issue"] == "game_score_mismatch" for p in problems)
    bad = dict(interval, end_event_order="99")
    audit, _ = validate_game(source, events, [bad])
    assert audit["bad_interval_rows"] == 1
    print("Synthetic tests passed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    if args.test:
        test()
    else:
        run(args.data_root, args.output_dir or args.data_root / "validation", args.limit)


if __name__ == "__main__":
    main()
