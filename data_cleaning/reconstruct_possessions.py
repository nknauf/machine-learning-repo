
"""Conservative possession intervals from selected, normalized CBBD events.

Run from repository root:
  python project/scripts/reconstruct_possessions.py --test
  python project/scripts/reconstruct_possessions.py --limit 50
  python project/scripts/reconstruct_possessions.py

An interval is NOT automatically an NCAA statistical possession. Ambiguous free
throws, rebounds, score attribution, and clock boundaries remain explicit.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import pandas as pd

SHOTS = {"JumpShot", "LayUpShot", "DunkShot", "TipShot"}
ENDINGS = {"End Period", "End Game"}
OUTPUT_COLUMNS = [
    "season", "game_id", "possession_number", "period", "offense_team_id",
    "start_event_order", "end_event_order", "start_clock", "end_clock",
    "duration_upper_bound_seconds", "start_left_censored", "end_right_censored",
    "start_reason", "end_reason", "ownership_verified", "points_home",
    "points_away", "points_offense", "score_attribution_verified",
    "ownership_eligible", "scoring_eligible", "duration_eligible",
    "issues", "candidate_id",
]
AUDIT_COLUMNS = [
    "season", "game_id", "events", "possessions", "verified_ownership",
    "attribution_verified", "ownership_eligible", "scoring_eligible",
    "duration_eligible", "unassigned_scoring_events", "issues",
]


def integer(value):
    """Parse IDs as integers, never through float (source IDs can be huge)."""
    if value is None or pd.isna(value):
        return None
    s = str(value).strip()
    if not s:
        return None
    if s.endswith(".0"):
        s = s[:-2]
    try:
        return int(s)
    except ValueError:
        return None


def number(value):
    if value is None or pd.isna(value):
        return None
    try:
        result = float(value)
        return result if pd.notna(result) else None
    except (ValueError, TypeError):
        return None


def other(team, home, away):
    if team == home:
        return away
    if team == away:
        return home
    return None


def event_text(row):
    value = row.get("play_text")
    return "" if value is None or pd.isna(value) else str(value).lower()


def is_made_shot(row):
    text = event_text(row)
    return str(row.get("play_type")) in SHOTS and "made" in text and "missed" not in text


def is_free_throw(row):
    kind = str(row.get("play_type") or "").lower()
    return "freethrow" in kind or "free throw" in event_text(row)


def is_made_free_throw(row):
    text = event_text(row)
    return is_free_throw(row) and "made" in text and "missed" not in text


def is_turnover(row):
    kind = str(row.get("play_type") or "").lower()
    return "turnover" in kind


def is_steal(row):
    return "steal" in str(row.get("play_type") or "").lower()


def is_rebound(row, defense):
    kind = str(row.get("play_type") or "").lower()
    expected = "defensive" if defense else "offensive"
    return "rebound" in kind and expected in kind


def score_delta(row):
    dh = number(row.get("home_points_delta"))
    da = number(row.get("away_points_delta"))
    if dh is None or da is None or dh < 0 or da < 0 or not dh.is_integer() or not da.is_integer():
        return None
    return int(dh), int(da)


def reconstruct_game(events, candidate_id=""):
    """Reconstruct conservative intervals; assign every valid score event once.

    A made field goal ends a possession unless a same-clock and-one FT follows.
    A made final FT normally ends a trip; an opponent's subsequent offensive
    action can confirm that boundary. Ambiguous technical/retained-possession
    cases are flagged, not counted as verified possessions.
    """
    rows = events.sort_values("event_order", kind="stable").to_dict("records")
    if not rows:
        return [], {"season": None, "game_id": None, "events": 0, "possessions": 0,
                    "verified_ownership": 0, "attribution_verified": 0,
                    "ownership_eligible": 0, "scoring_eligible": 0,
                    "duration_eligible": 0, "unassigned_scoring_events": 0,
                    "issues": json.dumps({"empty_game": 1})}

    season, game_id = integer(rows[0].get("season")), integer(rows[0].get("game_id"))
    home, away = integer(rows[0].get("home_team_id")), integer(rows[0].get("away_team_id"))
    results, issues = [], Counter()
    current = None
    pending_basket = None
    pending_ft = None
    last_row = None
    unassigned_scoring = 0
    ledger_home = ledger_away = 0

    def actor_of(row):
        team = integer(row.get("event_team_id"))
        return team if home is not None and away is not None and home != away and team in (home, away) else None

    def same_clock(a, b):
        return (integer(a.get("period")) == integer(b.get("period"))
                and number(a.get("seconds_remaining_period")) == number(b.get("seconds_remaining_period")))

    def begin(row, offense, reason, censored=False):
        nonlocal current
        current = {
            "season": season, "game_id": game_id, "possession_number": len(results) + 1,
            "period": integer(row.get("period")), "offense_team_id": offense,
            "start_event_order": integer(row.get("event_order")),
            "end_event_order": None, "start_clock": number(row.get("seconds_remaining_period")),
            "end_clock": None, "duration_upper_bound_seconds": None,
            "start_left_censored": censored, "end_right_censored": False,
            "start_reason": reason, "end_reason": "", "ownership_verified": False,
            "points_home": 0, "points_away": 0, "points_offense": None,
            "score_attribution_verified": False, "ownership_eligible": False,
            "scoring_eligible": False, "duration_eligible": False,
            "issues": set(), "candidate_id": candidate_id,
        }
        if censored:
            current["issues"].add("start_left_censored")

    def finish(row, reason, censored=False):
        nonlocal current
        if current is None:
            return
        start_order = current["start_event_order"]
        end_order = integer(row.get("event_order"))
        if start_order is not None and end_order is not None and end_order < start_order:
            end_order = start_order
            current["issues"].add("boundary_order_corrected")
        current["end_event_order"] = end_order
        current["end_clock"] = number(row.get("seconds_remaining_period"))
        current["end_reason"] = reason
        current["end_right_censored"] = censored
        if censored:
            current["issues"].add("end_right_censored")
        start, end = current["start_clock"], current["end_clock"]
        if start is not None and end is not None and start >= end:
            current["duration_upper_bound_seconds"] = start - end
        else:
            current["issues"].add("invalid_clock_span")
        offense = current["offense_team_id"]
        if offense == home:
            current["points_offense"] = current["points_home"]
        elif offense == away:
            current["points_offense"] = current["points_away"]
        blocked = {"unknown_offense", "offensive_rebound_actor_mismatch",
                   "defensive_rebound_without_transition", "turnover_actor_not_offense",
                   "ownership_conflict", "jumpball_outcome_unverified",
                   "free_throw_trip_unresolved", "made_basket_and_one_unresolved",
                   "opponent_action_inferred", "boundary_order_corrected",
                   "retained_possession_possible"}
        current["ownership_eligible"] = (offense is not None and not censored
            and not current["start_left_censored"] and not (current["issues"] & blocked))
        current["ownership_verified"] = current["ownership_eligible"]
        score_blocked = {"missing_or_invalid_score_delta", "home_score_actor_mismatch",
                         "away_score_actor_mismatch", "both_teams_scored",
                         "scoring_on_unknown_offense", "score_on_opponent_possession",
                         "score_on_non_scoring_event", "made_basket_and_one_unresolved",
                         "free_throw_trip_unresolved", "opponent_action_inferred",
                         "retained_possession_possible"}
        current["scoring_eligible"] = (current["ownership_eligible"]
            and not (current["issues"] & score_blocked))
        # Score conservation alone does not independently verify attribution.
        current["score_attribution_verified"] = False
        current["duration_eligible"] = (current["ownership_eligible"]
            and not current["end_right_censored"]
            and current["duration_upper_bound_seconds"] is not None
            and current["duration_upper_bound_seconds"] > 0)
        current["issues"] = ";".join(sorted(current["issues"]))
        results.append(current)
        current = None

    def change(row, new_offense, reason, start_row=None):
        if current is not None:
            finish(row, reason)
        if new_offense is not None:
            begin(start_row if start_row is not None else row, new_offense, reason)

    def close_pending_basket():
        nonlocal pending_basket
        basket = pending_basket
        pending_basket = None
        if basket is None or current is None:
            return
        scorer = actor_of(basket)
        if scorer == current["offense_team_id"]:
            change(basket, other(scorer, home, away), "made_basket")
        else:
            current["issues"].add("made_basket_actor_mismatch")

    def close_pending_ft(next_row):
        nonlocal pending_ft
        ft = pending_ft
        pending_ft = None
        if ft is None or current is None:
            return
        shooter = actor_of(ft)
        next_actor = actor_of(next_row)
        if shooter != current["offense_team_id"]:
            current["issues"].add("free_throw_actor_mismatch")
            return
        if next_actor == other(shooter, home, away) and (
                str(next_row.get("play_type")) in SHOTS or is_turnover(next_row)
                or is_rebound(next_row, False) or is_free_throw(next_row)):
            # Observed opponent action supports a change after the final made FT.
            change(ft, next_actor, "made_final_free_throw")
        elif next_actor == shooter and (
                str(next_row.get("play_type")) in SHOTS or is_turnover(next_row)
                or is_rebound(next_row, False)):
            current["issues"].add("retained_possession_possible")
        else:
            current["issues"].add("free_throw_trip_unresolved")

    for row in rows:
        period = integer(row.get("period"))
        kind = str(row.get("play_type") or "")
        actor = actor_of(row)

        if last_row is not None and period != integer(last_row.get("period")):
            # Resolve a made basket in its own period, never in the next period.
            if pending_basket is not None:
                close_pending_basket()
            pending_ft = None
            if current is not None:
                finish(last_row, "period_boundary_missing", True)

        # Resolve the prior scoring sequence before assigning this event's points.
        if pending_basket is not None:
            basket = pending_basket
            if same_clock(basket, row):
                if is_free_throw(row) and actor == actor_of(basket):
                    pending_basket = None  # and-one: same possession through FT
                elif actor is not None and actor != actor_of(basket) and (
                        kind in SHOTS or is_turnover(row)):
                    close_pending_basket()
            else:
                close_pending_basket()

        if pending_ft is not None and not same_clock(pending_ft, row):
            close_pending_ft(row)

        if kind in ENDINGS:
            if current is not None:
                finish(row, "period_end", True)
            pending_basket = None
            pending_ft = None
            last_row = row
            continue

        offensive_action = (kind in SHOTS or is_turnover(row) or is_free_throw(row)
                            or is_rebound(row, False))
        if current is None and actor is not None and offensive_action:
            begin(row, actor, "first_offensive_action", True)
        elif current is None and is_rebound(row, True) and actor is not None:
            begin(row, actor, "defensive_rebound")

        # An explicit opponent offensive event is evidence of a missed boundary.
        # Close at the previous event, not at the scoring event, to avoid misattribution.
        if (current is not None and actor is not None and offensive_action
                and actor != current["offense_team_id"]):
            if last_row is not None and integer(last_row.get("period")) == period:
                current["issues"].add("opponent_action_inferred")
                change(last_row, actor, "opponent_action_inferred", row)
            else:
                current["issues"].add("ownership_conflict")
                change(row, actor, "opponent_action_inferred")

        delta = score_delta(row)
        if delta is None:
            if current is not None:
                current["issues"].add("missing_or_invalid_score_delta")
        else:
            dh, da = delta
            ledger_home += dh
            ledger_away += da
            if current is None and (dh or da):
                unassigned_scoring += 1
                issues["unassigned_scoring_event"] += 1
            elif current is not None:
                current["points_home"] += dh
                current["points_away"] += da
                if dh and da:
                    current["issues"].add("both_teams_scored")
                if dh and actor is not None and actor != home:
                    current["issues"].add("home_score_actor_mismatch")
                if da and actor is not None and actor != away:
                    current["issues"].add("away_score_actor_mismatch")
                if (dh or da) and current["offense_team_id"] is None:
                    current["issues"].add("scoring_on_unknown_offense")
                if (dh and current["offense_team_id"] == away) or (da and current["offense_team_id"] == home):
                    current["issues"].add("score_on_opponent_possession")
                if (dh or da) and not (is_made_shot(row) or is_made_free_throw(row)):
                    current["issues"].add("score_on_non_scoring_event")

        if is_rebound(row, True) and actor is not None:
            pending_ft = None
            if current is None:
                begin(row, actor, "defensive_rebound")
            elif current["offense_team_id"] != actor:
                change(row, actor, "defensive_rebound")
            else:
                current["issues"].add("defensive_rebound_without_transition")
        elif is_turnover(row) and actor is not None:
            pending_ft = None
            if current is not None and current["offense_team_id"] == actor:
                change(row, other(actor, home, away), "turnover")
            elif current is not None:
                current["issues"].add("turnover_actor_not_offense")
        elif is_rebound(row, False) and actor is not None and current is not None:
            if actor != current["offense_team_id"]:
                current["issues"].add("offensive_rebound_actor_mismatch")
        elif is_steal(row):
            pass  # paired turnover already transferred ownership
        elif "jumpball" in kind.lower() and current is not None:
            current["issues"].add("jumpball_outcome_unverified")
            finish(row, "jumpball_unknown", True)
            pending_ft = None
        elif is_free_throw(row) and current is not None:
            # Keep a trip open through same-clock FTs; only a made final FT can
            # switch possession without a rebound or turnover.
            if is_made_free_throw(row):
                pending_ft = row
            else:
                pending_ft = None
                # A missed FT may be followed by another FT or a rebound.
                # Do not permanently flag the interval before seeing the result.
        elif is_made_shot(row) and current is not None:
            pending_basket = row

        last_row = row

    if pending_basket is not None:
        close_pending_basket()
    if pending_ft is not None and current is not None:
        current["issues"].add("free_throw_trip_unresolved")
    if current is not None:
        finish(rows[-1], "game_file_end", True)

    for item in results:
        for issue in filter(None, item["issues"].split(";")):
            issues[issue] += 1
    assigned_home = sum(p["points_home"] for p in results)
    assigned_away = sum(p["points_away"] for p in results)
    if assigned_home != ledger_home or assigned_away != ledger_away:
        issues["game_score_mismatch"] += 1
    audit = {
        "season": season, "game_id": game_id, "events": len(rows),
        "possessions": len(results),
        "verified_ownership": sum(bool(p["ownership_verified"]) for p in results),
        "attribution_verified": 0,
        "ownership_eligible": sum(bool(p["ownership_eligible"]) for p in results),
        "scoring_eligible": sum(bool(p["scoring_eligible"]) for p in results),
        "duration_eligible": sum(bool(p["duration_eligible"]) for p in results),
        "unassigned_scoring_events": unassigned_scoring,
        "issues": json.dumps(dict(issues), sort_keys=True),
    }
    return results, audit


def run(data_root, output_dir, limit=None):
    manifest = pd.read_csv(data_root / "selected_events.csv", dtype={"candidate_id": str})
    output_dir.mkdir(parents=True, exist_ok=True)
    totals = Counter()
    with (output_dir / "possessions.csv").open("w", newline="", encoding="utf-8") as pf, \
         (output_dir / "possession_audit.csv").open("w", newline="", encoding="utf-8") as af:
        writer = csv.DictWriter(pf, fieldnames=OUTPUT_COLUMNS)
        audit_writer = csv.DictWriter(af, fieldnames=AUDIT_COLUMNS)
        writer.writeheader()
        audit_writer.writeheader()
        for i, source in enumerate(manifest.itertuples(index=False)):
            if limit is not None and i >= limit:
                break
            path = data_root / source.candidate_file
            if not path.is_file():
                raise FileNotFoundError(f"Missing selected candidate: {path}")
            events = pd.read_csv(path, dtype={"event_id": str, "event_team_id": str,
                                               "home_team_id": str, "away_team_id": str})
            if len(events) and (integer(events.iloc[0]["game_id"]) != integer(source.game_id)
                                or integer(events.iloc[0]["season"]) != integer(source.season)):
                raise ValueError(f"Manifest/candidate identity mismatch: {path}")
            rows, audit = reconstruct_game(events, str(source.candidate_id))
            writer.writerows(rows)
            audit_writer.writerow(audit)
            totals["games"] += 1
            totals["events"] += audit["events"]
            totals["intervals"] += len(rows)
            for key in ("verified_ownership", "attribution_verified", "ownership_eligible",
                        "scoring_eligible", "duration_eligible", "unassigned_scoring_events"):
                totals[key] += audit[key]
            if (i + 1) % 500 == 0:
                print(f"Processed {i + 1} games")
    (output_dir / "possession_summary.json").write_text(json.dumps(dict(totals), indent=2), encoding="utf-8")
    print(json.dumps(dict(totals), indent=2))
    print(f"Outputs: {output_dir}")


def test():
    def row(i, clock, actor, kind, text="", dh=0, da=0, period=1):
        return {"season": 2024, "game_id": 1, "period": period, "event_order": i,
                "seconds_remaining_period": clock, "home_team_id": 1, "away_team_id": 2,
                "event_team_id": actor, "play_type": kind, "play_text": text,
                "home_points_delta": dh, "away_points_delta": da}

    # Defensive rebound, turnover and period ending: basic ownership changes.
    data = [row(0, 1200, 1, "JumpShot", "A missed Jumper"),
            row(1, 1190, 2, "Defensive Rebound"),
            row(2, 1180, 2, "Lost Ball Turnover"),
            row(3, 0, None, "End Period")]
    poss, audit = reconstruct_game(pd.DataFrame(data))
    assert [p["offense_team_id"] for p in poss] == [1, 2, 1]
    assert poss[0]["start_left_censored"] and poss[-1]["end_right_censored"]
    assert audit["possessions"] == 3

    # Ordinary made basket should close the scorer's interval at the shot.
    data = [row(0, 1100, 1, "JumpShot", "A made Jumper", 2),
            row(1, 1090, 2, "JumpShot", "B missed Jumper"),
            row(2, 1080, 1, "Defensive Rebound"),
            row(3, 0, None, "End Period")]
    poss, _ = reconstruct_game(pd.DataFrame(data))
    assert poss[0]["end_reason"] == "made_basket"
    assert poss[0]["points_home"] == 2
    assert poss[1]["offense_team_id"] == 2

    # Same-clock and-one stays with the scorer and then transfers to opponent.
    data = [row(0, 1000, 1, "LayUpShot", "A made Layup", 2),
            row(1, 1000, 1, "MadeFreeThrow", "A made Free Throw", 1),
            row(2, 990, 2, "JumpShot", "B missed Jumper"),
            row(3, 0, None, "End Period")]
    poss, _ = reconstruct_game(pd.DataFrame(data))
    assert poss[0]["points_home"] == 3
    assert poss[0]["end_reason"] == "made_final_free_throw"
    assert poss[1]["offense_team_id"] == 2

    # Period boundaries must not carry a possession into the next period.
    data = [row(0, 10, 1, "JumpShot", "A missed Jumper"),
            row(1, 0, None, "End Period"),
            row(2, 1200, 2, "JumpShot", "B missed Jumper", period=2),
            row(3, 0, None, "End Period", period=2)]
    poss, _ = reconstruct_game(pd.DataFrame(data))
    assert len(poss) == 2 and poss[0]["period"] == 1 and poss[1]["period"] == 2
    # Missed first FT followed by made final FT and opponent offense.
    data = [row(0, 1000, 1, "MadeFreeThrow", "A missed Free Throw"),
            row(1, 1000, 1, "MadeFreeThrow", "A made Free Throw", 1),
            row(2, 990, 2, "JumpShot", "B made Jumper", 0, 2),
            row(3, 980, 1, "JumpShot", "A made Jumper", 2)]
    poss, audit = reconstruct_game(pd.DataFrame(data))
    assert poss[0]["points_home"] == 1 and poss[0]["end_reason"] == "made_final_free_throw"
    assert sum(p["points_home"] for p in poss) == 3
    assert sum(p["points_away"] for p in poss) == 2
    assert "game_score_mismatch" not in json.loads(audit["issues"])

    # Opponent's scoring action reveals a missed boundary; never attach
    # those points to the previous team's interval.
    data = [row(0, 1000, 1, "JumpShot", "A missed Jumper"),
            row(1, 990, 2, "JumpShot", "B made Jumper", 0, 2),
            row(2, 980, 1, "JumpShot", "A made Jumper", 2)]
    poss, audit = reconstruct_game(pd.DataFrame(data))
    assert poss[0]["points_away"] == 0
    assert sum(p["points_away"] for p in poss) == 2
    assert all(p["end_event_order"] >= p["start_event_order"] for p in poss)

    print("Synthetic tests passed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("project/basketball_data/clean/events"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None, help="Process only first N selected games")
    parser.add_argument("--test", action="store_true", help="Run synthetic tests only")
    args = parser.parse_args()
    if args.test:
        test()
        return
    run(args.data_root, args.output_dir or args.data_root / "possessions", args.limit)


if __name__ == "__main__":
    main()
