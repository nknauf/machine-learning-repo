"""
File: project/scripts/prepare_events.py

Created By: Noah Knauf
Created On: November 6th, 2026

Explanation:


"""

import csv
import gzip
import json
import hashlib
import re
import math
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import argparse
import sys
from pathlib import Path


def canonical_json(value):
    # Makes formatting conistent across datasets
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False
    )

def sha256_text(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()

def read_response(path):
    # Read one retained CBBD response
    with gzip.open(path, "rt", encoding="utf-8") as file:
        envelope = json.load(file)

    if not isinstance(envelope, dict):
        raise ValueError("Response envelope must be an object")

    events = envelope.get("data")

    if not isinstance(events, list):
        raise ValueError("Response data must be an array")

    return envelope, events

def identifier(value):
    # Preserves identifiers as strings, without float conversion
    if value is None or isinstance(value, bool):
        return None

    if isinstance(value, (str, int)):
        result = str(value)
        return result if result.strip() else None

    return None

def parse_integer(value):
    # Will accept finite integral values, but not bools
    if isinstance(value, bool) or value is None:
        return None

    if isinstance(value, int):
        return value

    if isinstance(value, str) and re.fullmatch(r"[+-]?\d+", value.strip()):
        return int(value.strip())

    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)

    return None

def parse_clock(value):
    # Convert MM:SS or MM:SS.s into seconds remaining
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, dict):
        value = value.get("displayValue")
    if not isinstance(value, str):
        return None
    match = re.fullmatch(
        r"\s*(\d+):([0-5]\d)(?:\.(\d+))?\s*",
        value,
    )
    if not match:
        return None
    minutes = int(match.group(1))
    seconds = int(match.group(2))
    fraction = match.group(3)
    result = minutes * 60 + seconds
    if fraction:
        result += int(fraction) / (10 ** len(fraction))
    return result


def get_event_id(event):
    # Prefer the trustworthy sourcId, otherwise use id
    source_id = event.get("sourceId")
    if source_id and identifier(source_id) is not None:
        return identifier(source_id)
    return identifier(event.get("id"))


def normalize_event(event, season, game_id, position):
    # Create a consistent representation of one raw event.

    period = parse_integer(event.get("period"))
    seconds_remaining = event.get("secondsRemaining")

    if seconds_remaining is not None:
        seconds_remaining = parse_seconds(seconds_remaining)
    else:
        seconds_remaining = parse_clock(event.get("clock"))

    return {
        "season": season,
        "game_id": game_id,
        "event_id": get_event_id(event),
        "original_position": position,
        "provider_sequence": identifier(event.get("sequence")),
        "period": period,
        "seconds_remaining_period": seconds_remaining,
        "home_score": parse_integer(event.get("homeScore")),
        "away_score": parse_integer(event.get("awayScore")),
        "play_type": event.get("playType"),
        "home_team_id": identifier(event.get("homeTeamId")),
        "away_team_id": identifier(event.get("awayTeamId")),
        "event_team_id": identifier(event.get("teamId")),
        "play_text": event.get("playText"),
        "wallclock": event.get("wallclock"),
        "raw_event_json": canonical_json(event),
    }
    

def extract_candidates(path, season, allowed_game_ids, data_root=None):
    """
    Each game's events within one response form one source candidate.
    Never combine different response files.
    """
    path = Path(path)
    envelope, events = read_response(path)
    relative_source = path.relative_to(data_root).as_posix() if data_root else path.as_posix()
    file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    grouped = defaultdict(list)

    for position, event in enumerate(events):
        if not isinstance(event, dict):
            continue

        game_id = identifier(event.get("gameId"))

        if game_id not in allowed_game_ids:
            continue

        grouped[game_id].append((position, event))

    candidates = []

    for game_id, raw_events in grouped.items():
        normalized = []
        seen_ids = {}
        failures = []

        for position, event in raw_events:
            event_id = get_event_id(event)
            content_hash = sha256_text(canonical_json(event))

            if event_id is None:
                failures.append("missing_event_id")
            elif event_id in seen_ids:
                if seen_ids[event_id] == content_hash:
                    # Exact duplicate identity and content.
                    continue

                failures.append("conflicting_event_identity")
            else:
                seen_ids[event_id] = content_hash

            normalized.append(
                normalize_event(event, season, game_id, position)
            )

        ordered_content_hash = sha256_text(
            canonical_json([
                json.loads(row["raw_event_json"])
                for row in normalized
            ])
        )

        response_hash = identifier(envelope.get("response_sha256"))

        candidate_id = sha256_text(
            canonical_json({
                "season": season,
                "game_id": game_id,
                "source_path": relative_source,
                "file_hash": file_hash,
            })
        )

        candidate = {
            "candidate_id": candidate_id,
            "season": season,
            "game_id": game_id,
            "source_path": relative_source,
            "response_sha256": response_hash,
            "file_sha256": file_hash,
            "source_order_sha256": ordered_content_hash,
            "ordered_content_sha256": None,
            "downloaded_at_utc": envelope.get("downloaded_at_utc"),
            "endpoint": envelope.get("endpoint"),
            "parameters": canonical_json(envelope.get("parameters")),
            "events": normalized,
            "original_event_count": len(raw_events),
            "exact_duplicates_removed": len(raw_events) - len(normalized),
            "failures": sorted(set(failures)),
        }

        candidate = order_candidate_events(candidate)
        if candidate["chronology"] not in ("mixed", "not_evaluated", "all_tied"):
            candidate["ordered_content_sha256"] = sha256_text(
                canonical_json([json.loads(e["raw_event_json"]) for e in candidate["events"]])
            )

        candidates.append(candidate)

    return candidates


# -------- More functions that will help normalize event chronology and game time events --------------

def parse_seconds(value):
    """Parse finite numeric seconds without accepting booleans."""
    if isinstance(value, bool) or value is None:
        return None

    if isinstance(value, (int, float, str)):
        try:
            seconds = float(value)
        except (ValueError, OverflowError):
            return None

        if math.isfinite(seconds):
            return seconds

    return None

def get_regulation_seconds(period, seconds_remaining):
    """
    Calculates seconds remaining in regulation

    Period 1: 1200 + current half clock
    Period 2: current half clock
    Overtime: None
    """
    if period == 1:
        return 1200 + seconds_remaining
    if period == 2:
        return seconds_remaining
    return None


def validate_event_time(event):
    """Check that period and clock values are valid."""
    period = event["period"]
    seconds = event["seconds_remaining_period"]

    if type(period) is not int or period < 1:
        return "invalid_period"

    if (
        isinstance(seconds, bool)
        or not isinstance(seconds, (int, float))
        or not math.isfinite(seconds)
    ):
        return "invalid_clock"

    maximum = 1200 if period <= 2 else 300

    if seconds < 0 or seconds > maximum:
        return "clock_out_of_range"

    return None


def compare_event_times(previous, current):
    """
    Compare two event times:

    returns:
        1 = current event is later in the game
        0 = same and clock
        -1 = current event is earlier in the game
    """
    previous_period = previous["period"]
    current_period = current["period"]

    if current_period > previous_period:
        return 1
    if current_period < previous_period:
        return -1

    previous_clock = previous["seconds_remaining_period"]
    current_clock = current["seconds_remaining_period"]

    if current_clock < previous_clock:
        return 1
    if current_clock > previous_clock:
        return -1

    return 0


def detect_chronology(events):
    """
    Determined whether response order is forward, reversed, or mixed
    """
    directions = set()
    for index in range(1, len(events)):
        direction = compare_event_times(
            events[index-1],
            events[index]
        )
        if direction != 0:
            directions.add(direction)

    if directions == {1}:
        return "forward"
    if directions == {-1}:
        return "reversed"
    if not directions:
        return "all_tied"
    return "mixed"


def numeric_source_id(event):
    """Read sourceId as an exact integer; never use float for large IDs."""
    raw = json.loads(event["raw_event_json"])
    value = raw.get("sourceId")
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        return None
    text = str(value).strip()
    return int(text) if re.fullmatch(r"[0-9]+", text) else None


def order_candidate_events(candidate):
    """Order periods/clocks, then ties by exact numeric CBBD sourceId."""
    events = candidate["events"]
    failures = set(candidate["failures"])
    for event in events:
        issue = validate_event_time(event)
        if issue:
            failures.add(issue)
    if failures:
        candidate["failures"] = sorted(failures)
        candidate["chronology"] = "not_evaluated"
        candidate["order_validation"] = "failed"
        return candidate

    chronology = detect_chronology(events)
    candidate["chronology"] = chronology
    if chronology == "mixed":
        failures.add("mixed_chronology")
    elif chronology == "reversed":
        events.reverse()
    elif chronology == "all_tied" and len(events) > 1:
        failures.add("ambiguous_chronology")

    if not failures:
        # Sorting only *within* each clock group cannot conceal mixed chronology.
        index = 0
        while index < len(events):
            end = index + 1
            while end < len(events) and compare_event_times(events[index], events[end]) == 0:
                end += 1
            group = events[index:end]
            if len(group) > 1:
                ids = [numeric_source_id(event) for event in group]
                if any(value is None for value in ids) or len(set(ids)) != len(ids):
                    failures.add("unresolved_tie_source_id")
                else:
                    events[index:end] = sorted(group, key=numeric_source_id)
            index = end

    if not failures:
        for index, event in enumerate(events):
            event["event_order"] = index
            event["seconds_remaining_regulation"] = get_regulation_seconds(
                event["period"], event["seconds_remaining_period"]
            )
            event["tie_order_basis"] = "numeric_source_id_ascending"

    candidate["failures"] = sorted(failures)
    candidate["order_validation"] = "passed" if not failures else "failed"
    # Convention verified on retained sources, not independent basketball review.
    candidate["tied_clock_review_required"] = False if not failures else True
    return candidate



def load_trusted_games(path):
    """
    Load trusted haftime and final scores
    Keys are (season, game_id) to prevent accidental collisions across seasons
    """
    trusted_games = {}
    with open(path, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            season = parse_integer(row["season"])
            if season not in (2024, 2025, 2026):
                continue
            game_id = identifier(row["game_id"])
            if game_id is None:
                raise ValueError("Missing game_id in halftime_base.csv")
            
            game_key = (season, game_id)
            if game_key in trusted_games:
                raise ValueError(f"Duplicates trusted game: {game_key}")
        
            aliases = {
                "halftime_home": ("halftime_home", "home_halftime_score"),
                "halftime_away": ("halftime_away", "away_halftime_score"),
                "home_final_score": ("home_final_score", "final_home_score"),
                "away_final_score": ("away_final_score", "final_away_score"),
                "overtime_count": ("overtime_count",),
            }
            values = {}
            for name, options in aliases.items():
                column = next((option for option in options if option in row), None)
                if column is None:
                    raise ValueError(f"Missing trusted column for {name}")
                values[name] = parse_integer(row[column])
            if any(value is None or value < 0 for value in values.values()):
                raise ValueError(f"Invalid trusted scores: {game_key}")
            values["home_team_id"] = identifier(row.get("home_team_id"))
            values["away_team_id"] = identifier(row.get("away_team_id"))
            if not values["home_team_id"] or not values["away_team_id"]:
                raise ValueError(f"Missing trusted team IDs: {game_key}")
            trusted_games[game_key] = values

    return trusted_games


def build_score_ledger(candidate, trusted_game):
    """Keep observed cumulative scores and explicit before/after deltas.

    A score delta is an observation, not proof of scoring-play attribution.
    """
    previous_home, previous_away = 0, 0
    issues = set()
    for event in candidate["events"]:
        event["home_score_before"] = previous_home
        event["away_score_before"] = previous_away
        home, away = event["home_score"], event["away_score"]
        event["home_score_after"] = home
        event["away_score_after"] = away
        event["home_points_delta"] = None
        event["away_points_delta"] = None
        codes = []
        if type(home) is not int or type(away) is not int or home < 0 or away < 0:
            codes.append("invalid_event_score")
        else:
            dh, da = home - previous_home, away - previous_away
            event["home_points_delta"] = dh
            event["away_points_delta"] = da
            if dh < 0 or da < 0:
                codes.append("score_decrease")
            if dh > 0 and da > 0:
                codes.append("both_teams_scored_same_event")
            team = event["event_team_id"]
            home_team, away_team = trusted_game["home_team_id"], trusted_game["away_team_id"]
            if team is not None and team not in (home_team, away_team):
                codes.append("unknown_event_team")
            if dh > 0 and team not in (None, home_team):
                codes.append("home_score_actor_mismatch")
            if da > 0 and team not in (None, away_team):
                codes.append("away_score_actor_mismatch")
            raw = json.loads(event["raw_event_json"])
            scoring_flag = raw.get("scoringPlay")
            score_value = parse_integer(raw.get("scoreValue"))
            shot_info = raw.get("shotInfo")
            shot_made = shot_info.get("made") if isinstance(shot_info, dict) else None
            if dh > 0 or da > 0:
                if scoring_flag is False:
                    codes.append("scoring_flag_disagreement")
                if score_value is not None and score_value != dh + da:
                    codes.append("score_value_disagreement")
                if shot_made is False:
                    codes.append("missed_shot_score_disagreement")
            previous_home, previous_away = home, away
        event["score_issue_codes"] = ";".join(sorted(set(codes)))
        event["score_attribution_status"] = (
            "invalid" if "invalid_event_score" in codes or "score_decrease" in codes
            else "review_required" if codes
            else "no_change" if event["home_points_delta"] == event["away_points_delta"] == 0
            else "provisional"
        )
        issues.update(codes)
    candidate["ledger_issues"] = sorted(issues)
    candidate["ledger_validation"] = "failed" if "score_decrease" in issues or "invalid_event_score" in issues else (
        "review_required" if issues else "passed"
    )
    return candidate


def validate_candidate_scores(candidate, trusted_games):
    """
    Check whether a normalized event sequence agrees
    with the trusted halftime and final scores
    """
    failures = set(candidate["failures"])
    events = candidate["events"]

    if trusted_games is None:
        failures.add("missing_trusted_game")
    if not events:
        failures.add("empty_candidate")

    if failures:
        candidate["failures"] = sorted(failures)
        candidate["score_validation"] = "not_evaluated"
        candidate["ledger_validation"] = "not_evaluated"
        candidate["ledger_issues"] = []
        return candidate

    for event in events:
        event["home_team_id"] = trusted_games["home_team_id"]
        event["away_team_id"] = trusted_games["away_team_id"]
    build_score_ledger(candidate, trusted_games)

    periods = {event["period"] for event in events}
    if 1 not in periods or 2 not in periods:
        failures.add("missing_regulation_half")

    expected_ot = trusted_games["overtime_count"]
    expected_periods = set(range(1, 3 + expected_ot))
    if periods != expected_periods:
        failures.add("period_coverage_mismatch")

    previous_home = None
    previous_away = None
    for event in events:
        home = event["home_score"]
        away = event["away_score"]
        if (
            type(home) is not int 
            or type(away) is not int
            or home < 0
            or away < 0
        ):
            failures.add("invalid_event_score")
            continue
        if previous_home is not None:
            if home < previous_home or away < previous_away:
                failures.add("score_decrease")

        previous_home = home
        previous_away = away

    first_half = [
        event for event in events
        if event["period"] == 1
    ]
    if first_half:
        halftime_event = first_half[-1]
        if (
            halftime_event["home_score"] != trusted_games["halftime_home"]
            or halftime_event["away_score"] != trusted_games["halftime_away"]
        ):
            failures.add("halftime_score_mismatch")

    final_event = events[-1]
    if (
        final_event["home_score"] != trusted_games["home_final_score"]
        or final_event["away_score"] != trusted_games["away_final_score"]
    ):
        failures.add("final_score_mismatch")

    candidate["failures"] = sorted(failures)

    if failures:
        candidate["score_validation"] = "failed"
    else:
        candidate["score_validation"] = "passed"

    return candidate




EVENT_COLUMNS = [
    "season", "game_id", "event_id", "original_position", "provider_sequence",
    "period", "seconds_remaining_period", "home_score", "away_score",
    "play_type", "home_team_id", "away_team_id", "event_team_id",
    "play_text", "wallclock", "raw_event_json", "tie_order_basis",
    "event_order", "seconds_remaining_regulation",
    "home_score_before", "away_score_before", "home_score_after", "away_score_after",
    "home_points_delta", "away_points_delta", "score_attribution_status", "score_issue_codes",
]

AUDIT_COLUMNS = [
    "season", "game_id", "candidate_id", "source_path", "endpoint",
    "parameters", "downloaded_at_utc", "response_sha256", "file_sha256",
    "source_order_sha256", "ordered_content_sha256", "original_event_count",
    "event_count", "exact_duplicates_removed", "chronology",
    "tied_clock_review_required", "score_validation", "passed", "failure_reasons",
    "candidate_file", "order_validation", "ledger_validation", "ledger_issues",
]


def load_event_population(path):
    """Read the screened game population; never add games outside it."""
    population = defaultdict(set)
    with open(path, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"season", "game_id"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Event population needs columns: {required}")
        for row in reader:
            season = parse_integer(row["season"])
            game_id = identifier(row["game_id"])
            if season in (2024, 2025, 2026) and game_id is not None:
                population[season].add(game_id)
    return population


def write_csv(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_candidate_events(candidate, output_dir):
    path = output_dir / "candidates" / str(candidate["season"]) / (candidate["candidate_id"] + ".csv.gz")
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", newline="", compresslevel=1) as file:
        writer = csv.DictWriter(file, fieldnames=EVENT_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(candidate["events"])
    return path.relative_to(output_dir).as_posix()


def load_overrides(path):
    """Overrides select only already-passing candidates."""
    if not path.exists():
        write_csv(path, ["season", "game_id", "candidate_id", "reason"], [])
    overrides = {}
    with open(path, "r", encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            if not row.get("candidate_id"):
                continue
            key = (parse_integer(row["season"]), identifier(row["game_id"]))
            if key in overrides:
                raise ValueError(f"Duplicate source override: {key}")
            overrides[key] = row["candidate_id"].strip()
    return overrides


def select_game_candidate(candidates, override_id=None):
    """Return (selected candidate or None, status, explanation)."""
    passing = [c for c in candidates if not c["failures"] and c["score_validation"] == "passed"]
    if override_id is not None:
        matching = [c for c in passing if c["candidate_id"] == override_id]
        if len(matching) != 1:
            return None, "invalid_override", "override_not_a_unique_passing_candidate"
        return matching[0], "selected_override", "explicit_passing_source_override"

    if not passing:
        return None, "excluded", "no_passing_candidate"
    if len(passing) == 1:
        return passing[0], "selected", "only_passing_candidate"

    hashes = {c["ordered_content_sha256"] for c in passing}
    if None not in hashes and len(hashes) == 1:
        selected = min(passing, key=lambda c: c["candidate_id"])
        return selected, "selected_equivalent", "equivalent_passing_candidates=" + str(len(passing))

    return None, "unresolved", "different_passing_event_histories"


def event_type_catalog_row_counts(candidates):
    """Counts reflect all candidates, including competing source versions."""
    counts = Counter()
    examples = {}
    for candidate in candidates:
        for event in candidate["events"]:
            category = str(event["play_type"] or "<missing>")
            counts[category] += 1
            examples.setdefault(category, str(event["play_text"] or "")[:200])
    return [
        {"play_type": name, "event_count_all_candidates": count, "example_play_text": examples[name]}
        for name, count in sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))
    ]


def init_event_worker(data_root, output_dir, population, trusted_games):
    global _event_inputs
    _event_inputs = data_root, output_dir, population, trusted_games


def process_response(task):
    season, endpoint, path = task
    data_root, output_dir, population, trusted = _event_inputs
    try:
        candidates = extract_candidates(path, season, population[season], data_root)
    except (OSError, ValueError, TypeError, OverflowError) as error:
        return [], [], Counter(), {}, {"source_path": path.relative_to(data_root).as_posix(),
                                       "error": str(error)}
    audit, catalog, examples = [], Counter(), {}
    for candidate in candidates:
        validate_candidate_scores(candidate, trusted.get((season, candidate["game_id"])))
        candidate["candidate_file"] = write_candidate_events(candidate, output_dir)
        for event in candidate["events"]:
            category = str(event["play_type"] or "<missing>")
            catalog[category] += 1
            examples.setdefault(category, str(event["play_text"] or "")[:200])
        audit.append({
            **{field: candidate.get(field) for field in AUDIT_COLUMNS},
            "event_count": len(candidate["events"]),
            "tied_clock_review_required": bool(candidate.get("tied_clock_review_required", False)),
            "passed": not candidate["failures"] and candidate["score_validation"] == "passed",
            "failure_reasons": ";".join(candidate["failures"]),
            "ledger_issues": ";".join(candidate.get("ledger_issues", [])),
        })
        del candidate["events"]
    return candidates, audit, catalog, examples, None


def process_events(data_root, clean_dir, output_dir, seasons=(2024, 2025), workers=1):
    """Process requested seasons, one retained response at a time."""
    if not seasons or not set(seasons).issubset({2024, 2025, 2026}):
        raise ValueError("Unsupported seasons")
    population = load_event_population(clean_dir / "halftime_event_candidates.csv")
    trusted_games = load_trusted_games(clean_dir / "halftime_base.csv")
    output_dir.mkdir(parents=True, exist_ok=True)
    overrides = load_overrides(output_dir / "source_overrides.csv")

    candidates_by_game = defaultdict(list)
    audit = []
    catalog_counts = Counter()
    catalog_examples = {}
    source_errors = []
    response_counts = Counter()

    tasks = []
    for season in seasons:
        for endpoint in ("plays_date", "plays_game"):
            folder = data_root / "raw" / str(season) / endpoint
            if not folder.is_dir():
                source_errors.append({"source_path": folder.as_posix(), "error": "missing_source_directory"})
                continue
            tasks.extend((season, endpoint, file) for file in sorted(folder.glob("*.json.gz")))

    def absorb(results):
        for (season, endpoint, _), (candidates, rows, counts, examples, error) in zip(tasks, results):
            key = f"{season}/{endpoint}"
            response_counts[key] += 1
            if error:
                source_errors.append(error)
            for item in candidates:
                candidates_by_game[(season, item["game_id"])].append(item)
            audit.extend(rows)
            catalog_counts.update(counts)
            for category, sample in examples.items():
                catalog_examples.setdefault(category, sample)
            if response_counts[key] % 10 == 0:
                print(f"[EVENTS] {key}: {response_counts[key]} responses, {len(audit):,} candidates",
                      flush=True)

    inputs = (data_root, output_dir, population, trusted_games)
    if workers == 1:
        init_event_worker(*inputs)
        absorb(map(process_response, tasks))
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=init_event_worker, initargs=inputs) as pool:
            # Preserve response order when choosing representative catalog examples and source candidates.
            absorb(pool.map(process_response, tasks, chunksize=2))

    selections = []
    exclusions = []
    statuses = Counter()
    selected_count_by_season = Counter()
    for season in seasons:
        for game_id in sorted(population[season]):
            key = (season, game_id)
            candidates = candidates_by_game.get(key, [])
            chosen, status, reason = select_game_candidate(candidates, overrides.get(key))
            statuses[status] += 1
            if chosen is None:
                exclusions.append({
                    "season": season, "game_id": game_id, "status": status,
                    "reason": reason,
                    "candidate_count": len(candidates),
                    "candidate_failures": canonical_json([
                        {"candidate_id": c["candidate_id"], "failures": c["failures"]}
                        for c in candidates
                    ]),
                })
            else:
                selected_count_by_season[season] += 1
                selections.append({
                    "season": season, "game_id": game_id,
                    "candidate_id": chosen["candidate_id"],
                    "candidate_file": chosen["candidate_file"],
                    "ordered_content_sha256": chosen["ordered_content_sha256"],
                    "source_path": chosen["source_path"],
                    "status": status, "reason": reason,
                    "order_reviewed": False,
                })

    write_csv(output_dir / "event_candidate_audit.csv", AUDIT_COLUMNS, audit)
    write_csv(output_dir / "selected_events.csv", [
        "season", "game_id", "candidate_id", "candidate_file",
        "ordered_content_sha256", "source_path", "status", "reason", "order_reviewed",
    ], selections)
    write_csv(output_dir / "event_exclusions.csv", [
        "season", "game_id", "status", "reason", "candidate_count", "candidate_failures",
    ], exclusions)
    write_csv(output_dir / "event_type_catalog.csv", [
        "play_type", "event_count_all_candidates", "example_play_text",
    ], [
        {"play_type": name, "event_count_all_candidates": count,
         "example_play_text": catalog_examples[name]}
        for name, count in sorted(catalog_counts.items(), key=lambda pair: (-pair[1], pair[0]))
    ])
    write_csv(output_dir / "source_errors.csv", ["source_path", "error"], source_errors)

    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seasons": list(seasons),
        "population_source": str(clean_dir / "halftime_event_candidates.csv"),
        "trusted_scores_source": str(clean_dir / "halftime_base.csv"),
        "population_by_season": {str(s): len(population[s]) for s in seasons},
        "selected_by_season": {str(s): selected_count_by_season[s] for s in seasons},
        "candidate_count": len(audit),
        "response_counts": dict(response_counts),
        "selection_status_counts": dict(statuses),
        "source_errors": len(source_errors),
        "candidate_id_definition": "SHA256(canonical JSON of season, game_id, relative source_path, compressed file SHA256)",
        "source_order_sha256_definition": "SHA256(canonical JSON array of deduplicated raw events in source order)",
        "ordered_content_sha256_definition": "SHA256(canonical JSON array of deduplicated raw events in normalized chronological order)",
        "response_sha256_definition": "Unmodified response_sha256 metadata from provider envelope; not independently verified",
        "file_sha256_definition": "SHA256 of retained compressed .json.gz file bytes",
        "tie_policy": "Ascending exact integer sourceId within period/clock ties; reject missing/nonunique numeric sourceId",
        "validation_policy": "Both halves, expected OT periods, nondecreasing cumulative scores, trusted halftime/final match",
        "source_selection_policy": "Only passing; identical ordered content deterministic; conflicting passing sources unresolved unless passing override",
        "order_reviewed": False,
        "catalog_scope": "All candidate event rows, including competing versions, not selected-population prevalence",
    }
    with open(output_dir / "processing_summary.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print("Candidate records:", len(audit))
    print("Selection statuses:", dict(statuses))
    print("Source errors:", len(source_errors))
    print("Output directory:", output_dir)
    return summary


def run_tests():
    events = [
        {"period": 1, "seconds_remaining_period": 1200},
        {"period": 1, "seconds_remaining_period": 900},
        {"period": 2, "seconds_remaining_period": 1200},
        {"period": 2, "seconds_remaining_period": 600},
    ]
    assert detect_chronology(events) == "forward"
    assert detect_chronology(events[::-1]) == "reversed"
    assert detect_chronology([events[0], events[2], events[1]]) == "mixed"
    assert validate_event_time(events[0]) is None
    assert validate_event_time({"period": 1, "seconds_remaining_period": 1300}) == "clock_out_of_range"
    assert get_regulation_seconds(1, 600) == 1800
    assert get_regulation_seconds(2, 600) == 600
    assert get_regulation_seconds(3, 200) is None
    assert identifier(12345678901234567890123456789) == "12345678901234567890123456789"
    assert parse_integer(True) is None
    assert parse_seconds("NaN") is None

    trusted = {"halftime_home": 40, "halftime_away": 30,
               "home_final_score": 82, "away_final_score": 71, "overtime_count": 0}
    candidate = {"failures": [], "events": [
        {"period": 1, "home_score": 20, "away_score": 15},
        {"period": 1, "home_score": 40, "away_score": 30},
        {"period": 2, "home_score": 60, "away_score": 50},
        {"period": 2, "home_score": 82, "away_score": 71},
    ]}
    trusted.update({"home_team_id": "1", "away_team_id": "2"})
    for e in candidate["events"]:
        e.update({"event_team_id": None, "raw_event_json": "{}"})
    assert validate_candidate_scores(candidate, trusted)["score_validation"] == "passed"
    candidate["events"][1]["home_score"] = 39
    candidate["failures"] = []
    assert "halftime_score_mismatch" in validate_candidate_scores(candidate, trusted)["failures"]
    candidate["events"][1]["home_score"] = 40
    candidate["events"][2]["home_score"] = 35
    candidate["failures"] = []
    assert "score_decrease" in validate_candidate_scores(candidate, trusted)["failures"]
    tie = {"period": 1, "seconds_remaining_period": 100.0}
    tie_candidate = {"events": [
        {**tie, "raw_event_json": '{"sourceId":"999999999999999999202"}'},
        {**tie, "raw_event_json": '{"sourceId":"999999999999999999201"}'},
    ], "failures": []}
    order_candidate_events(tie_candidate)
    assert tie_candidate["order_validation"] == "failed"  # all-tied without anchors
    anchored = {"events": [
        {"period": 1, "seconds_remaining_period": 110.0, "raw_event_json": '{"sourceId":"999999999999999999200"}'},
        *tie_candidate["events"],
    ], "failures": []}
    order_candidate_events(anchored)
    assert anchored["order_validation"] == "passed"
    assert numeric_source_id(anchored["events"][1]) == 999999999999999999201
    assert select_game_candidate([])[1] == "excluded"
    print("All synthetic event-processing tests passed!")


# Canonical game, spread, and event-population metadata
DATA_DIR = Path("project/basketball_data")
SEASONS = (2024, 2025)
INPUT_DIR = DATA_DIR / "raw" / "initial"
OUTPUT_DIR = DATA_DIR / "clean"
TEAM_DIRECTORY_FILES = {
    2024: "b5db63bcd87856f1.json.gz",
    2025: "26db149562c8df80.json.gz",
    2026: "cc65f345378b0eee.json.gz",
}

# NOTE: The final exports are created only with --export.

# ============================================================================
# INPUT FILE HELPERS
# ============================================================================

# Read a compressed game, box, or lines JSON array.
def load_json_array(path):
    # Loads a consolidated gzip JSON array with error handling
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")

    with gzip.open(path, "rt", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError(
            f"{path} should contain a JSON array but found {type(data).__name__}"
        )
    return data


# Read the collector CSV with game-by-game coverage information.
def load_coverage(path):
    # read the collector's coverage CSV
    if not path.exists():
        raise FileNotFoundError(f"Missing coverage file: {path}")

    with open(path, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames:
            raise ValueError(f"No CSV header found in {path}")
        rows = list(reader)

    return rows, reader.fieldnames


# Find records that repeat an identifier.
def check_duplicate_keys(records, key_fields):
    # Counts any duplicate keys and shows them in terminal
    keys = []

    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Expected every record to be a dict")

        key = tuple(record.get(field) for field in key_fields)
        keys.append(key)

    counts = Counter(keys)
    duplicates = {
        key: count
        for key, count in counts.items()
        if count > 1
    }

    return duplicates




# ============================================================================
# SEASON AND TEAM DIRECTORY HELPERS
# ============================================================================

# List the cached team-directory versions for a season.
def find_team_directories(season):
    # Find available cached season team directories
    directory = DATA_DIR / "raw" / str(season) / "teams"

    if not directory.exists():
        return []

    return sorted(directory.glob("*.json.gz"))


# Check that a team or game identifier is positive.
def valid_team_id(value):
    # All team ids must be nonnegative integers
    return type(value) is int and value > 0


# Open the selected season team list and check its IDs.
def load_team_directory(season):
    # Load the explicity selected seam team directory

    filename = TEAM_DIRECTORY_FILES[season]
    path = DATA_DIR / "raw" / str(season) / "teams" / filename

    if not path.exists():
        raise FileNotFoundError(path)

    with gzip.open(path, "rt", encoding="utf-8") as file:
        envelope = json.load(file)

    if not isinstance(envelope, dict):
        raise ValueError("Team dir envelope must be a dict")

    if envelope.get("endpoint") != "/teams/directory":
        raise ValueError("Unexpected team directory endpoint")

    parameters = envelope.get("parameters", {})
    if parameters.get("season") != season:
        raise ValueError("Team directory season mismatch")

    data = envelope.get("data")

    if not isinstance(data, dict):
        raise ValueError("invalid team directory payload")

    if data.get("season") != season:
        raise ValueError("Directory payload season mismatch")

    teams = data.get("teams")
    if not isinstance(teams, list):
        raise ValueError("Team directory must contain a teams list")

    team_ids = []
    for team in teams:
        if not isinstance(team, dict):
            raise ValueError("Invald team directory entry")
        
        team_id = team.get("id")
        if not valid_team_id(team_id):
            raise ValueError(f"Invalid team ID: {team_id}")

        team_ids.append(team_id)

    if len(team_ids) != len(set(team_ids)): # set removes duplicates
        raise ValueError("Duplicate team IDs in directory")

    return set(team_ids), path, envelope


# Mark games whose two teams are in the season directory.
def add_inferred_d1_flags(records, team_ids):
    """
    Flag games where both teams appear in the directory
    """

    for record in records:
        home_id = record["home_team_id"]
        away_id = record["away_team_id"]

        record["home_in_directory"] = home_id in team_ids
        record["away_in_directory"] = away_id in team_ids

        record["inferred_d1_matchup"] = (
            record["home_in_directory"]
            and record["away_in_directory"]
        )
        record["base_eligible"] = (
            record["score_valid"]
            and record["inferred_d1_matchup"]
        )

    return records


# Print which games pass the inferred D1 screen.
def summarize_d1_matchups(records):
    """
    Summarize inclusion of the halftime baseline cohorts
    """
    score_valid = [
        record for record in records
        if record["score_valid"]
    ]
    base_games = [
        record for record in records
        if record["base_eligible"]
    ]
    non_d1 = [
        record for record in score_valid
        if not record["inferred_d1_matchup"]
    ]
    print("\nINFERRED D1 MATCHUP SCREEN")
    print(f"Score-valid games: {len(score_valid)}")
    print(f"Both teams in directory: {len(base_games)}")
    print(f"Outside inferred D1 cohort: {len(non_d1)}")

    print("\nEXCLUDED MATCHUP EXAMPLES")
    for record in non_d1[:5]:
        print(
            f"  {record['away_team']} @ {record['home_team']}"
            f" | Home listed: {record['home_in_directory']}"
            f" | Away listed: {record['away_in_directory']}"
        )

    print("\nBASE DATASET EXAMPLES")
    for record in base_games[:5]:
        print(
            f"  Game {record['game_id']}: "
            f"{record['away_team']} @ {record['home_team']} "
            f"| HT margin: {record['halftime_margin']} "
            f"| Home win: {record['home_win']}"
        )
    
    assert len(score_valid) == len(base_games) + len(non_d1)
    assert len({
        (record["season"], record["game_id"])
        for record in base_games
    }) == len(base_games)

    return base_games




# ============================================================================
# GAME AND HALFTIME VALIDATION
# ============================================================================

# Check whether a score is a whole number of zero or more.
def valid_score(value):
    # All scores must be nonnegative integers
    return type(value) is int and value >= 0


# Convert a start time into UTC.
def parse_utc_tipoff(value):
    # return the normalized UTC timestamp for tipoff time
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(
            value.replace("Z", "+00:00")
        )
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None

    return parsed.astimezone(timezone.utc).isoformat()


# Check that each half and overtime add up correctly.
def validate_periods(periods, final_score, side, reasons):
    """
    Check each team's regualtion and overtime score, differentiate OT games
    """
    if not isinstance(periods, list):
        reasons.append(f"{side}_periods_not_as_list")
        return False
    
    if len(periods) < 2:
        reasons.append(f"{side}_missing_periods")
        return False

    if not all(valid_score(value) for value in periods):
        reasons.append(f"{side}_invalid_period_score")
        return False

    if valid_score(final_score) and sum(periods) != final_score:
        reasons.append(f"{side}_period_sum_mismatch")
        return False

    return True


# Check one game and prepare its halftime information.
def validate_game(game, season, duplicate_ids):
    """
    Validate one game and produce an auditable record.
    """
    reasons = []
    game_id = game.get("id")
    home_id = game.get("homeTeamId")
    away_id = game.get("awayTeamId")

    home_score = game.get("homePoints")
    away_score = game.get("awayPoints")

    home_periods = game.get("homePeriodPoints")
    away_periods = game.get("awayPeriodPoints")

    status = game.get("status")
    tipoff = parse_utc_tipoff(game.get("startDate"))

    if not valid_team_id(game_id):
        reasons.append("invalid_game_id")

    if game_id in duplicate_ids:
        reasons.append("duplicate_game_id")

    if game.get("season") != season:
        reasons.append("season_mismatch")

    if not isinstance(status, str) or status.lower() != "final":
        print(status)
        reasons.append("not_final")

    if not valid_team_id(home_id):
        reasons.append("invalid_home_team_id")

    if not valid_team_id(away_id):
        reasons.append("invalid_away_team_id")

    if valid_team_id(home_id) and home_id == away_id:
        reasons.append("same_home_away_team")

    if tipoff is None:
        reasons.append("invalid_tipoff")

    if not valid_score(home_score):
        reasons.append("invalid_home_final_score")

    if not valid_score(away_score):
        reasons.append("invalid_away_final_score")

    if (
        valid_score(home_score)
        and valid_score(away_score)
        and home_score == away_score
    ):
        reasons.append("tied_final_score")

    home_periods_valid = validate_periods(
        home_periods, home_score, "home", reasons
    )
    away_periods_valid = validate_periods(
        away_periods, away_score, "away", reasons
    )

    if isinstance(home_periods, list) and isinstance(away_periods, list):
        if len(home_periods) != len(away_periods):
            reasons.append("unequal_period_lengths")

    if season == 2025 and game_id == 5767:
        reasons.append("documented_score_contradiction")

    halftime_home = None
    halftime_away = None
    halftime_margin = None
    second_half_home = None
    second_half_away = None
    overtime_home = None
    overtime_away = None
    overtime_count = None
    home_win = None

    if not reasons and home_periods_valid and away_periods_valid:
        halftime_home = home_periods[0]
        halftime_away = away_periods[0]
        halftime_margin = halftime_home - halftime_away

        second_half_home = home_periods[1]
        second_half_away = away_periods[1]

        # overtime totals should sum everything after the first two halves
        overtime_home = sum(home_periods[2:])
        overtime_away = sum(away_periods[2:])
        overtime_count = len(home_periods) - 2

        home_win = int(home_score > away_score)

    return {
        "season": season,
        "game_id": game_id,
        "source_id": game.get("sourceId"),
        "tipoff_utc": tipoff,
        "home_team_id": home_id,
        "away_team_id": away_id,
        "home_team": game.get("homeTeam"),
        "away_team": game.get("awayTeam"),
        "neutral_site": game.get("neutralSite"),
        "status": status,
        "home_final_score": home_score,
        "away_final_score": away_score,
        "home_period_points": json.dumps(home_periods),
        "away_period_points": json.dumps(away_periods),
        "halftime_home": halftime_home,
        "halftime_away": halftime_away,
        "halftime_margin": halftime_margin,
        "second_half_home": second_half_home,
        "second_half_away": second_half_away,
        "overtime_home": overtime_home,
        "overtime_away": overtime_away,
        "overtime_count": overtime_count,
        "home_win": home_win,
        "score_valid": len(reasons) == 0,
        "exclusion_reasons": ";".join(reasons)
    }


# Run game checks over the entire season.
def validate_games(games, season):
    """
    Validate all games, summarize exclusions, document all reasons
    """
    game_id_counts = Counter(
        game.get("id") for game in games
    )
    duplicate_ids = {
        game_id
        for game_id, count in game_id_counts.items()
        if count > 1
    }
    records = [
        validate_game(game, season, duplicate_ids)
        for game in games
    ]
    accepted = [
        record for record in records
        if record["score_valid"]
    ]
    rejected = [
        record for record in records
        if not record["score_valid"]
    ]
    reason_counts = Counter()

    for record in rejected:
        for reason in record["exclusion_reasons"].split(";"):
            reason_counts[reason] += 1

    print("\nGAME VALIDATION")
    print(f"Input records: {len(records)}")
    print(f"Accepted records: {len(accepted)}")
    print(f"Rejected records: {len(rejected)}")

    print("\nEXCLUSION REASONS")
    for reason, count in reason_counts.most_common():
        print(f"  {reason}: {count}")

    print("\nACCEPTED EXAMPLES")
    for record in accepted[:3]:
        print(
            f"  Game {record['game_id']}: "
            f"{record['away_team']} @ {record['home_team']} | "
            f"Halftime margin: {record['halftime_margin']} | "
            f"Home win: {record['home_win']}"
        )

    print("\nREJECTED EXAMPLES")
    for record in rejected[:5]:
        print(
            f"  Game {record['game_id']}: "
            f"{record['exclusion_reasons']}"
        )

    if season == 2025:
        special = [
            record for record in records
            if record["game_id"] == 5767
        ]
        print("\nGAME 5767 CHECK")
        for record in special:
            print(
                f"  Score valid: {record['score_valid']} | "
                f"Reasons: {record['exclusion_reasons']}"
            )

    return records




# -----------------------------------------------------------------------------
# FINAL AUDIT AND QUALITY CHECKS
# -----------------------------------------------------------------------------

def add_final_audit_checks(records, original_games, season):
    """Keep all score contradictions and check winner flags before exporting."""
    for record, game in zip(records, original_games):
        if record["game_id"] != game.get("id"):
            raise ValueError("Game order changed during validation")
        reasons = [r for r in record["exclusion_reasons"].split(";") if r]
        for side in ("home", "away"):
            periods = game.get(f"{side}PeriodPoints")
            final = game.get(f"{side}Points")
            # A valid list can still disagree with the final score.
            if (
                isinstance(periods, list)
                and len(periods) >= 2
                and all(type(point) is int and point >= 0 for point in periods)
                and type(final) is int and final >= 0
                and sum(periods) != final
            ):
                reason = f"{side}_period_sum_mismatch"
                if reason not in reasons:
                    reasons.append(reason)
        home = game.get("homePoints")
        away = game.get("awayPoints")
        if type(home) is int and type(away) is int and home >= 0 and away >= 0 and home != away:
            expected_home_winner = home > away
            if game.get("homeWinner") is not expected_home_winner:
                reasons.append("home_winner_flag_mismatch")
            if game.get("awayWinner") is not (not expected_home_winner):
                reasons.append("away_winner_flag_mismatch")
        record["exclusion_reasons"] = ";".join(dict.fromkeys(reasons))
        record["score_valid"] = not reasons
        # If a new issue is found, never retain derived targets for this game.
        if reasons:
            for key in (
                "halftime_home", "halftime_away", "halftime_margin",
                "second_half_home", "second_half_away", "overtime_home",
                "overtime_away", "overtime_count", "home_win"
            ):
                record[key] = None
    return records


def add_base_exclusion_reasons(records):
    """Explain why each record is or is not in the halftime base dataset."""
    for record in records:
        if not record["score_valid"]:
            record["base_exclusion_reason"] = record["exclusion_reasons"]
        elif not record["inferred_d1_matchup"]:
            record["base_exclusion_reason"] = "outside_inferred_d1_directory"
        else:
            record["base_exclusion_reason"] = ""
    return records



# ============================================================================
# PREGAME SPREAD HELPERS
# ============================================================================

# Make betting provider names easy to compare.
def normalize_provider(provider):
    # Normalizes betting-line provider for consistent matching
    if not isinstance(provider, str):
        return ""

    return re.sub(r"[^a-z0-9]", "", provider.lower())


# Read a spread only when it is a finite number.
def parse_spread(value):
    # accepts finite numeric spread, excluding bools
    if isinstance(value, bool) or value is None:
        return None
    if not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value):
        return None
    return float(value)


# Collect ESPN BET lines for each game.
def build_spread_lookup(lines, season):
    # Collect ESPN Bet spread observations by game
    observations = defaultdict(list)
    metadata_conflicts = set()

    for container in lines:
        game_id = container.get("gameId")
        if not valid_team_id(game_id):
            raise ValueError(f"Invalid line game ID: {game_id}")
        if container.get("season") != season:
            raise ValueError(f"Line container season mismatch: {game_id}")
        if not isinstance(container.get("lines"), list):
            raise ValueError(f"Invalid lines array: {game_id}")

        for line in container["lines"]:
            if not isinstance(line, dict):
                raise ValueError(f"Invalid line record: {game_id}")
            if normalize_provider(line.get("provider")) != "espnbet":
                continue

            observations[game_id].append({
                "raw_spread": line.get("spread"),
                "spread": parse_spread(line.get("spread")),
                "home_moneyline": line.get("homeMoneyline"),
                "away_moneyline": line.get("awayMoneyline"),
                "home_team": container.get("homeTeam"),
                "away_team": container.get("awayTeam"),
                "home_team_id": container.get("homeTeamId"),
                "away_team_id": container.get("awayTeamId")
            })

    return observations


# Choose a single spread only when the observations agree.
def select_spread(game, observations):
    # Select one unambiguous ESPN BET spread
    game_id = game["game_id"]
    game_lines = observations.get(game_id, [])

    valid_values = {
        line["spread"]
        for line in game_lines
        if line["spread"] is not None
    }
    has_invalid = any(line["spread"] is None for line in game_lines)

    # if observations disagree
    if len(valid_values) > 1:
        status = "conflicting"
    elif has_invalid:
        status = "invalid"
    elif len(valid_values) == 1:
        status = "usable"
    else:
        status = "missing"

    if status == "usable":
        for line in game_lines:
            if (
                line["home_team_id"] != game["home_team_id"]
                or line["away_team_id"] != game["away_team_id"]
            ):
                status = "matchup_mismatch"
                break

    selected_spread = (
        next(iter(valid_values))
        if status == "usable"
        else None
    )
    return {
        "espn_bet_spread": selected_spread,
        "spread_provider": "ESPN BET",
        "spread_status": status,
        "spread_observation_count": len(game_lines),
        "spread_distinct_values": json.dumps(
            sorted(valid_values)
        )
    }


# Add betting spreads and quality flags to game records.
def add_spread_fields(records, observations):
    # Attach spread info to every audited game
    for record in records:
        spread_info = select_spread(record, observations)
        record.update(spread_info)
        record["spread_eligible"] = (
            record["base_eligible"]
            and record["spread_status"] == "usable"
        )
    return records


# Print how many base games have usable spreads.
def summarize_spreads(records, observations):
    # report spread availbility within the base games cohort
    base_games = [record for record in records if record["base_eligible"]]
    spread_games = [record for record in base_games if record["spread_eligible"]]
    statuses = Counter(
        record["spread_status"]
        for record in base_games
    )
    print("\nESPN BET SPREAD SCREEN")
    print(f"Base games: {len(base_games)}")
    print(f"Usable spread games: {len(spread_games)}")
    for status, count in sorted(statuses.items()):
        print(f"  {status}: {count}")

    print("\nREAL SPREAD EXAMPLES")
    shown = 0
    for record in spread_games:
        game_lines = observations.get(record["game_id"], [])
        if not game_lines:
            continue
        line = game_lines[0]
        print(
            f"  {record['away_team']} @ {record['home_team']}"
        )
        print(
            f"    Home spread: {record['espn_bet_spread']}"
        )
        print(
            f"    Home moneyline: {line['home_moneyline']}"
        )
        print(
            f"    Away moneyline: {line['away_moneyline']}"
        )
        print(
            f"    Halftime margin: {record['halftime_margin']}"
        )
        shown += 1
        if shown == 5:
            break

    assert len(spread_games) == statuses["usable"]
    assert sum(statuses.values()) == len(base_games)
    return spread_games




# -----------------------------------------------------------------------------
# EVENT COVERAGE AND TEAM-BOX CHECKS
# -----------------------------------------------------------------------------

def parse_nonnegative_int(value):
    """Turn a CSV number into an integer; reject missing or negative values."""
    if isinstance(value, bool):
        return None
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if number >= 0 else None


def index_coverage(coverage, season):
    """Find coverage rows by game ID and mark any duplicate IDs."""
    lookup = {}
    duplicate_ids = set()
    for row in coverage:
        game_id = parse_nonnegative_int(row.get("game_id"))
        row_season = parse_nonnegative_int(row.get("season"))
        if game_id is None or game_id == 0:
            raise ValueError(f"Bad coverage game ID: {row.get('game_id')}")
        if row_season != season:
            raise ValueError(f"Coverage season mismatch: {row_season} != {season}")
        if game_id in lookup:
            duplicate_ids.add(game_id)
        else:
            lookup[game_id] = row
    return lookup, duplicate_ids


def index_team_boxes(boxes, season):
    """Group team box scores under the game they belong to."""
    lookup = {}
    for box in boxes:
        game_id = box.get("gameId")
        team_id = box.get("teamId")
        if not valid_team_id(game_id) or not valid_team_id(team_id):
            raise ValueError(f"Bad box game/team ID: {game_id}/{team_id}")
        if box.get("season") != season:
            raise ValueError(f"Box season mismatch for game {game_id}")
        lookup.setdefault(game_id, []).append(box)
    return lookup


def add_event_screen(records, coverage, boxes, season):
    """Mark games with basic event coverage and exactly the right two boxes."""
    coverage_lookup, duplicate_coverage_ids = index_coverage(coverage, season)
    box_lookup = index_team_boxes(boxes, season)

    for record in records:
        game_id = record["game_id"]
        coverage_row = coverage_lookup.get(game_id)
        actual_boxes = box_lookup.get(game_id, [])
        home_id = record["home_team_id"]
        away_id = record["away_team_id"]
        expected_team_ids = {home_id, away_id}
        actual_team_ids = [box["teamId"] for box in actual_boxes]

        exact_boxes = (
            len(actual_boxes) == 2
            and len(expected_team_ids) == 2
            and len(set(actual_team_ids)) == 2
            and set(actual_team_ids) == expected_team_ids
            and all(
                box.get("isHome") is (box["teamId"] == home_id)
                and box.get("opponentId") == (
                    away_id if box["teamId"] == home_id else home_id
                )
                for box in actual_boxes
            )
        )

        reasons = []
        if not record["base_eligible"]:
            reasons.append("not_base_eligible")
        if not exact_boxes:
            reasons.append("unexpected_team_boxes")
        if coverage_row is None:
            reasons.append("missing_coverage")
        elif game_id in duplicate_coverage_ids:
            reasons.append("duplicate_coverage")
        else:
            play_count = parse_nonnegative_int(coverage_row.get("play_count"))
            missing_fields = parse_nonnegative_int(
                coverage_row.get("events_missing_fields")
            )
            reported_box_count = parse_nonnegative_int(
                coverage_row.get("box_score_teams")
            )
            if play_count is None or play_count == 0:
                reasons.append("missing_plays")
            if str(coverage_row.get("final_score_seen", "")).strip().lower() != "true":
                reasons.append("final_score_not_seen")
            if missing_fields != 0:
                reasons.append("event_fields_missing")
            if str(coverage_row.get("issues") or "").strip():
                reasons.append("collector_reported_issues")
            if reported_box_count != 2:
                reasons.append("collector_box_count_mismatch")

        record["actual_box_count"] = len(actual_boxes)
        record["expected_team_boxes"] = exact_boxes
        record["coverage_present"] = coverage_row is not None
        record["coverage_play_count"] = (
            coverage_row.get("play_count") if coverage_row else None
        )
        record["coverage_final_score_seen"] = (
            coverage_row.get("final_score_seen") if coverage_row else None
        )
        record["coverage_issues"] = (
            coverage_row.get("issues") if coverage_row else None
        )
        record["event_screen_reasons"] = ";".join(reasons)
        record["event_eligible"] = not reasons
    return records


def summarize_event_candidates(records):
    """Show how many base games pass the basic event screen."""
    base = [record for record in records if record["base_eligible"]]
    candidates = [record for record in base if record["event_eligible"]]
    reasons = Counter()
    for record in base:
        reasons.update(
            reason for reason in record["event_screen_reasons"].split(";") if reason
        )

    print("\nEVENT CANDIDATE SCREEN")
    print(f"Base games: {len(base)}")
    print(f"Event candidates: {len(candidates)}")
    print(f"Excluded from event cohort: {len(base) - len(candidates)}")
    for reason, count in reasons.most_common():
        print(f"  {reason}: {count}")
    return candidates


# -----------------------------------------------------------------------------
# OUTPUT COLUMNS AND CSV EXPORT
# -----------------------------------------------------------------------------

metadata_AUDIT_COLUMNS = [
    "season", "game_id", "source_id", "tipoff_utc",
    "home_team_id", "away_team_id", "home_team", "away_team",
    "neutral_site", "status", "home_final_score", "away_final_score",
    "home_period_points", "away_period_points", "halftime_home",
    "halftime_away", "halftime_margin", "second_half_home", "second_half_away",
    "overtime_home", "overtime_away", "overtime_count", "home_win",
    "score_valid", "exclusion_reasons", "home_in_directory",
    "away_in_directory", "inferred_d1_matchup", "base_eligible",
    "base_exclusion_reason", "espn_bet_spread", "spread_provider",
    "spread_status", "spread_observation_count", "spread_distinct_values",
    "spread_eligible", "actual_box_count", "expected_team_boxes",
    "coverage_present", "coverage_play_count", "coverage_final_score_seen",
    "coverage_issues", "event_screen_reasons", "event_eligible"
]

BASE_COLUMNS = [
    "season", "game_id", "source_id", "tipoff_utc", "home_team_id",
    "away_team_id", "home_team", "away_team", "neutral_site",
    "home_final_score", "away_final_score", "halftime_home", "halftime_away",
    "halftime_margin", "second_half_home", "second_half_away",
    "overtime_home", "overtime_away", "overtime_count", "home_win",
    "inferred_d1_matchup"
]
SPREAD_COLUMNS = BASE_COLUMNS + [
    "espn_bet_spread", "spread_provider", "spread_status",
    "spread_observation_count"
]
metadata_EVENT_COLUMNS = BASE_COLUMNS + [
    "actual_box_count", "expected_team_boxes", "coverage_play_count",
    "coverage_final_score_seen", "coverage_issues", "event_eligible"
]


def metadata_write_csv(path, records, columns):
    """Write only the chosen columns, always in the same order."""
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def check_unique_keys(records, name):
    """Stop if an output would contain the same season/game twice."""
    keys = [(record["season"], record["game_id"]) for record in records]
    if len(keys) != len(set(keys)):
        raise ValueError(f"Duplicate (season, game_id) keys in {name}")


def export_datasets(all_records):
    """Check the data and save the four finished CSV files."""
    output_dir = OUTPUT_DIR
    audit = [
        record for record in all_records
        if isinstance(record["status"], str)
        and record["status"].lower() == "final"
    ]
    base = [record for record in all_records if record["base_eligible"]]
    spread = [record for record in base if record["spread_eligible"]]
    events = [record for record in base if record["event_eligible"]]
    datasets = {
        "games_audit.csv": (audit, metadata_AUDIT_COLUMNS),
        "halftime_base.csv": (base, BASE_COLUMNS),
        "halftime_spread.csv": (spread, SPREAD_COLUMNS),
        "halftime_event_candidates.csv": (events, metadata_EVENT_COLUMNS),
    }

    for name, (records, columns) in datasets.items():
        check_unique_keys(records, name)
        for record in records:
            missing = set(columns) - set(record)
            if missing:
                raise ValueError(f"Missing {name} columns: {sorted(missing)}")

    base_keys = {(r["season"], r["game_id"]) for r in base}
    for record in base:
        if not record["score_valid"] or not record["inferred_d1_matchup"]:
            raise ValueError("Invalid base inclusion")
        if record["home_win"] not in (0, 1):
            raise ValueError("Invalid home-win label")
        if record["halftime_margin"] != record["halftime_home"] - record["halftime_away"]:
            raise ValueError("Incorrect halftime margin")
        for side in ("home", "away"):
            if record[f"{side}_final_score"] != (
                record[f"halftime_{side}"]
                + record[f"second_half_{side}"]
                + record[f"overtime_{side}"]
            ):
                raise ValueError(f"Wrong {side} scoring breakdown")
    for name, records in (("spread", spread), ("events", events)):
        for record in records:
            if (record["season"], record["game_id"]) not in base_keys:
                raise ValueError(f"{name} game not in base")
    if any(r["season"] == 2025 and r["game_id"] == 5767 for r in base):
        raise ValueError("Game 5767 must be excluded")

    output_dir.mkdir(parents=True, exist_ok=True)
    print("\nFINAL EXPORTS")
    for name, (records, columns) in datasets.items():
        metadata_write_csv(output_dir / name, records, columns)
        print(f"  {name}: {len(records)} rows")
    print("\nEXPORT VERIFICATION PASSED")
    return datasets


def write_processing_summary(all_records):
    """Save how many games passed and which source files were used."""
    output_dir = OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "seasons": {},
        "directory_rule": "both_team_ids_in_selected_season_directory",
        "membership_status": "inferred_d1_not_independently_verified",
        "spread_provider": "ESPN BET",
        "spread_timestamp_status": "not_verified_closing",
        "event_screen": "provisional_basic_collector_coverage",
        "reason_counts_can_overlap": True,
    }
    for season in SEASONS:
        records = [r for r in all_records if r["season"] == season]
        final = [r for r in records if isinstance(r["status"], str) and r["status"].lower() == "final"]
        score_reasons = Counter()
        event_reasons = Counter()
        for record in final:
            score_reasons.update(r for r in record["exclusion_reasons"].split(";") if r)
        for record in records:
            if record["base_eligible"]:
                event_reasons.update(r for r in record["event_screen_reasons"].split(";") if r)
        summary["seasons"][str(season)] = {
            "input_games": len(records),
            "final_games": len(final),
            "score_valid_games": sum(r["score_valid"] for r in records),
            "halftime_base_games": sum(r["base_eligible"] for r in records),
            "halftime_spread_games": sum(r["spread_eligible"] for r in records),
            "halftime_event_candidates": sum(r["event_eligible"] for r in records),
            "base_missing_spreads": sum(r["base_eligible"] and r["spread_status"] == "missing" for r in records),
            "base_conflicting_spreads": sum(r["base_eligible"] and r["spread_status"] == "conflicting" for r in records),
            "base_unexpected_team_boxes": sum(r["base_eligible"] and not r["expected_team_boxes"] for r in records),
            "score_exclusion_reasons": dict(score_reasons),
            "event_screen_failure_reasons": dict(event_reasons),
            "source_files": {
                "games": str(INPUT_DIR / f"games_{season}.json.gz"),
                "boxes": str(INPUT_DIR / f"team_box_scores_{season}.json.gz"),
                "lines": str(INPUT_DIR / f"lines_{season}.json.gz"),
                "coverage": str(INPUT_DIR / f"coverage_{season}.csv"),
                "team_directory": str(DATA_DIR / "raw" / str(season) / "teams" / TEAM_DIRECTORY_FILES[season]),
            }
        }
    path = output_dir / "processing_summary.json"
    with open(path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    print(f"Processing summary saved: {path}")
    print("Exclusion reason counts can overlap.")


# ============================================================================
# SEASON PIPELINE AND COMMAND-LINE ENTRY POINT
# ============================================================================

# Run the whole data inspection and preparation for one season.
def inspect_season(season):
    # Loads one season and reports basic data quality

    print(f"\n{'=' * 55}")
    print(f"SEASON {season}")
    print("=" * 55)

    games = load_json_array(
        INPUT_DIR / f"games_{season}.json.gz"
    )
    boxes = load_json_array(
        INPUT_DIR / f"team_box_scores_{season}.json.gz"
    )
    lines = load_json_array(
        INPUT_DIR / f"lines_{season}.json.gz"
    )
    coverage, coverage_columns = load_coverage(
        INPUT_DIR / f"coverage_{season}.csv"
    )
    print("\nINPUT COUNTS")
    print(f"Games:           {len(games)}")
    print(f"Team boxes:      {len(boxes)}")
    print(f"Line containers: {len(lines)}")
    print(f"Coverage rows:   {len(coverage)}")
    print("\nDUPLICATE CHECKS")

    game_duplicates = check_duplicate_keys(
        games,
        ("id",)
    )
    box_duplicates = check_duplicate_keys(
        boxes,
        ("gameId", "teamId")
    )
    line_duplicates = check_duplicate_keys(
        lines,
        ("gameId",)
    )

    print(f"Duplicate game keys: {len(game_duplicates)}")
    print(f"Duplicate game/team box keys: {len(box_duplicates)}")
    print(f"Duplicate line container keys: {len(line_duplicates)}")

    # actually printed duplicated data
    for name, duplicates in [
        ("Games", game_duplicates),
        ("Boxes", box_duplicates),
        ("Lines", line_duplicates)
    ]:
        if duplicates:
            print(f"\n{name} duplicate examples:")
            for key, count in list(duplicates.items())[:5]:
                print(f"  {key}: {count} records")

    print("\nCOVERAGE FIELDS")
    print(coverage_columns)

    audit_records = validate_games(games, season)
    audit_records = add_final_audit_checks(audit_records, games, season)
    team_ids, directory_path, directory_envelope = load_team_directory(season)

    print("\nSELECTED TEAM DIRECTORY")
    print(f"File: {directory_path}")
    print(f"Unique team IDs: {len(team_ids)}")
    print(f"Downloaded: {directory_envelope.get('downloaded_at_utc')}")

    audit_records = add_inferred_d1_flags(
        audit_records,
        team_ids
    )

    base_games = summarize_d1_matchups(audit_records)
    spread_observations = build_spread_lookup(
        lines,
        season
    )
    audit_records = add_spread_fields(
        audit_records,
        spread_observations
    )
    spread_games = summarize_spreads(
        audit_records,
        spread_observations
    )
    audit_records = add_event_screen(audit_records, coverage, boxes, season)
    event_games = summarize_event_candidates(audit_records)
    audit_records = add_base_exclusion_reasons(audit_records)

    print("\nTEAM DIRECTORY CANDIDATES")

    directories = find_team_directories(season)

    if not directories:
        print("WARNING: No directory candidates found")

    for path in directories:
        print(f"  {path}")

    if len(directories) > 1:
        print("Multiple directory versions found.")
        print("Explicit selection is required before cleaning.")

    elif len(directories) == 1:
        print("One directory candidate found.")
        print("Its contents still require validation.")

    return {
        "season": season,
        "games": len(games),
        "boxes": len(boxes),
        "lines": len(lines),
        "coverage": len(coverage),
        "duplicate_games": len(game_duplicates),
        "duplicate_boxes": len(box_duplicates),
        "duplicate_lines": len(line_duplicates),
        "directory_candidates": len(directories),
        "records": audit_records
    }


def prepare_metadata(argv):
    global SEASONS, DATA_DIR, INPUT_DIR, OUTPUT_DIR
    parser = argparse.ArgumentParser(
        description="Prepare college basketball halftime data"
    )
    parser.add_argument(
        "--inspect",
        action="store_true",
        help="Run initial validation without writing cleaned data"
    )
    parser.add_argument(
        "--export",
        action="store_true",
        help="Write the cleaned CSV files and processing summary"
    )
    parser.add_argument("--seasons", nargs="+", type=int, choices=[2024, 2025, 2026], default=list(SEASONS))
    parser.add_argument("--data-root", type=Path, default=DATA_DIR)
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    SEASONS = tuple(sorted(set(args.seasons)))
    DATA_DIR = args.data_root
    INPUT_DIR = args.input_dir or DATA_DIR / "raw" / "initial"
    OUTPUT_DIR = args.output_dir or DATA_DIR / "clean"

    if not args.inspect and not args.export:
        parser.error(
            "Cleaning is not implemented yet. Use --inspect"
        )

    print("COLLEGE BASKETBALL DATA PREPARATION")
    print("Processing seasons:", SEASONS)
    print("Export mode" if args.export else "Read-only validation mode")

    summaries = []

    for season in SEASONS:
        summary = inspect_season(season)
        summaries.append(summary)

    print(f"\n{'=' * 55}")
    print("COMBINED SUMMARY")
    print("=" * 55)

    for summary in summaries:
        print(
            f"{summary['season']}: "
            f"{summary['games']} games, "
            f"{summary['duplicate_games']} duplicate game keys, "
            f"{summary['directory_candidates']} directory candidates"
        )

    print("\nInitial validation complete.")
    if args.export:
        all_records = []
        for summary in summaries:
            all_records.extend(summary["records"])
        export_datasets(all_records)
        write_processing_summary(all_records)
    else:
        print("No files were modified or generated.")



def audit_ties(events_dir, output, seasons):
    """Compare tie order on the same exported candidates and numeric score pairs."""
    totals = Counter()
    for season in seasons:
        for path in sorted((events_dir / 'candidates' / str(season)).glob('*.csv.gz')):
            groups = defaultdict(list)
            with gzip.open(path, 'rt', newline='', encoding='utf-8') as file:
                for row in csv.DictReader(file):
                    home, away = parse_integer(row['home_score']), parse_integer(row['away_score'])
                    groups[(row['period'], row['seconds_remaining_period'])].append(
                        (int(row['original_position']), home, away))
            before, after, ties = 0, 0, 0
            for rows in groups.values():
                if len(rows) < 2 or any(home is None or away is None for _, home, away in rows):
                    continue
                ties += 1
                def decreases(sequence):
                    return sum(h2 < h1 or a2 < a1 for (_, h1, a1), (_, h2, a2)
                               in zip(sequence, sequence[1:]))
                before += decreases(sorted(rows))
                after += decreases(rows)
            if ties:
                totals.update(candidates_with_comparable_ties=1, tied_groups=ties,
                              provider_order_decreases=before, numeric_source_id_order_decreases=after,
                              provider_order_affected_candidates=int(before > 0),
                              numeric_source_id_order_affected_candidates=int(after > 0))
    if not totals:
        raise ValueError('No normalized candidates with valid tied-clock scores')
    before, after = totals['provider_order_decreases'], totals['numeric_source_id_order_decreases']
    result = {'seasons': list(seasons), 'scope': 'exported normalized candidates, within-clock adjacent score transitions',
              'provider_order': 'original positions within each period and clock',
              'numeric_order': 'exported chronology with exact numeric sourceId for ties',
              **dict(totals), 'relative_reduction_percent': 100 * (before - after) / before if before else None}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print('[TIE AUDIT]', result)


def main():
    if sys.argv[1:2] == ["--prepare-metadata"]:
        prepare_metadata(sys.argv[2:])
        return
    parser = argparse.ArgumentParser(description="Normalize historical CBBD play-by-play sources")
    parser.add_argument("--data-root", type=Path, default=DATA_DIR)
    parser.add_argument("--clean-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.epilog = "Use --prepare-metadata --help for game metadata preparation."
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--audit-ties", type=Path, metavar="OUTPUT_JSON")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seasons", nargs="+", type=int, choices=[2024, 2025, 2026], default=[2024, 2025, 2026])
    args = parser.parse_args()
    if args.test:
        run_tests()
        return
    clean_dir = args.clean_dir or args.data_root / 'clean'
    output_dir = args.output_dir or clean_dir / 'events'
    if args.audit_ties:
        audit_ties(output_dir, args.audit_ties, sorted(set(args.seasons)))
        return
    if args.workers < 1:
        parser.error("--workers must be positive")
    process_events(args.data_root.resolve(), clean_dir.resolve(), output_dir.resolve(),
                   tuple(sorted(set(args.seasons))), args.workers)


if __name__ == "__main__":
    main()
