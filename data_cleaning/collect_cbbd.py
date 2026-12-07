"""Download CBBD historical data. Python 3.10+, no packages to install.

Run: python collect_cbbd.py --seasons 2024 2025 2026
The API key is read from CBBD_API_KEY or requested privately at startup.
Raw responses are cached as compressed JSON. No models are trained here.
"""

# File was created ChatGPT CODEX

import argparse
import csv
import gzip
import hashlib
import json
import os
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from getpass import getpass
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


BASE_URL = "https://api.collegebasketballdata.com"


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(temporary, "wt", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, separators=(",", ":"))
    temporary.replace(path)


def read_json(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as file:
        return json.load(file)


class Downloader:
    def __init__(self, args, key):
        self.args = args
        self.key = key
        self.calls = 0
        self.started = time.monotonic()

    def fetch(self, endpoint, parameters, folder, refresh=False):
        query = urlencode(sorted(parameters.items()))
        fingerprint = hashlib.sha256((endpoint + "?" + query).encode()).hexdigest()[:16]
        path = folder / (fingerprint + ".json.gz")
        if path.exists() and not refresh:
            try:
                return read_json(path)["data"]
            except (ValueError, OSError, EOFError, KeyError):
                print("Unreadable cache; downloading again:", path)

        for attempt in range(5):
            if self.args.max_requests and self.calls >= self.args.max_requests:
                raise RuntimeError("Your --max-requests limit was reached. Run again to resume.")
            time.sleep(self.args.delay)
            request = Request(
                BASE_URL + endpoint + "?" + query,
                headers={"Authorization": "Bearer " + self.key,
                         "Accept": "application/json",
                         "User-Agent": "CBBD-local-research-collector/1.0"},
            )
            self.calls += 1
            try:
                with urlopen(request, timeout=180) as response:
                    raw = response.read()
                data = json.loads(raw)
            except HTTPError as error:
                if error.code in (401, 403, 429):
                    raise RuntimeError(
                        f"HTTP {error.code}: check your API key, endpoint access, and remaining quota. "
                        "Saved batches are safe; rerun after resolving this."
                    ) from None
                if error.code < 500 or attempt == 4:
                    raise RuntimeError(f"HTTP {error.code} for {endpoint}; saved batches are safe.") from None
                print(f"Server error {error.code}; retrying.")
                time.sleep(2 ** (attempt + 1))
                continue
            except (URLError, TimeoutError, OSError, ValueError) as error:
                if attempt == 4:
                    raise RuntimeError(f"Could not download {endpoint}: {type(error).__name__}. Rerun to resume.") from None
                print("Connection/response problem; retrying.")
                time.sleep(2 ** (attempt + 1))
                continue

            if not isinstance(data, (list, dict)):
                raise RuntimeError(f"Unexpected response from {endpoint}; not saved as a completed batch.")
            save_json(path, {"endpoint": endpoint, "parameters": parameters,
                            "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
                            "response_sha256": hashlib.sha256(raw).hexdigest(), "data": data})
            minutes = (time.monotonic() - self.started) / 60
            print(f"Request {self.calls} | {minutes:.1f} min | {endpoint} {parameters} | {len(data):,} items", flush=True)
            return data


def month_windows(season):
    # Ending-year seasons: July of previous year through June of ending year.
    start = datetime(season - 1, 7, 1, tzinfo=timezone.utc)
    end = datetime(season, 7, 1, tzinfo=timezone.utc)
    while start < end:
        next_month = (start.replace(day=28) + timedelta(days=4)).replace(day=1)
        yield start, next_month
        start = next_month


def stamp(value):
    return value.isoformat(timespec="seconds").replace("+00:00", "Z")


def get_window(downloader, endpoint, season, start, end):
    parameters = {"season": season, "startDateRange": stamp(start), "endDateRange": stamp(end)}
    folder = downloader.args.output / "raw" / str(season) / endpoint.strip("/").replace("/", "_")
    rows = downloader.fetch(endpoint, parameters, folder)
    if not isinstance(rows, list):
        raise RuntimeError(f"Expected an array from {endpoint}. Check the API response/schema.")
    # Conservatively split on row count, even if the provider caps games instead.
    if len(rows) >= 3000:
        if end - start <= timedelta(seconds=2):
            raise RuntimeError("Cannot safely split a capped batch further.")
        middle = start + timedelta(seconds=int((end - start).total_seconds() / 2))
        return (get_window(downloader, endpoint, season, start, middle)
                + get_window(downloader, endpoint, season, middle, end))
    return rows


def collect_table(downloader, endpoint, season):
    unique = {}
    for start, end in month_windows(season):
        for row in get_window(downloader, endpoint, season, start, end):
            # Date ranges overlap at midnight; these keys remove duplicates.
            if endpoint == "/games":
                key = row["id"]
            elif endpoint == "/games/teams":
                key = (row["gameId"], row["teamId"])
            else:
                key = row["gameId"]
            unique[key] = row
    return list(unique.values())


def game_date(game):
    value = game.get("startDate")
    if not value:
        raise RuntimeError(f"Final game {game.get('id')} has no startDate; cannot plan daily plays.")
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc).date().isoformat()


def examine_plays(plays, game):
    required = ("period", "clock", "homeScore", "awayScore", "playType")
    missing = sum(any(play.get(field) is None for field in required) for play in plays)
    periods = {play.get("period") for play in plays}
    final_seen = any(play.get("homeScore") == game.get("homePoints")
                     and play.get("awayScore") == game.get("awayPoints") for play in plays)
    issues = []
    if not plays:
        issues.append("missing_plays")
    else:
        if not {1, 2}.issubset(periods):
            issues.append("missing_regulation_period")
        if not final_seen:
            issues.append("final_score_not_seen")
        if missing:
            issues.append("missing_event_fields")
    return {"play_count": len(plays), "final_score_seen": final_seen,
            "events_missing_fields": missing, "issues": issues}


def write_csv(path, rows, fields):
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def collect_season(downloader, season):
    root = downloader.args.output
    initial = root / "raw" / "initial"
    print(f"\n=== {season - 1}-{str(season)[-2:]} ===", flush=True)
    downloader.fetch("/teams/directory", {"season": season}, root / "raw" / str(season) / "teams")
    games = collect_table(downloader, "/games", season)
    if not games:
        raise RuntimeError(f"Season {season}: no games returned; not treating this as a complete season.")
    save_json(initial / f"games_{season}.json.gz", games)
    final_games = {game["id"]: game for game in games if game.get("status") == "final"}
    if not final_games:
        raise RuntimeError(f"Season {season}: no final games returned.")
    dates = sorted({game_date(game) for game in final_games.values()})
    print(f"{len(final_games):,} final games on {len(dates)} UTC dates.")
    print(f"Planned daily play calls: {len(dates)}; box-score/line base calls: 24 (plus any splits).")
    if downloader.args.inventory_only:
        return {"season": season, "final_games": len(final_games), "play_dates": len(dates)}

    boxes = collect_table(downloader, "/games/teams", season)
    lines = collect_table(downloader, "/lines", season)
    save_json(initial / f"team_box_scores_{season}.json.gz", boxes)
    save_json(initial / f"lines_{season}.json.gz", lines)
    box_teams = defaultdict(set)
    for row in boxes:
        box_teams[row["gameId"]].add(row["teamId"])
    line_games = {row["gameId"] for row in lines if any(
        any(line.get(field) is not None for field in ("spread", "homeMoneyline", "awayMoneyline"))
        for line in (row.get("lines") or []))}

    # Retain all daily event responses unchanged. Examine one date at a time.
    checks = {}
    for index, date in enumerate(dates, 1):
        print(f"Plays: date {index}/{len(dates)} ({date})", flush=True)
        plays = downloader.fetch("/plays/date", {"date": date, "shootingPlaysOnly": "false"},
                                 root / "raw" / str(season) / "plays_date")
        if not isinstance(plays, list):
            raise RuntimeError("Expected an array from /plays/date.")
        grouped = defaultdict(list)
        for play in plays:
            grouped[play["gameId"]].append(play)
        # Also accept any other known game returned in the same date response.
        for game_id, game_plays in grouped.items():
            if game_id in final_games:
                checks[game_id] = examine_plays(game_plays, final_games[game_id])

    # A small repair budget avoids spending thousands of calls on unavailable games.
    repair_count = 0
    for game_id, game in final_games.items():
        result = checks.get(game_id, examine_plays([], game))
        if result["issues"] and repair_count < downloader.args.max_repair:
            repair_count += 1
            print(f"Checking individual game {game_id} ({repair_count}/{downloader.args.max_repair} repairs).")
            plays = downloader.fetch(f"/plays/game/{game_id}", {"shootingPlaysOnly": "false"},
                                     root / "raw" / str(season) / "plays_game",
                                     refresh=downloader.args.refresh_repairs)
            if not isinstance(plays, list):
                raise RuntimeError("Expected an array from /plays/game/{gameId}.")
            checks[game_id] = examine_plays(plays, game)

    rows = []
    for game_id, game in final_games.items():
        result = checks.get(game_id, examine_plays([], game))
        rows.append({"game_id": game_id, "season": season, "away": game.get("awayTeam"),
                     "home": game.get("homeTeam"), "play_count": result["play_count"],
                     "box_score_teams": len(box_teams[game_id]), "has_pregame_line": game_id in line_games,
                     "final_score_seen": result["final_score_seen"],
                     "events_missing_fields": result["events_missing_fields"],
                     "issues": ";".join(result["issues"])})
    fields = ["game_id", "season", "away", "home", "play_count", "box_score_teams",
              "has_pregame_line", "final_score_seen", "events_missing_fields", "issues"]
    write_csv(initial / f"coverage_{season}.csv", rows, fields)
    review = sum(bool(row["issues"]) or row["box_score_teams"] < 2 for row in rows)
    summary = {"season": season, "final_games": len(final_games), "play_dates": len(dates),
               "play_records_counted": sum(row["play_count"] for row in rows),
               "games_with_plays": sum(row["play_count"] > 0 for row in rows),
               "games_needing_review": review,
               "games_with_pregame_line": sum(row["has_pregame_line"] for row in rows),
               "note": "Basic coverage checks only; event ordering, possessions, and feature leakage still require cleaning."}
    print(json.dumps(summary, indent=2), flush=True)
    save_json(initial / f"summary_{season}.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seasons", nargs="+", type=int, default=[2024, 2025, 2026])
    parser.add_argument("--output", type=Path, default=Path("project/basketball_data"))
    parser.add_argument("--delay", type=float, default=1.0, help="Pause between requests; default 1 second.")
    parser.add_argument("--max-requests", type=int, default=0, help="Maximum NEW requests this run, including retries; 0 means no local cap.")
    parser.add_argument("--max-repair", type=int, default=50, help="Maximum individual-game repairs PER SEASON.")
    parser.add_argument("--refresh-repairs", action="store_true", help="Refetch individual repairs to check for provider corrections.")
    parser.add_argument("--inventory-only", action="store_true", help="Download teams/games and count play dates without collecting plays.")
    args = parser.parse_args()
    if args.delay < 0 or args.max_requests < 0 or args.max_repair < 0:
        parser.error("Delay and limits must be nonnegative.")
    key = os.environ.get("CBBD_API_KEY", "").strip() or getpass("Paste your CBBD API key (hidden): ").strip()
    if not key:
        parser.error("An API key is required.")
    args.output = args.output.expanduser().resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    print("Saving data to:", args.output, flush=True)
    downloader = Downloader(args, key)
    try:
        downloader.fetch("/plays/types", {}, args.output / "raw" / "play_types")
        for season in sorted(set(args.seasons)):
            collect_season(downloader, season)
    except (RuntimeError, KeyError, TypeError, ValueError) as error:
        print("\nSTOPPED:", error)
        print("Rerun the same command to reuse saved batches.")
        return 1
    except KeyboardInterrupt:
        print("\nStopped by you. Rerun the same command to resume.")
        return 130
    finally:
        minutes = (time.monotonic() - downloader.started) / 60
        print(f"\nNew requests this run: {downloader.calls}; elapsed: {minutes:.1f} minutes.")
    print("Download pass finished. Read coverage_*.csv before building model features.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
