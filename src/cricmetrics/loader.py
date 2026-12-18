"""Load Cricsheet JSON matches and normalize ball-by-ball deliveries."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import pandas as pd

def load_cricsheet_matches(path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return match metadata and normalized delivery rows from JSON files."""
    root = Path(path)
    files = sorted(root.rglob("*.json")) if root.exists() else []
    match_rows: list[dict[str, Any]] = []
    delivery_rows: list[dict[str, Any]] = []
    for file in files:
        try:
            with file.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
            info = payload.get("info", {})
            dates = info.get("dates") or [None]
            teams = info.get("teams") or []
            match_id = file.stem
            outcome = info.get("outcome") or {}
            toss = info.get("toss") or {}
            match_rows.append({
                "match_id": match_id, "date": str(dates[0]) if dates[0] else None,
                "season": str(info.get("season", "")), "venue": info.get("venue", "Unknown"),
                "city": info.get("city", "Unknown"),
                "team1": teams[0] if len(teams) > 0 else "Unknown",
                "team2": teams[1] if len(teams) > 1 else "Unknown",
                "winner": outcome.get("winner"), "toss_winner": toss.get("winner"),
                "toss_decision": toss.get("decision"), "source_file": file.name,
            })
            for innings_index, innings in enumerate(payload.get("innings", []), start=1):
                innings_no = int(innings.get("innings", innings_index))
                batting_team = innings.get("team", "Unknown")
                for over_index, over in enumerate(innings.get("overs", [])):
                    over_no = int(over.get("over", over_index))
                    for ball_index, delivery in enumerate(over.get("deliveries", []), start=1):
                        extras = delivery.get("extras") or {}
                        wickets = delivery.get("wickets") or []
                        runs = delivery.get("runs") or {}
                        kinds = [str(w.get("kind", "")).lower() for w in wickets]
                        dismissed = [str(w.get("player_out", "")) for w in wickets]
                        batter = delivery.get("batter") or delivery.get("batsman") or "Unknown"
                        delivery_rows.append({
                            "match_id": match_id, "date": str(dates[0]) if dates[0] else None,
                            "season": str(info.get("season", "")), "venue": info.get("venue", "Unknown"),
                            "innings": innings_no, "batting_team": batting_team,
                            "over": over_no, "ball_in_over": ball_index,
                            "batter": batter, "bowler": delivery.get("bowler", "Unknown"),
                            "non_striker": delivery.get("non_striker", "Unknown"),
                            "batter_runs": int(runs.get("batter", 0)),
                            "total_runs": int(runs.get("total", runs.get("batter", 0))),
                            "wide": int(extras.get("wides", 0)),
                            "noballs": int(extras.get("noballs", 0)),
                            "byes": int(extras.get("byes", 0)),
                            "legbyes": int(extras.get("legbyes", 0)),
                            "penalty": int(extras.get("penalty", 0)),
                            "is_legal_ball": not bool(extras.get("wides") or extras.get("noballs")),
                            "wicket_count": len(wickets), "wicket_kinds": "|".join(kinds),
                            "dismissed_players": "|".join(dismissed),
                            "bowler_wickets": sum(k not in {"run out", "retired hurt", "obstructing the field", "retired out"} for k in kinds),
                        })
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            print(f"Skipping {file}: {exc}")
    matches, deliveries = pd.DataFrame(match_rows), pd.DataFrame(delivery_rows)
    if not deliveries.empty:
        deliveries["date"] = pd.to_datetime(deliveries["date"], errors="coerce")
        deliveries["season"] = deliveries["season"].astype(str)
    return matches, deliveries

def load_processed_data(directory: str | Path) -> dict[str, pd.DataFrame]:
    root = Path(directory)
    names = ["matches", "deliveries", "batting_innings", "batting", "bowling", "player_season", "phase_metrics"]
    return {name: pd.read_csv(root / f"{name}.csv") for name in names if (root / f"{name}.csv").exists()}
