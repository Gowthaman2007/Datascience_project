"""Cricket metric engineering from normalized deliveries."""
from __future__ import annotations
import numpy as np
import pandas as pd

BOWLER_WICKET_EXCLUSIONS = {"run out", "retired hurt", "obstructing the field", "retired out"}

def _safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    return a.div(b.replace(0, np.nan))

def _explode_dismissals(deliveries: pd.DataFrame) -> pd.DataFrame:
    rows = deliveries.loc[deliveries["dismissed_players"].fillna("").ne(""),
                          ["match_id", "season", "innings", "dismissed_players", "wicket_kinds"]].copy()
    if rows.empty:
        return pd.DataFrame(columns=["match_id", "season", "innings", "batter", "dismissals"])
    def valid_batters(row):
        names = str(row["dismissed_players"]).split("|")
        kinds = str(row["wicket_kinds"] or "").split("|")
        return [name for idx, name in enumerate(names)
                if name and (idx >= len(kinds) or kinds[idx].strip().lower() != "retired hurt")]
    rows["batter"] = rows.apply(valid_batters, axis=1)
    rows = rows.explode("batter").dropna(subset=["batter"])
    rows = rows.loc[rows["batter"].ne("")]
    if rows.empty:
        return pd.DataFrame(columns=["match_id", "season", "innings", "batter", "dismissals"])
    return rows.groupby(["match_id", "season", "innings", "batter"]).size().rename("dismissals").reset_index()

def _batting_summary(frame: pd.DataFrame, group: list[str]) -> pd.DataFrame:
    out = frame.groupby(group, as_index=False).agg(
        matches=("match_id", "nunique"), innings=("match_id", "size"),
        runs=("runs", "sum"), balls=("balls", "sum"), fours=("fours", "sum"),
        sixes=("sixes", "sum"), dismissals=("dismissals", "sum"),
        not_outs=("not_out", "sum"), innings_runs_std=("runs", "std"), dots=("dots", "sum"),
    )
    out["average"] = _safe_div(out["runs"], out["dismissals"])
    out["strike_rate"] = _safe_div(out["runs"] * 100, out["balls"])
    out["boundary_percent"] = _safe_div((out["fours"] + out["sixes"]) * 100, out["balls"])
    out["dot_percent"] = _safe_div(out["dots"] * 100, out["balls"])
    return out

def _bowling_summary(frame: pd.DataFrame, group: list[str]) -> pd.DataFrame:
    out = frame.groupby(group, as_index=False).agg(
        matches=("match_id", "nunique"), innings=("match_id", "size"),
        legal_balls=("legal_balls", "sum"), runs_conceded=("runs_conceded", "sum"),
        wickets=("wickets", "sum"),
    )
    out["overs"] = out["legal_balls"] / 6
    out["economy"] = _safe_div(out["runs_conceded"] * 6, out["legal_balls"])
    out["average"] = _safe_div(out["runs_conceded"], out["wickets"])
    out["strike_rate"] = _safe_div(out["legal_balls"], out["wickets"])
    return out

def build_player_tables(deliveries: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Calculate innings-level, career and player-season batting/bowling records."""
    names = ["batting_innings", "batting", "bowling", "player_season"]
    if deliveries.empty:
        return {name: pd.DataFrame() for name in names}
    d = deliveries.copy()
    if "format" not in d.columns: d["format"] = "Unknown"
    if "competition" not in d.columns: d["competition"] = "Unspecified"
    d["season"] = d["season"].astype(str)
    d["is_legal_ball"] = d["is_legal_ball"].astype(bool)
    d["batter_ball"] = d["wide"].eq(0).astype(int)
    d["dot_ball"] = d["is_legal_ball"] & d["total_runs"].eq(0)
    keys = ["match_id", "season", "innings", "batter"]
    bat = d.groupby(keys, as_index=False).agg(
        runs=("batter_runs", "sum"), balls=("batter_ball", "sum"),
        fours=("batter_runs", lambda x: int(x.eq(4).sum())),
        sixes=("batter_runs", lambda x: int(x.eq(6).sum())),
        dots=("dot_ball", "sum"),
    )
    bat = bat.merge(_explode_dismissals(d), on=keys, how="left")
    bat["dismissals"] = bat["dismissals"].fillna(0).astype(int)
    bat["not_out"] = bat["dismissals"].eq(0)
    bat["strike_rate"] = _safe_div(bat["runs"] * 100, bat["balls"])

    bowling_keys = ["match_id", "season", "innings", "bowler"]
    bowl = d.groupby(bowling_keys, as_index=False).agg(
        legal_balls=("is_legal_ball", "sum"), total_runs=("total_runs", "sum"),
        wickets=("bowler_wickets", "sum"), byes=("byes", "sum"),
        legbyes=("legbyes", "sum"), penalty=("penalty", "sum"),
    )
    bowl["runs_conceded"] = bowl["total_runs"] - bowl["byes"] - bowl["legbyes"] - bowl["penalty"]
    batting = _batting_summary(bat.merge(d[["match_id", "format"]].drop_duplicates(), on="match_id", how="left"), ["format", "batter"])
    bowling = _bowling_summary(bowl.merge(d[["match_id", "format"]].drop_duplicates(), on="match_id", how="left"), ["format", "bowler"]).rename(columns={"bowler": "player"})
    season_bat = _batting_summary(bat.merge(d[["match_id", "format"]].drop_duplicates(), on="match_id", how="left"), ["format", "season", "batter"]).rename(columns={"batter": "player"})
    season_bowl = _bowling_summary(bowl.merge(d[["match_id", "format"]].drop_duplicates(), on="match_id", how="left"), ["format", "season", "bowler"]).rename(
        columns={"bowler": "player", "average": "bowling_average", "strike_rate": "bowling_strike_rate"}
    )
    # Retain only bowling measures here so batting innings/average columns remain unambiguous.
    season_bowl = season_bowl.drop(columns=["matches", "innings"])
    player_season = season_bat.merge(season_bowl, on=["format", "season", "player"], how="outer")
    return {"batting_innings": bat, "batting": batting, "bowling": bowling, "player_season": player_season}

def add_phase_metrics(deliveries: pd.DataFrame) -> pd.DataFrame:
    if deliveries.empty:
        return pd.DataFrame()
    d = deliveries.copy()
    d["phase"] = np.select([d["over"] < 6, d["over"] < 15], ["Powerplay", "Middle"], default="Death")
    d["batter_ball"] = d["wide"].eq(0).astype(int)
    d["dot_ball"] = d["is_legal_ball"].astype(bool) & d["total_runs"].eq(0)
    if "format" not in d.columns: d["format"] = "Unknown"
    out = d.groupby(["format", "batter", "phase"], as_index=False).agg(
        runs=("batter_runs", "sum"), balls=("batter_ball", "sum"),
        fours=("batter_runs", lambda x: int(x.eq(4).sum())),
        sixes=("batter_runs", lambda x: int(x.eq(6).sum())),
        dots=("dot_ball", "sum"),
    )
    out["strike_rate"] = _safe_div(out["runs"] * 100, out["balls"])
    out["dot_percent"] = _safe_div(out["dots"] * 100, out["balls"])
    return out
