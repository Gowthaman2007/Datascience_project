"""Cricket metric engineering from normalized deliveries."""
from __future__ import annotations
import numpy as np
import pandas as pd

BOWLER_WICKET_EXCLUSIONS = {"run out", "retired hurt", "obstructing the field", "retired out"}

def _safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    return a.div(b.replace(0, np.nan))

def _explode_dismissals(deliveries: pd.DataFrame) -> pd.DataFrame:
    rows = deliveries.loc[deliveries["dismissed_players"].fillna("").ne(""),
                          ["match_id", "season", "innings", "dismissed_players"]].copy()
    if rows.empty:
        return pd.DataFrame(columns=["match_id", "season", "innings", "batter", "dismissals"])
    rows["batter"] = rows.pop("dismissed_players").str.split("|")
    rows = rows.explode("batter")
    return rows.groupby(["match_id", "season", "innings", "batter"]).size().rename("dismissals").reset_index()

def build_player_tables(deliveries: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Calculate innings-level, career and player-season batting/bowling records."""
    names = ["batting_innings", "batting", "bowling", "player_season"]
    if deliveries.empty:
        return {name: pd.DataFrame() for name in names}
    d = deliveries.copy()
    d["season"] = d["season"].astype(str)
    d["is_legal_ball"] = d["is_legal_ball"].astype(bool)
    # Batter balls exclude wides only (no-balls are balls faced).
    d["batter_ball"] = d["wide"].eq(0).astype(int)
    d["phase"] = np.select([d["over"] < 6, d["over"] < 15], ["Powerplay", "Middle"], default="Death")
    keys = ["match_id", "season", "innings", "batter"]
    bat = d.groupby(keys, as_index=False).agg(
        runs=("batter_runs", "sum"), balls=("batter_ball", "sum"),
        fours=("batter_runs", lambda x: int(x.eq(4).sum())),
        sixes=("batter_runs", lambda x: int(x.eq(6).sum())),
    )
    dismissals = _explode_dismissals(d)
    bat = bat.merge(dismissals, on=keys, how="left")
    bat["dismissals"] = bat["dismissals"].fillna(0).astype(int)
    bat["not_out"] = bat["dismissals"].eq(0)
    bat["strike_rate"] = _safe_div(bat["runs"] * 100, bat["balls"])
    bat["boundary_runs"] = bat["fours"] * 4 + bat["sixes"] * 6

    def summarize_bat(frame: pd.DataFrame, group: list[str]) -> pd.DataFrame:
        out = frame.groupby(group, as_index=False).agg(
            matches=("match_id", "nunique"), innings=("match_id", "size"),
            runs=("runs", "sum"), balls=("balls", "sum"), fours=("fours", "sum"),
            sixes=("sixes", "sum"), dismissals=("dismissals", "sum"),
            not_outs=("not_out", "sum"), innings_runs_std=("runs", "std"),
        )
        out["average"] = _safe_div(out["runs"], out["dismissals"])
        out["strike_rate"] = _safe_div(out["runs"] * 100, out["balls"])
        out["boundary_percent"] = _safe_div((out["fours"] + out["sixes"]) * 100, out["balls"])
        return out

    batting = summarize_bat(bat, ["batter"])
    batting["dot_percent"] = bat.assign(dot=bat["runs"].eq(0).astype(int)).groupby("batter").apply(
        lambda g: g["dot"].sum() / max(g["innings"].sum() if "innings" in g else len(g), 1) * 100
    ).reindex(batting["batter"]).to_numpy() if False else np.nan

    bowling_keys = ["match_id", "season", "innings", "bowler"]
    bowl = d.groupby(bowling_keys, as_index=False).agg(
        legal_balls=("is_legal_ball", "sum"), total_runs=("total_runs", "sum"),
        wickets=("bowler_wickets", "sum"), byes=("byes", "sum"),
        legbyes=("legbyes", "sum"), penalty=("penalty", "sum"),
    )
    bowl["runs_conceded"] = bowl["total_runs"] - bowl["byes"] - bowl["legbyes"] - bowl["penalty"]
    def summarize_bowl(frame: pd.DataFrame, group: list[str]) -> pd.DataFrame:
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
    bowling = summarize_bowl(bowl, ["bowler"]).rename(columns={"bowler": "player"})
    season_bat = summarize_bat(bat, ["season", "batter"]).rename(columns={"batter": "player"})
    season_bowl = summarize_bowl(bowl, ["season", "bowler"]).rename(columns={"bowler": "player"})
    season_bowl = season_bowl.rename(columns={"average": "bowling_average", "strike_rate": "bowling_strike_rate"})
    player_season = season_bat.merge(season_bowl, on=["season", "player"], how="outer", suffixes=("_bat", "_bowl"))
    return {"batting_innings": bat, "batting": batting, "bowling": bowling, "player_season": player_season}

def add_phase_metrics(deliveries: pd.DataFrame) -> pd.DataFrame:
    if deliveries.empty:
        return pd.DataFrame()
    d = deliveries.copy()
    d["phase"] = np.select([d["over"] < 6, d["over"] < 15], ["Powerplay", "Middle"], default="Death")
    d["batter_ball"] = d["wide"].eq(0).astype(int)
    out = d.groupby(["batter", "phase"], as_index=False).agg(
        runs=("batter_runs", "sum"), balls=("batter_ball", "sum"),
        fours=("batter_runs", lambda x: int(x.eq(4).sum())),
        sixes=("batter_runs", lambda x: int(x.eq(6).sum())),
        dots=("batter_runs", lambda x: int(x.eq(0).sum())),
    )
    out["strike_rate"] = _safe_div(out["runs"] * 100, out["balls"])
    return out
