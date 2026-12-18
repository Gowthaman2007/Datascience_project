"""Player comparisons, innings consistency and phase/trend analytics."""
from __future__ import annotations
import numpy as np
import pandas as pd

def consistency_table(batting_innings: pd.DataFrame, minimum_innings: int = 5) -> pd.DataFrame:
    if batting_innings.empty:
        return pd.DataFrame()
    out = batting_innings.groupby("batter", as_index=False).agg(
        innings=("runs", "size"), mean_runs=("runs", "mean"), std_runs=("runs", "std"),
        median_runs=("runs", "median"), fifty_plus=("runs", lambda x: int((x >= 50).sum())),
        ducks=("runs", lambda x: int((x == 0).sum())),
    ).rename(columns={"batter": "player"})
    out = out.loc[out["innings"] >= minimum_innings].copy()
    out["coefficient_of_variation"] = out["std_runs"] / out["mean_runs"].replace(0, np.nan)
    out["consistency_score"] = (100 / (1 + out["coefficient_of_variation"].fillna(1))).clip(0, 100)
    return out.sort_values(["consistency_score", "innings"], ascending=[False, False])

def player_phase_summary(deliveries: pd.DataFrame, player: str) -> pd.DataFrame:
    d = deliveries.loc[deliveries["batter"].eq(player)].copy()
    if d.empty:
        return pd.DataFrame()
    d["phase"] = np.select([d["over"] < 6, d["over"] < 15], ["Powerplay", "Middle"], default="Death")
    d["batter_ball"] = d["wide"].eq(0).astype(int)
    out = d.groupby("phase", as_index=False).agg(
        runs=("batter_runs", "sum"), balls=("batter_ball", "sum"),
        fours=("batter_runs", lambda x: int(x.eq(4).sum())),
        sixes=("batter_runs", lambda x: int(x.eq(6).sum())),
        dots=("batter_runs", lambda x: int(x.eq(0).sum())),
    )
    out["strike_rate"] = out["runs"] * 100 / out["balls"].replace(0, np.nan)
    return out

def player_season_trend(player_season: pd.DataFrame, player: str) -> pd.DataFrame:
    if player_season.empty:
        return pd.DataFrame()
    return player_season.loc[player_season["player"].eq(player)].sort_values("season")

def compare_players(batting: pd.DataFrame, bowling: pd.DataFrame, player_a: str, player_b: str) -> pd.DataFrame:
    rows = []
    for player in [player_a, player_b]:
        b = batting.loc[batting["batter"].eq(player)]
        w = bowling.loc[bowling["player"].eq(player)]
        rows.append({
            "player": player, "runs": int(b["runs"].sum()) if not b.empty else 0,
            "batting_average": b["average"].iloc[0] if not b.empty else np.nan,
            "strike_rate": b["strike_rate"].iloc[0] if not b.empty else np.nan,
            "fours": int(b["fours"].sum()) if not b.empty else 0,
            "sixes": int(b["sixes"].sum()) if not b.empty else 0,
            "wickets": int(w["wickets"].sum()) if not w.empty else 0,
            "economy": w["economy"].iloc[0] if not w.empty else np.nan,
        })
    return pd.DataFrame(rows)
