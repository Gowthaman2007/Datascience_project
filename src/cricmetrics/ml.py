"""Exploratory clustering, PCA, similar-player search and lagged forecast."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import silhouette_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity

def make_player_feature_table(batting: pd.DataFrame, bowling: pd.DataFrame,
                              min_innings: int = 5, min_balls: int = 30) -> tuple[pd.DataFrame, list[str]]:
    bat = batting.rename(columns={"batter": "player"}).copy()
    bowl = bowling.copy()
    if bat.empty:
        bat = pd.DataFrame(columns=["player", "runs", "average", "strike_rate", "fours", "sixes", "innings", "balls"])
    if bowl.empty:
        bowl = pd.DataFrame(columns=["player", "economy", "wickets", "legal_balls"])
    keep_bowl = [c for c in ["player", "economy", "wickets", "legal_balls"] if c in bowl.columns]
    merged = bat.merge(bowl[keep_bowl], on="player", how="outer")
    for col in ["runs", "average", "strike_rate", "fours", "sixes", "innings", "balls", "economy", "wickets", "legal_balls"]:
        if col not in merged: merged[col] = np.nan
    merged["innings"] = merged["innings"].fillna(0)
    eligible = merged.loc[(merged["innings"] >= min_innings) | (merged["legal_balls"].fillna(0) >= min_balls)].copy()
    columns = [c for c in ["runs", "average", "strike_rate", "fours", "sixes", "innings", "economy", "wickets"] if eligible[c].notna().any()]
    if columns:
        eligible[columns] = eligible[columns].replace([np.inf, -np.inf], np.nan)
        eligible[columns] = eligible[columns].fillna(eligible[columns].median()).fillna(0)
    return eligible.reset_index(drop=True), columns

def cluster_players(features: pd.DataFrame, columns: list[str], n_clusters: int = 4) -> tuple[pd.DataFrame, dict]:
    if not columns or len(features) < 3:
        return pd.DataFrame(), {"error": "Not enough player profiles for clustering."}
    k = min(max(2, int(n_clusters)), len(features) - 1)
    matrix = StandardScaler().fit_transform(features[columns])
    labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(matrix)
    result = features[["player"]].copy()
    result["cluster"] = labels.astype(int)
    score = float(silhouette_score(matrix, labels)) if 1 < len(set(labels)) < len(matrix) else None
    return result, {"clusters": k, "silhouette_score": score, "features": columns}

def pca_projection(features: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    if len(features) < 3 or len(columns) < 2: return pd.DataFrame()
    matrix = StandardScaler().fit_transform(features[columns])
    coords = PCA(n_components=2, random_state=42).fit_transform(matrix)
    return pd.DataFrame({"player": features["player"].to_numpy(), "PC1": coords[:, 0], "PC2": coords[:, 1]})

def similar_players(features: pd.DataFrame, columns: list[str], player: str, limit: int = 5) -> pd.DataFrame:
    if features.empty or player not in set(features["player"]) or not columns:
        return pd.DataFrame(columns=["player", "similarity"])
    matrix = StandardScaler().fit_transform(features[columns])
    scores = cosine_similarity(matrix)
    position = int(np.flatnonzero(features["player"].to_numpy() == player)[0])
    result = pd.DataFrame({"player": features["player"].to_numpy(), "similarity": scores[position]})
    return result.loc[result["player"] != player].sort_values("similarity", ascending=False).head(limit)

def forecast_experiment(player_season: pd.DataFrame) -> dict:
    """Forecast season runs using only that player's previous observed season stats."""
    required = {"season", "player", "runs", "strike_rate", "innings", "average"}
    if player_season.empty or not required.issubset(player_season.columns):
        return {"error": "Player-season dataset is incomplete. Rebuild processed data with the latest version."}
    frame = player_season.copy()
    frame["year"] = pd.to_numeric(frame["season"].astype(str).str.extract(r"(\d{4})")[0], errors="coerce")
    frame = frame.dropna(subset=["year", "runs"]).sort_values(["player", "year"])
    lag_sources = ["runs", "strike_rate", "innings", "average"]
    for col in lag_sources:
        frame[f"previous_{col}"] = frame.groupby("player")[col].shift(1)
    features = [f"previous_{col}" for col in lag_sources]
    frame = frame.dropna(subset=features)
    years = sorted(frame["year"].unique())
    if len(years) < 3:
        return {"error": "At least three distinct seasons with prior-season player records are needed."}
    frame[features] = frame[features].replace([np.inf, -np.inf], np.nan).fillna(0)
    train = frame.loc[frame["year"] < years[-1]]
    test = frame.loc[frame["year"].eq(years[-1])]
    if len(train) < 20 or len(test) < 5:
        return {"error": "Not enough player-season rows for a stable chronological evaluation."}
    model = RandomForestRegressor(n_estimators=200, random_state=42, min_samples_leaf=2)
    model.fit(train[features], train["runs"])
    pred = model.predict(test[features])
    return {"test_season": int(years[-1]), "samples": len(test),
            "mae": float(mean_absolute_error(test["runs"], pred)),
            "rmse": float(mean_squared_error(test["runs"], pred) ** 0.5),
            "r2": float(r2_score(test["runs"], pred)),
            "note": "Chronological holdout. Each prediction uses only the player's previous observed season statistics; this is an experimental baseline, not a guarantee of future performance."}
