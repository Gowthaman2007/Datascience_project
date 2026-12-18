import pandas as pd
from src.cricmetrics.metrics import build_player_tables
from src.cricmetrics.analytics import consistency_table
from src.cricmetrics.ml import make_player_feature_table, similar_players

def sample():
    rows = [
        {"match_id":"m1","season":"2020","innings":1,"batter":"A","bowler":"B","batter_runs":4,"total_runs":4,"wide":0,"noballs":0,"byes":0,"legbyes":0,"penalty":0,"is_legal_ball":True,"wicket_count":0,"dismissed_players":"","wicket_kinds":"","bowler_wickets":0,"over":0},
        {"match_id":"m1","season":"2020","innings":1,"batter":"A","bowler":"B","batter_runs":0,"total_runs":1,"wide":1,"noballs":0,"byes":0,"legbyes":0,"penalty":0,"is_legal_ball":False,"wicket_count":0,"dismissed_players":"","wicket_kinds":"","bowler_wickets":0,"over":0},
        {"match_id":"m1","season":"2020","innings":1,"batter":"A","bowler":"B","batter_runs":1,"total_runs":1,"wide":0,"noballs":0,"byes":0,"legbyes":0,"penalty":0,"is_legal_ball":True,"wicket_count":0,"dismissed_players":"","wicket_kinds":"","bowler_wickets":0,"over":0},
        {"match_id":"m1","season":"2020","innings":1,"batter":"A","bowler":"B","batter_runs":0,"total_runs":0,"wide":0,"noballs":0,"byes":0,"legbyes":0,"penalty":0,"is_legal_ball":True,"wicket_count":1,"dismissed_players":"A","wicket_kinds":"bowled","bowler_wickets":1,"over":0},
    ]
    return pd.DataFrame(rows)

def test_batting_and_bowling_metrics():
    tables = build_player_tables(sample())
    bat, bowl = tables["batting"].iloc[0], tables["bowling"].iloc[0]
    assert bat["runs"] == 5
    assert bat["balls"] == 3  # wides excluded
    assert bat["dismissals"] == 1
    assert round(bat["strike_rate"], 2) == 166.67
    assert bat["dots"] == 1
    assert round(bat["dot_percent"], 2) == 33.33
    assert bowl["legal_balls"] == 3
    assert bowl["wickets"] == 1
    assert bowl["runs_conceded"] == 6  # wide is charged to bowler
    assert bowl["economy"] == 12

def test_bowler_runs_exclude_byes_and_legbyes():
    data = sample()
    data.loc[0, ["total_runs", "byes"]] = [6, 2]
    data.loc[1, ["total_runs", "legbyes"]] = [3, 2]
    table = build_player_tables(data)["bowling"].iloc[0]
    assert table["runs_conceded"] == 8

def test_retired_hurt_is_not_a_batting_dismissal():
    data = sample()
    data.loc[3, ["dismissed_players", "wicket_kinds", "bowler_wickets"]] = ["A", "retired hurt", 0]
    table = build_player_tables(data)["batting"].iloc[0]
    assert table["dismissals"] == 0
    assert table["not_outs"] == 1

def test_consistency_minimum_innings():
    data = pd.DataFrame({"batter":["A","A","B"],"runs":[10,20,5]})
    result = consistency_table(data, minimum_innings=2)
    assert result["player"].tolist() == ["A"]

def test_feature_and_similarity():
    bat = pd.DataFrame({"batter":["A","B","C"],"runs":[100,90,20],"average":[30,28,10],"strike_rate":[140,135,90],"fours":[10,9,2],"sixes":[5,4,1],"innings":[6,6,6],"balls":[70,68,30]})
    bowl = pd.DataFrame({"player":["A","B","C"],"economy":[8,8.2,10],"wickets":[2,3,0],"legal_balls":[60,60,12]})
    features, cols = make_player_feature_table(bat,bowl,min_innings=2)
    result = similar_players(features,cols,"A")
    assert not result.empty
    assert "A" not in result["player"].tolist()

def test_player_season_columns_remain_unambiguous():
    tables = build_player_tables(sample())
    season = tables["player_season"]
    assert "innings" in season.columns
    assert "average" in season.columns
