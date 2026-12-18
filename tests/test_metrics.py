import pandas as pd
from src.cricmetrics.metrics import build_player_tables
from src.cricmetrics.analytics import consistency_table
from src.cricmetrics.ml import make_player_feature_table, similar_players

def sample():
    return pd.DataFrame([
        {"match_id":"m1","season":"2020","innings":1,"batter":"A","bowler":"B","batter_runs":4,"total_runs":4,"wide":0,"noballs":0,"byes":0,"legbyes":0,"penalty":0,"is_legal_ball":True,"wicket_count":0,"dismissed_players":"","bowler_wickets":0,"over":0},
        {"match_id":"m1","season":"2020","innings":1,"batter":"A","bowler":"B","batter_runs":0,"total_runs":1,"wide":1,"noballs":0,"byes":0,"legbyes":0,"penalty":0,"is_legal_ball":False,"wicket_count":0,"dismissed_players":"","bowler_wickets":0,"over":0},
        {"match_id":"m1","season":"2020","innings":1,"batter":"A","bowler":"B","batter_runs":1,"total_runs":1,"wide":0,"noballs":0,"byes":0,"legbyes":0,"penalty":0,"is_legal_ball":True,"wicket_count":1,"dismissed_players":"A","bowler_wickets":1,"over":0},
    ])

def test_batting_bowling_metrics():
    tables = build_player_tables(sample())
    batting, bowling = tables["batting"].iloc[0], tables["bowling"].iloc[0]
    assert batting["runs"] == 5
    assert batting["balls"] == 2
    assert batting["dismissals"] == 1
    assert batting["strike_rate"] == 250
    assert bowling["legal_balls"] == 2
    assert bowling["wickets"] == 1
    assert bowling["economy"] == 3

def test_consistency_minimum_innings():
    data = pd.DataFrame({"batter":["A","A","B"],"runs":[10,20,5]})
    result = consistency_table(data, minimum_innings=2)
    assert result["player"].tolist() == ["A"]

def test_feature_and_similarity():
    batting = pd.DataFrame({"batter":["A","B","C"],"runs":[100,90,20],"average":[30,28,10],"strike_rate":[140,135,90],"fours":[10,9,2],"sixes":[5,4,1],"innings":[6,6,6],"balls":[70,68,30]})
    bowling = pd.DataFrame({"player":["A","B","C"],"economy":[8,8.2,10],"wickets":[2,3,0],"legal_balls":[60,60,12]})
    features, cols = make_player_feature_table(batting,bowling,min_innings=2)
    result = similar_players(features,cols,"A")
    assert not result.empty
    assert "A" not in result["player"].tolist()
