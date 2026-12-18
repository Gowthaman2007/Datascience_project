"""CricMetrics: interactive cricket player performance dashboard."""
from pathlib import Path
import sys
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.cricmetrics.loader import load_cricsheet_matches
from src.cricmetrics.metrics import build_player_tables
from src.cricmetrics.analytics import consistency_table, player_phase_summary, player_season_trend, compare_players
from src.cricmetrics.ml import make_player_feature_table, cluster_players, pca_projection, similar_players, forecast_experiment

st.set_page_config(page_title="CricMetrics", page_icon="🏏", layout="wide")
st.markdown("""
<style>
.stApp {background:radial-gradient(circle at 85% 0%,#18354c 0,#0b1724 42%,#08111b 80%);color:#eef5fa}
[data-testid="stSidebar"]{background:#0d1c2b;border-right:1px solid #294356}
.block-container{padding-top:2rem;max-width:1500px}
.hero{padding:1.6rem 1.9rem;border:1px solid #315069;border-radius:18px;background:linear-gradient(120deg,#153a52,#102337);margin-bottom:1.3rem}
.hero h1{font-size:2.8rem;letter-spacing:-.04em;margin:0;color:#f4f8fc}
.hero p{color:#b4c9d8;margin:.35rem 0 0;font-size:1.05rem}
div[data-testid="stMetric"]{background:rgba(25,48,67,.75);border:1px solid #2b485e;padding:13px;border-radius:14px}
</style>
""", unsafe_allow_html=True)

@st.cache_data(show_spinner="Loading and processing IPL deliveries…")
def load_data():
    processed = ROOT / "data" / "processed"
    if (processed / "deliveries.csv").exists():
        deliveries = pd.read_csv(processed / "deliveries.csv")
        matches = pd.read_csv(processed / "matches.csv") if (processed / "matches.csv").exists() else pd.DataFrame()
    else:
        matches, deliveries = load_cricsheet_matches(ROOT / "data" / "raw")
    return matches, deliveries, build_player_tables(deliveries)

st.markdown('<div class="hero"><h1>🏏 CricMetrics</h1><p>Complete Cricket Player Performance Intelligence System · Data-driven IPL insights</p></div>',unsafe_allow_html=True)
matches, deliveries, tables = load_data()
if deliveries.empty:
    st.warning("No IPL dataset found. Download the IPL JSON archive from Cricsheet, extract the JSON files into data/raw/, and run python scripts/build_dataset.py.")
    st.link_button("Download IPL data · Cricsheet","https://cricsheet.org/downloads/")
    st.stop()

batting, bowling = tables["batting"], tables["bowling"]
innings, player_season = tables["batting_innings"], tables["player_season"]
players = sorted(set(batting["batter"].dropna()) | set(bowling["player"].dropna()))
season_values = sorted(deliveries["season"].dropna().astype(str).unique())
with st.sidebar:
    st.title("CricMetrics")
    page = st.radio("Workspace",["Overview","Player Explorer","Player Comparison","Strengths & Weaknesses","Consistency Lab","Player DNA · ML","Season Trends","Model Evaluation"])
    season = st.selectbox("Season filter",["All seasons"]+season_values)
    minimum = st.slider("Minimum batting innings",1,30,5)
    st.caption(f"{len(players):,} players · {deliveries['match_id'].nunique():,} matches")

d = deliveries if season == "All seasons" else deliveries.loc[deliveries["season"].astype(str).eq(season)]
if season == "All seasons":
    b,w,inn,ps = batting,bowling,innings,player_season
else:
    selected_tables = build_player_tables(d)
    b,w,inn,ps = (selected_tables[k] for k in ["batting","bowling","batting_innings","player_season"])

if page == "Overview":
    st.subheader("Tournament overview")
    a,c,e,f = st.columns(4)
    a.metric("Matches",f"{d['match_id'].nunique():,}")
    c.metric("Deliveries",f"{len(d):,}")
    e.metric("Batters",f"{d['batter'].nunique():,}")
    f.metric("Wickets",f"{int(d['wicket_count'].sum()):,}")
    left,right = st.columns(2)
    left.plotly_chart(px.bar(b.sort_values("runs").tail(10),x="runs",y="batter",orientation="h",title="Top run scorers",template="plotly_dark"),use_container_width=True)
    right.plotly_chart(px.bar(w.sort_values("wickets").tail(10),x="wickets",y="player",orientation="h",title="Leading wicket takers",template="plotly_dark"),use_container_width=True)
    st.caption("Metrics are derived from the selected Cricsheet ball-by-ball files. Check source coverage before treating historical totals as complete.")

elif page == "Player Explorer":
    player = st.selectbox("Choose a player",players)
    br = b.loc[b["batter"].eq(player)]
    wr = w.loc[w["player"].eq(player)]
    st.header(player)
    cols = st.columns(4)
    cols[0].metric("Runs",f"{int(br['runs'].sum()):,}" if not br.empty else "—")
    cols[1].metric("Average",f"{br['average'].iloc[0]:.2f}" if not br.empty and pd.notna(br['average'].iloc[0]) else "—")
    cols[2].metric("Strike rate",f"{br['strike_rate'].iloc[0]:.2f}" if not br.empty and pd.notna(br['strike_rate'].iloc[0]) else "—")
    cols[3].metric("Wickets",f"{int(wr['wickets'].sum()):,}" if not wr.empty else "—")
    if not br.empty: st.dataframe(br,use_container_width=True,hide_index=True)
    if not wr.empty:
        st.markdown("#### Bowling performance")
        st.dataframe(wr,use_container_width=True,hide_index=True)
    phase = player_phase_summary(d,player)
    if not phase.empty:
        st.plotly_chart(px.bar(phase,x="phase",y="strike_rate",color="phase",title="Batting strike rate by phase",template="plotly_dark"),use_container_width=True)

elif page == "Player Comparison":
    st.subheader("Compare two players")
    c1,c2 = st.columns(2)
    p1 = c1.selectbox("Player A",players,index=0)
    p2 = c2.selectbox("Player B",players,index=min(1,len(players)-1))
    if p1 == p2: st.info("Select two different players.")
    else:
        result = compare_players(b,w,p1,p2)
        st.dataframe(result,use_container_width=True,hide_index=True)
        long = result.melt(id_vars="player",value_vars=["runs","batting_average","strike_rate","fours","sixes","wickets","economy"],var_name="Metric",value_name="Value")
        st.plotly_chart(px.bar(long,x="Metric",y="Value",color="player",barmode="group",title="Player performance comparison",template="plotly_dark"),use_container_width=True)

elif page == "Strengths & Weaknesses":
    player = st.selectbox("Select batter",players)
    phase = player_phase_summary(d,player)
    if phase.empty: st.info("No phase records for this selection.")
    else:
        phase["boundary_rate"] = (phase["fours"]+phase["sixes"])*100/phase["balls"].where(phase["balls"].ne(0))
        a,c,e = st.columns(3)
        for col,(_,row) in zip([a,c,e],phase.iterrows()):
            col.metric(row["phase"],f"{row['strike_rate']:.1f} SR" if pd.notna(row["strike_rate"]) else "—",f"{int(row['runs'])} runs")
        st.plotly_chart(px.bar(phase,x="phase",y=["runs","dots"],barmode="group",title="Runs and dot balls by phase",template="plotly_dark"),use_container_width=True)
        st.plotly_chart(px.line(phase,x="phase",y="strike_rate",markers=True,title="Strike-rate profile",template="plotly_dark"),use_container_width=True)
        st.dataframe(phase,use_container_width=True,hide_index=True)
        st.caption("Phase comparisons can be sample-size sensitive. A small number of balls in a phase should not be interpreted as a stable strength or weakness.")

elif page == "Consistency Lab":
    consistency = consistency_table(inn,minimum)
    if consistency.empty: st.info("No players meet the selected minimum innings.")
    else:
        st.caption("Consistency score = inverse coefficient of variation of innings runs, displayed on a 0–100 scale. It is descriptive, not predictive.")
        st.dataframe(consistency.head(40),use_container_width=True,hide_index=True)
        st.plotly_chart(px.scatter(consistency,x="mean_runs",y="consistency_score",size="innings",hover_name="player",title="Scoring output vs consistency",template="plotly_dark"),use_container_width=True)

elif page == "Player DNA · ML":
    features,feature_cols = make_player_feature_table(b,w,minimum)
    if len(features)<4: st.info("Not enough eligible profiles. Reduce minimum innings or add more matches/seasons.")
    else:
        k = st.slider("Number of clusters",2,min(8,len(features)-1),min(4,len(features)-1))
        grouped,report = cluster_players(features,feature_cols,k)
        projection = pca_projection(features,feature_cols)
        if not grouped.empty and not projection.empty:
            st.metric("Silhouette score",f"{report['silhouette_score']:.3f}" if report["silhouette_score"] is not None else "Not available")
            plot = projection.merge(grouped,on="player")
            st.plotly_chart(px.scatter(plot,x="PC1",y="PC2",color="cluster",hover_name="player",title="Player DNA map · PCA projection",template="plotly_dark"),use_container_width=True)
            st.dataframe(grouped.merge(features,on="player"),use_container_width=True,hide_index=True)
        chosen = st.selectbox("Find similar player profiles",features["player"].tolist())
        st.dataframe(similar_players(features,feature_cols,chosen),use_container_width=True,hide_index=True)
        st.caption("K-Means discovers statistical groups. Cluster numbers are arbitrary and are not official player roles.")

elif page == "Season Trends":
    player = st.selectbox("Choose player",players)
    trend = player_season_trend(ps,player)
    if trend.empty: st.info("No season history for this player.")
    else:
        st.plotly_chart(px.line(trend,x="season",y="runs",markers=True,title=f"{player} · runs by season",template="plotly_dark"),use_container_width=True)
        if "strike_rate" in trend:
            st.plotly_chart(px.line(trend,x="season",y="strike_rate",markers=True,title="Strike rate by season",template="plotly_dark"),use_container_width=True)
        st.dataframe(trend,use_container_width=True,hide_index=True)

else:
    report = forecast_experiment(ps)
    st.subheader("Chronological model diagnostic")
    if "error" in report: st.info(report["error"])
    else:
        c1,c2,c3 = st.columns(3)
        c1.metric("Test season",str(report["test_season"]))
        c2.metric("MAE",f"{report['mae']:.2f}")
        c3.metric("RMSE",f"{report['rmse']:.2f}")
        st.write(f"R²: {report['r2']:.3f} · Test rows: {report['samples']}")
        st.warning(report["note"])
