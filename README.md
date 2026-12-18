# CricMetrics 🏏
## A Unified Multi-Format Cricket Analytics and Intelligence Platform

CricMetrics analyzes **men's cricket only** across international formats, franchise leagues and domestic competitions. It separates match format from competition so that Test, ODI, T20I, IPL and other leagues can be explored independently without blending unlike statistics.

### Planned coverage
- **International:** Test, ODI and T20 International
- **Franchise:** IPL and other men's T20 leagues where Cricsheet data is available
- **Domestic:** One-day and multi-day competitions where data is available
- **Gender:** Men's matches only; women's matches are excluded from ingestion

Coverage depends on the source archive. Missing competitions or seasons are not treated as zero performance.

### Current features
- Cricsheet JSON ingestion with gender, format, competition and team-type metadata
- Separate format-aware batting and bowling aggregates
- Batting and bowling metrics, phase metrics and innings consistency
- Player comparison, similarity and exploratory ML modules
- Streamlit dashboard and Plotly visualizations (dashboard migration to all-format filters is in progress)

### Setup
Python 3.10+ recommended.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

Download the relevant men's JSON archives from [Cricsheet downloads](https://cricsheet.org/downloads/), extract the JSON match files (not the ZIP files) into `data/raw/`, and run:

```bash
python scripts/build_dataset.py
streamlit run dashboard/app.py
```

Run tests with `pytest -q`.

### Data and metric notes
- Format is classified from Cricsheet match type and team type; competition remains a separate field (e.g. IPL).
- Men's-only ingestion excludes records explicitly marked as female. Records with unknown gender are retained and flagged as unknown, not silently assumed male.
- Batting runs use batter runs; wides do not count as balls faced, no-balls do.
- Bowler legal balls exclude wides and no-balls.
- Bowler conceded runs exclude byes, leg-byes and penalty extras.
- IPL phases are powerplay overs 1–6, middle overs 7–15 and death overs 16–20. Phase boundaries for other formats require format-specific definitions.
- Cluster labels are exploratory interpretations, not labelled ground truth.
- Cross-format summaries must retain format labels; raw averages and strike rates are not directly comparable across Test, ODI and T20.

### Data attribution
Data is sourced from [Cricsheet](https://cricsheet.org/). Review its terms before redistribution. Raw datasets and generated files are intentionally excluded from Git.
