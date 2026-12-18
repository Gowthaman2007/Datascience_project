# CricMetrics 🏏

Complete Cricket Player Performance Intelligence System.

## Features
- IPL player exploration and season filtering
- Batting and bowling statistics
- Head-to-head player comparison
- Strength and weakness analysis by innings phase
- Consistency analysis from innings scores
- Interactive Plotly charts
- K-Means player-style clustering, PCA projection and cosine similarity
- Optional experimental season forecasting

## Setup
Python 3.10+ recommended.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

Download IPL JSON from https://cricsheet.org/downloads/, extract match JSON files into `data/raw/`, then run:

```bash
python scripts/build_dataset.py
streamlit run dashboard/app.py
```

Run tests with `pytest -q`.

## Metric notes
- Batter runs use batter runs; wides do not count as balls faced, no-balls do.
- Bowler legal balls exclude wides and no-balls.
- Bowler conceded runs exclude byes, leg-byes and penalty extras.
- Bowler wickets exclude run outs, retired hurt, obstructing the field and retired out.
- IPL phases: powerplay overs 1–6, middle overs 7–15, death overs 16–20.
- Cluster labels are exploratory interpretations, not labelled ground truth.

## Data attribution
Data is sourced from Cricsheet. Review its terms at https://cricsheet.org/ before redistribution. Raw datasets and generated files are intentionally excluded from Git.
