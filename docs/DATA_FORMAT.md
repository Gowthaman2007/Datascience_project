# Data format

Download IPL JSON from https://cricsheet.org/downloads/ and extract match JSON files into `data/raw/`. The loader searches nested directories. It expects Cricsheet JSON with `info`, `innings`, `overs`, and `deliveries`.

Run `python scripts/build_dataset.py` to generate matches, deliveries, batting innings, batting, bowling, player-season and phase CSVs in `data/processed/`.

Scoring notes: batter balls exclude wides; bowler legal balls exclude wides and no-balls; bowler conceded runs exclude byes, leg-byes and penalty extras; bowler wickets exclude run outs, retired hurt, obstructing the field and retired out. Phases use zero-based over indices: 0–5 powerplay, 6–14 middle, 15+ death.
