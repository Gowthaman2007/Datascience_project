"""Build clean CSV tables from extracted Cricsheet IPL JSON."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.cricmetrics.loader import load_cricsheet_matches
from src.cricmetrics.metrics import build_player_tables, add_phase_metrics

def main():
    raw, output = ROOT / "data/raw", ROOT / "data/processed"
    output.mkdir(parents=True, exist_ok=True)
    matches, deliveries = load_cricsheet_matches(raw)
    if deliveries.empty:
        raise SystemExit("No deliveries found. Extract Cricsheet IPL JSON files under data/raw/ and retry.")
    tables = build_player_tables(deliveries)
    matches.to_csv(output / "matches.csv", index=False)
    deliveries.to_csv(output / "deliveries.csv", index=False)
    add_phase_metrics(deliveries).to_csv(output / "phase_metrics.csv", index=False)
    for name, table in tables.items(): table.to_csv(output / f"{name}.csv", index=False)
    print(f"Built dataset: {len(matches):,} matches, {len(deliveries):,} deliveries.")
    print(f"Saved derived CSVs to {output}")

if __name__ == "__main__": main()
