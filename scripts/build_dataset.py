"""Build normalized men's multi-format CSV tables from Cricsheet JSON."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.cricmetrics.loader import load_cricsheet_matches
from src.cricmetrics.metrics import build_player_tables, add_phase_metrics

def main():
    raw, output = ROOT / "data/raw", ROOT / "data/processed"
    output.mkdir(parents=True, exist_ok=True)
    matches, deliveries = load_cricsheet_matches(raw, male_only=True)
    if deliveries.empty:
        raise SystemExit(
            "No men's deliveries found. Extract Cricsheet JSON files (Test, ODI, T20I, IPL "
            "and other competitions) into data/raw/ and retry."
        )
    tables = build_player_tables(deliveries)
    matches.to_csv(output / "matches.csv", index=False)
    deliveries.to_csv(output / "deliveries.csv", index=False)
    add_phase_metrics(deliveries).to_csv(output / "phase_metrics.csv", index=False)
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    print(f"Built {len(matches):,} men's matches and {len(deliveries):,} deliveries.")
    print("\nMatches by format:")
    print(matches.groupby("format")["match_id"].nunique().sort_values(ascending=False).to_string())
    print(f"\nSaved normalized and analytical CSVs to {output}")

if __name__ == "__main__":
    main()
