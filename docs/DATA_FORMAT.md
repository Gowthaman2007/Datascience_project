# Cricsheet data classification

CricMetrics keeps these concepts separate:

- `gender`: male/female/unknown as supplied by the source.
- `match_type`: source match type (for example Test, ODI or T20).
- `format`: normalized analysis format (Test, ODI, T20I, IPL, T20 League, Domestic One-Day, First-class, etc.).
- `competition`: event or tournament name (for example Indian Premier League).
- `team_type`: source classification such as international or domestic.
- `competition_level`: derived high-level grouping.

## Men's-only rule

The ingestion pipeline excludes matches explicitly marked `female`. Matches whose gender is missing or unknown are retained but remain labelled `unknown`; they must be reviewed before being treated as confirmed men's data.

## Format classification

- Test match type -> Test.
- ODI + international team type -> ODI.
- ODI + non-international team type -> Domestic One-Day.
- T20/IT20 + IPL competition -> IPL.
- T20/IT20 + international team type -> T20I.
- Other domestic T20 -> T20 League.
- Other source match types retain a descriptive fallback label.

Always verify source metadata for unusual or older competitions. Classification is a transparent rule-based starting point, not a substitute for manual data-quality review.
