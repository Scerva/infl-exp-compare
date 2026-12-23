#!/usr/bin/env python
"""Stage 9: export the results shown on the landing page (docs/index.html).

Reads the stage 5-8 outputs and writes docs/data.js. It is a script file rather
than JSON so the page also works when opened directly from disk.

Usage: python scripts/09_build_site_data.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TABLES_DIR = PROJECT_ROOT / "output" / "tables"
OUT_PATH = PROJECT_ROOT / "docs" / "data.js"

# Mention labels that name an actual source, as opposed to generic phrases
# such as "longer-term inflation expectations".
NAMED_SOURCES = {
    "TIPS / Breakevens": "TIPS / breakevens",
    "Michigan Survey": "Michigan survey",
    "SPF": "Survey of Professional Forecasters (SPF)",
    "NY Fed SCE": "NY Fed consumer survey (SCE)",
    "Livingston Survey": "Livingston survey",
}
START = "2004-01-01"  # same window and smoothing as Figure 3b


def main() -> int:
    uni = pd.read_csv(TABLES_DIR / "table4_univariate_models.csv")
    rob = pd.read_csv(TABLES_DIR / "table8_robustness.csv")
    newey_west = rob[rob["variant"] == "newey_west_se"].set_index("measure_id")["t"]
    # Newey-West only changes standard errors, so its sign always matches.
    rob = rob[~rob["variant"].isin(["baseline_full_sample", "newey_west_se"])]
    same_sign = rob.groupby("measure_id")["same_sign_as_baseline"].agg(["sum", "count"])

    measures = []
    for r in uni.itertuples():
        checks = same_sign.loc[r.measure_id] if r.measure_id in same_sign.index else None
        measures.append({
            "id": r.measure_id, "name": r.display_name, "family": r.source_family,
            "horizon": r.horizon_bucket, "coef": r.coef, "se": r.se, "t": r.t,
            "p": r.pvalue, "oos": r.oos_r2, "n": r.n_obs, "start": r.sample_start[:4],
            "same": None if checks is None else int(checks["sum"]),
            "checks": None if checks is None else int(checks["count"]),
        })

    counts = pd.read_parquet(PROCESSED_DIR / "expectation_mentions.parquet")["specific_measure"].value_counts()
    mentions = [{"name": label, "n": int(counts.get(key, 0))} for key, label in NAMED_SOURCES.items()]

    docs = pd.read_parquet(
        PROCESSED_DIR / "documents_scored.parquet",
        columns=["event_date", "stance_score", "monetary_policy_relevance"],
    ).sort_values("event_date")
    relevant = docs[(docs["monetary_policy_relevance"] >= 0.10) & (docs["event_date"] >= START)]
    rolling = relevant.set_index("event_date")["stance_score"].rolling(10, min_periods=3).mean().dropna()
    rolling = rolling.groupby(level=0).last()

    macro = pd.read_parquet(PROCESSED_DIR / "macro_controls.parquet")
    ffr = macro[macro["series_id"] == "FED_FUNDS_EFFECTIVE"].set_index("reference_date")["value"]
    ffr = ffr[ffr.index >= START].resample("MS").mean().dropna()

    data = {
        "documents": len(docs),
        "neweyWest": [newey_west["SPF_CPI5YR"], newey_west["SPF_PCE5YR"]],
        "measures": measures,
        "mentions": sorted(mentions, key=lambda m: -m["n"]),
        "stance": [[d.strftime("%Y-%m-%d"), round(v, 4)] for d, v in rolling.items()],
        "ffr": [[d.strftime("%Y-%m-%d"), round(v, 2)] for d, v in ffr.items()],
    }
    OUT_PATH.parent.mkdir(exist_ok=True)
    OUT_PATH.write_text("window.RESULTS = " + json.dumps(data, allow_nan=False) + ";\n")
    print(f"Wrote {OUT_PATH} ({len(measures)} measures, {len(data['stance'])} stance points)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
