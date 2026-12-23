import pandas as pd

from src.utils.dates import asof_merge_strict, to_ts


def test_asof_merge_strict_matches_expected_lookback():
    events = pd.DataFrame(
        {
            "document_id": ["a", "b", "c"],
            "event_ts": pd.to_datetime(["2024-01-10", "2024-02-15", "2024-03-01"]),
        }
    )
    series = pd.DataFrame(
        {
            "value": [10.0, 20.0, 30.0],
            "release_date": pd.to_datetime(["2024-01-01", "2024-02-01", "2024-02-20"]),
        }
    )
    out = asof_merge_strict(
        events,
        event_time_col="event_ts",
        series=series,
        availability_col="release_date",
        value_cols=["value"],
        prefix="x",
    )
    assert list(out["x_value"]) == [10.0, 20.0, 30.0]
    # order of input events must be preserved
    assert list(out["document_id"]) == ["a", "b", "c"]


def test_to_ts_strips_timezone():
    ts = to_ts(pd.Timestamp("2024-01-01", tz="US/Eastern"))
    assert ts.tzinfo is None
