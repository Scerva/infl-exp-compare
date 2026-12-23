import pandas as pd
import pytest

from src.data.alfred import newest_reading
from src.data.bis_speeches import select_presidents
from src.models.stress_tests import Design, cluster_t, wild_bootstrap_p
from tests.test_stress_tests import MEASURE, _panel


def _vintages(rows):
    df = pd.DataFrame(rows, columns=["date", "start", "end", "value"])
    return df.assign(**{c: pd.to_datetime(df[c]) for c in ["date", "start", "end"]})


def test_newest_reading_follows_revisions_of_the_newest_period_only():
    out = newest_reading(_vintages([
        ("2020-01-01", "2020-02-10", "2020-03-09", 100.0),
        ("2020-01-01", "2020-03-10", "2200-01-01", 101.0),  # old period revised alongside the new one
        ("2020-02-01", "2020-03-10", "2020-03-20", 110.0),
        ("2020-02-01", "2020-03-21", "2200-01-01", 111.0),  # newest period revised
        ("2020-01-01", "2020-04-01", "2200-01-01", 102.0),  # old period revised alone
    ]))
    assert out["value"].tolist() == [100.0, 110.0, 111.0]


def test_rebasing_does_not_create_a_jump():
    out = newest_reading(_vintages([
        ("2015-01-01", "2020-01-15", "2020-02-14", 50.0),
        ("2020-01-01", "2020-01-15", "2020-02-14", 60.0),
        ("2015-01-01", "2020-02-15", "2200-01-01", 100.0),  # index doubled: new base year
        ("2015-02-01", "2020-02-15", "2200-01-01", 100.0),
        ("2020-02-01", "2020-02-15", "2200-01-01", 121.0),
    ]), rebase=True)
    assert out["value"].tolist() == pytest.approx([120.0, 121.0])


def test_select_presidents_keeps_only_the_speaker_who_is_president():
    descriptions = [
        "Speech by Mr William C Dudley, President and Chief Executive Officer of the Federal Reserve Bank of New York, at X.",
        "Speech by Mr Thomas M Hoenig, President of the Federal Reserve Bank of Kansas City, at Y.",
        "Remarks by Mr Simon M Potter, Executive Vice President of the Federal Reserve Bank of New York, at Z.",
        "Speech by Mr Donald L Kohn, Vice Chairman of the Board of Governors, at the Federal Reserve Bank of Dallas.",
        "Speech by Mr Mario Draghi, President of the European Central Bank, hosted by the President of the Federal Reserve Bank of Boston.",
    ]
    df = pd.DataFrame({"description": descriptions, "url": [str(i) for i in range(5)]})
    assert select_presidents(df)["speaker"].tolist() == ["William Dudley", "Thomas Hoenig"]


def test_one_sided_bootstrap_rejects_only_in_the_positive_direction():
    up, down = Design(_panel(0.4), MEASURE), Design(_panel(-0.4), MEASURE)
    assert cluster_t(down.y, down.x, down.w, down.group)[1][0] < 0
    assert wild_bootstrap_p(up, draws=499, one_sided=True) < 0.05
    assert wild_bootstrap_p(down, draws=499, one_sided=True) > 0.95
