import numpy as np
import pandas as pd
import pytest

from src.data.market import (
    clean_cboe,
    drop_padded_closures,
    make_wide,
    nyse_calendar,
    tidy_level_and_return,
)
from src.data.market_qc import coverage_report, crosscheck_report

D = pd.Timestamp


def tidy_rows(series, field, dates, values, source="s"):
    return pd.DataFrame(
        {"date": pd.to_datetime(dates), "series": series, "field": field, "value": values, "source": source}
    )


def test_level_and_return_uses_consecutive_observations():
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"]),
            "px": [100.0, 110.0, np.nan, 99.0],
        }
    )
    out = tidy_level_and_return(df, "px", "X", "src")
    level = out[out.field == "price"].set_index("date")["value"]
    ret = out[out.field == "ret"].set_index("date")["value"]
    assert list(level) == [100.0, 110.0, 99.0]  # nan level dropped
    assert ret.index.tolist() == [D("2020-01-03"), D("2020-01-07")]  # no return for the first obs
    assert ret.loc["2020-01-07"] == pytest.approx(99 / 110 - 1)  # spans the missing day


def test_clean_cboe_collapses_duplicates_and_blanks_placeholders():
    cboe = pd.DataFrame(
        {
            "date": pd.to_datetime(["1990-01-02", "1990-01-02", "2003-09-22", "2003-09-22", "2010-01-04"]),
            "vixo": [np.nan, 17.0, 19.08, 19.08, 20.0],
            "vixh": [np.nan, 17.0, 20.03, 23.9, 21.0],
            "vixl": [np.nan, 17.0, 19.03, 19.03, 19.5],
            "vix": [17.0, 17.0, 19.65, 19.65, 20.5],
        }
    )
    clean = clean_cboe(cboe).set_index("date")
    assert len(clean) == 3
    assert clean.loc["1990-01-02", "vix"] == 17.0
    assert clean.loc["1990-01-02", ["vixo", "vixh", "vixl"]].isna().all()  # flat bar
    assert np.isnan(clean.loc["2003-09-22", "vixh"])  # conflicting duplicate
    assert clean.loc["2003-09-22", "vixo"] == 19.08  # agreeing duplicate kept
    assert clean.loc["2010-01-04", "vixh"] == 21.0


def test_drop_padded_closures_only_drops_unchanged_off_calendar_rows():
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2001-09-10", "2001-09-11", "2001-09-17", "2001-09-18", "2001-09-19"]),
            "px": [100.0, 100.0, 90.0, 90.0, 91.0],
        }
    )
    trading = pd.Series(pd.to_datetime(["2001-09-10", "2001-09-17", "2001-09-18", "2001-09-19"]))
    out = drop_padded_closures(df, "px", trading)
    # unchanged off calendar day gets dropped but an unchanged trading day stays
    assert out["date"].dt.strftime("%m-%d").tolist() == ["09-10", "09-17", "09-18", "09-19"]


def test_make_wide_aligns_to_calendar_without_filling():
    calendar = pd.DatetimeIndex(["2024-12-30", "2024-12-31", "2025-01-02"])
    long = pd.concat(
        [
            tidy_rows("SP500", "price", calendar, [1.0, 2.0, 3.0]),
            tidy_rows("WIG20", "price", ["2024-12-30", "2025-01-01"], [10.0, 11.0]),  # jan first off calendar
        ]
    )
    wide = make_wide(long, calendar).set_index("date")
    assert wide.index.tolist() == list(calendar)
    assert wide["WIG20__price"].tolist()[0] == 10.0
    assert wide["WIG20__price"].isna().sum() == 2


def test_make_wide_ffill_fills_levels_but_not_returns_or_past_last_obs():
    calendar = pd.DatetimeIndex(["2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07"])
    long = pd.concat(
        [
            tidy_rows("SP500", "price", calendar, [1.0, 2.0, 3.0, 4.0]),
            tidy_rows(
                "WIG20", "price", ["2025-01-02", "2025-01-04", "2025-01-07"], [10.0, 11.0, 12.0]
            ),  # saturday
            tidy_rows("WIG20", "ret", ["2025-01-04"], [0.1]),
            tidy_rows("TB", "yield_ann_pct", ["2025-01-02", "2025-01-03"], [4.0, 4.1]),
        ]
    )
    wide = make_wide(long, calendar, ffill=True).set_index("date")
    assert wide["WIG20__price"].tolist() == [10.0, 10.0, 11.0, 12.0]  # saturday value carried into monday
    assert wide["WIG20__ret"].isna().all()  # returns never filled
    assert wide["TB__yield_ann_pct"].tolist()[:2] == [4.0, 4.1]
    assert wide["TB__yield_ann_pct"].iloc[2:].isna().all()  # not past the last obs


def test_nyse_calendar_extends_crsp_days_with_sp500_dates():
    crsp = pd.Series(pd.to_datetime(["1989-12-29", "1990-01-02", "2025-12-31"]))
    long = tidy_rows("SP500", "price", ["1990-01-02", "2025-12-31", "2026-01-02"], [1.0, 2.0, 3.0])
    cal = nyse_calendar(crsp, long)
    assert cal.tolist() == [D("1990-01-02"), D("2025-12-31"), D("2026-01-02")]


def test_coverage_report_counts_missing_days_and_gaps():
    calendar = pd.bdate_range("2020-01-01", periods=20)
    dates = list(calendar[:3]) + list(calendar[10:12])  # seven trading days missing in between
    cov = coverage_report(tidy_rows("X", "price", dates, [1.0, 1.0, 2.0, 3.0, 4.0]), calendar).iloc[0]
    assert cov.n_obs == 5
    assert cov.n_missing_nyse == 7
    assert cov.n_gaps_gt5 == 1
    assert cov.n_zero_change == 1


def test_crosscheck_report_identical_sources_agree():
    dates = pd.bdate_range("2020-01-01", periods=5)
    values = [100.0, 101.0, 99.0, 102.0, 103.0]
    report = crosscheck_report(
        tidy_rows("X", "price", dates, values, "a"), tidy_rows("X", "price", dates, values, "b")
    ).iloc[0]
    assert report.n_common == 5
    assert report.corr_change == pytest.approx(1.0)
    assert report.max_abs_diff_change == 0
    assert report.max_abs_diff_level == 0
