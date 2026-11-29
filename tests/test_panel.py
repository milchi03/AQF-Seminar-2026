import numpy as np
import pandas as pd
import pytest

from src.data.constituents import members_throughout
from src.data.panel import build_panel


def normalized_inputs():
    dates = pd.DatetimeIndex(["2020-01-02", "2020-01-03", "2020-01-06"])
    stocks = pd.DataFrame(
        {
            "date": np.repeat(dates, 2),
            "permno": [2, 1] * 3,
            "price": [200, 100, 200, 50, 200, 49],
            "volume": [100] * 6,
            "split_multiplier": [1, 1, 1, 2, 1, 1],
            "cash_dividend": [0, 0, 0, 0, 0, 1],
        }
    )
    market = pd.DataFrame({"date": dates, "index_level": [100, 100, 100]})
    return stocks, market, dates


def test_membership_full_calendar_ignores_names_but_detects_reentry_gap():
    dates = pd.DatetimeIndex(["2020-01-02", "2020-01-03", "2020-01-06"])
    spells = pd.DataFrame(
        {
            "permno": [1, 1, 2, 2, 3, 3],
            "mbr_start": pd.to_datetime(["2020-01-02"] * 3 + ["2020-01-06", "2020-01-02", "2020-01-06"]),
            "mbr_end": pd.to_datetime(
                ["2020-01-06", "2020-01-06", "2020-01-02", "2020-01-06", "2020-01-03", "2020-01-06"]
            ),
        }
    )
    # stock one has dup name segments and two is absent on jan third and three only has a weekend gap
    assert members_throughout(spells, dates) == [1, 3]
    # removal at training end still eligible even if it dies in testing
    assert members_throughout(spells, dates[:2]) == [1, 3]


def test_panel_sorts_assets_aligns_rows_and_handles_split_dividend():
    stocks, market, dates = normalized_inputs()
    panel = build_panel(stocks.sample(frac=1, random_state=0), market, dates, [2, 1])
    assert panel.permnos.tolist() == [1, 2]
    np.testing.assert_allclose(panel.prices[:, 0], [100, 50, 49])
    np.testing.assert_allclose(panel.stock_returns, np.zeros((2, 2)))
    assert panel.vix is None


def test_panel_rejects_missing_duplicate_and_unresolved_actions():
    stocks, market, dates = normalized_inputs()
    with pytest.raises(ValueError, match="Missing or nonfinite"):
        build_panel(stocks.iloc[:-1], market, dates, [1, 2])
    with pytest.raises(ValueError, match="Duplicate"):
        build_panel(pd.concat([stocks, stocks.iloc[:1]]), market, dates, [1, 2])
    with pytest.raises(ValueError, match="normalized stock columns"):
        build_panel(stocks.drop(columns="split_multiplier"), market, dates, [1, 2])
    with pytest.raises(ValueError, match="Missing or nonfinite market"):
        build_panel(stocks, market.assign(vix=[20, np.nan, 21]), dates, [1, 2])


def test_panel_never_infers_calendar_from_available_observations():
    stocks, market, dates = normalized_inputs()
    dates = dates.insert(2, pd.Timestamp("2020-01-04"))
    with pytest.raises(ValueError, match="Missing or nonfinite"):
        build_panel(stocks, market, dates, [1, 2])
