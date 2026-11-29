import numpy as np
import pandas as pd
import pytest

from src.data.io import write_dataset, write_parts
from src.data.panel import load_cached_panel, normalize_crsp


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("AQF_DATA_DIR", str(tmp_path))
    dates = pd.DatetimeIndex(["2020-08-27", "2020-08-28", "2020-08-31"])
    stocks = pd.DataFrame(
        {
            "date": dates,
            "permno": 1,
            "dlyprc": [100.0, 102.0, 51.0],
            "dlyvol": 1000.0,
            "dlyretx": [np.nan, 0.02, 0.0],
            "dlyret": [np.nan, 0.03, 0.0],
            "dlycumfacshr": [2.0, 2.0, 1.0],
            "dlydelflg": "N",
        }
    )
    write_parts([("2020", stocks)], "stock_daily", "processed", {})
    write_dataset(pd.DataFrame({"date": dates}), "nyse_calendar", "reference", {})
    write_dataset(
        pd.DataFrame(
            {
                "permno": [1],
                "mbr_start": [dates[0]],
                "mbr_end": [dates[1]],
            }
        ),
        "sp500_constituents",
        "reference",
        {},
    )
    market = pd.DataFrame(
        {
            "date": np.repeat(dates, 2),
            "series": "SP500",
            "field": ["price", "ret"] * 3,
            "value": [100.0, 0.0, 102.0, 0.02, 102.0, 0.0],
        }
    )
    write_dataset(market, "market_daily", "processed", {})
    return stocks


def test_cache_adapter_preserves_returns_and_training_only_selection(cache):
    panel = load_cached_panel("2020-08-27", "2020-08-28", "2020-08-31", return_convention="price")
    assert panel.permnos.tolist() == [1]  # removed after training but still in eval
    np.testing.assert_allclose(panel.stock_returns[:, 0], [0.02, 0])
    np.testing.assert_allclose(panel.stock_total_returns[:, 0], [0.03, 0])
    np.testing.assert_allclose(panel.split_multipliers[:, 0], [1, 1, 2])
    assert panel.metadata["stock_return_field"] == "dlyretx"
    assert panel.cash_dividends.sum() == 0  # price only so the tr difference isnt fake cash


def test_normalization_rejects_unsupported_events(cache):
    with pytest.raises(ValueError, match="Delisting"):
        normalize_crsp(cache.assign(dlydelflg=["N", "N", "Y"]))
    with pytest.raises(ValueError, match="mismatch"):
        normalize_crsp(cache.assign(dlycumfacshr=1.0))
    with pytest.raises(ValueError, match="Duplicate"):
        normalize_crsp(pd.concat([cache, cache.iloc[:1]]))


def test_no_silent_feature_fill_or_total_return_accounting(cache):
    with pytest.raises(ValueError, match="market observations: vix"):
        load_cached_panel(
            "2020-08-27", "2020-08-28", "2020-08-31", return_convention="price", include_vix=True
        )
    with pytest.raises(ValueError, match="total-return"):
        load_cached_panel("2020-08-27", "2020-08-28", "2020-08-31", return_convention="total")


def test_missing_evaluation_row_does_not_shrink_universe(cache):
    write_parts([("2020", cache.iloc[:2])], "stock_daily", "processed", {})
    with pytest.raises(ValueError, match="stock observations"):
        load_cached_panel("2020-08-27", "2020-08-28", "2020-08-31", return_convention="price")


def test_action_diagnostics_report_without_inventing_cash(cache):
    from src.data.panel import crsp_action_diagnostics

    assert crsp_action_diagnostics(cache).empty
    changed = cache.copy()
    changed.loc[2, "dlyprc"] = 40.0
    report = crsp_action_diagnostics(changed)
    assert report.permno.tolist() == [1]
    assert report.date.iloc[0] == changed.date.iloc[2]
    assert report.return_residual.iloc[0] == pytest.approx(1 - 80 / 102)
    assert "cash_dividend" not in report
    with pytest.raises(ValueError, match="1 rows in 1 stocks"):
        normalize_crsp(changed)


def test_verified_distribution_and_split_use_source_amounts(cache):
    from src.data.actions import distribution_cash

    changed = cache.copy()
    changed.loc[2, "dlyprc"] = 46.0  # split shares plus cash distribution per old share
    events = pd.DataFrame(
        {
            "permno": [1],
            "date": [changed.date.iloc[2]],
            "disseqnbr": [1],
            "disordinaryflg": ["N"],
            "distype": ["SP"],
            "dispaymenttype": ["OS"],
            "disdetailtype": ["SECSO"],
            "disdivamt": [10.0],
        }
    )
    out = normalize_crsp(changed, distributions=events)
    assert out.cash_dividend.iloc[-1] == 5.0  # per new share after the split
    with pytest.raises(ValueError, match="mismatch"):
        normalize_crsp(changed, distributions=events.assign(disdivamt=9.0))
    assert distribution_cash(events.assign(disdetailtype="SECDO")).empty
    assert distribution_cash(events.assign(disordinaryflg="Y")).empty
    with pytest.raises(ValueError, match="Duplicate"):
        distribution_cash(pd.concat([events, events]))


def test_authorized_missing_price_carry_uses_only_prior_data(cache):
    x = cache.copy()
    x["dlyprcflg"] = ["TR", "MP", "TR"]
    x.loc[1, ["dlyprc", "dlyret", "dlyretx", "dlyvol"]] = np.nan
    x.loc[2, ["dlyret", "dlyretx"]] = 0.02  # observed return from the last valid close
    out = normalize_crsp(x, carry_missing_prices=True)
    assert out.price.iloc[1] == 100
    assert out.volume.iloc[1] == 0
    assert out.valuation_carried.tolist() == [False, True, False]
    assert np.isnan(out.source_dlyretx.iloc[1])
    assert pd.isna(x.dlyprc.iloc[1])
    with pytest.raises(ValueError, match="mismatch"):
        normalize_crsp(x)


def test_optional_splitoff_holds_parent_and_preserves_vendor_return(cache):
    x = cache.iloc[:2].copy()
    x.loc[x.index[-1], "dlyprc"] = 101.0
    e = pd.DataFrame(
        {
            "permno": [1],
            "date": [x.date.iloc[-1]],
            "disseqnbr": [1],
            "disordinaryflg": ["N"],
            "distype": ["SP"],
            "dispaymenttype": ["OS"],
            "disdetailtype": ["SECDO"],
            "disdivamt": [175.0],
        }
    )
    out = normalize_crsp(x, distributions=e, hold_parent_splitoffs=True)
    assert out.cash_dividend.sum() == 0
    assert out.dlyretx.iloc[-1] == pytest.approx(0.01)
    assert out.source_dlyretx.iloc[-1] == pytest.approx(0.02)
    assert out.return_overridden.iloc[-1]
    with pytest.raises(ValueError, match="mismatch"):
        normalize_crsp(x, distributions=e)


def test_state_quote_carry_never_uses_future_quote(cache):
    from src.data.io import read_dataset

    market = read_dataset("market_daily")
    quotes = pd.DataFrame(
        {
            "date": [cache.date.iloc[0], cache.date.iloc[-1]],
            "series": ["VIX", "VIX"],
            "field": ["close", "close"],
            "value": [20.0, 999.0],
        }
    )
    write_dataset(pd.concat([market, quotes]), "market_daily", "processed", {})
    panel = load_cached_panel(
        "2020-08-27",
        "2020-08-28",
        "2020-08-31",
        return_convention="price",
        include_vix=True,
        carry_market_features=True,
    )
    np.testing.assert_array_equal(panel.vix, [20.0, 20.0, 999.0])
    assert panel.metadata["carried_market_features"]["VIX"] == [
        {"date": "2020-08-28", "quote_date": "2020-08-27"}
    ]
    with pytest.raises(ValueError, match="market observations: vix"):
        load_cached_panel(
            "2020-08-27", "2020-08-28", "2020-08-31", return_convention="price", include_vix=True
        )


def test_panel_prefers_full_action_cache_and_retains_targeted_fallback(cache):
    columns = [
        "permno",
        "date",
        "disseqnbr",
        "disordinaryflg",
        "distype",
        "dispaymenttype",
        "disdetailtype",
        "disdivamt",
    ]
    events = pd.DataFrame(columns=columns)
    write_dataset(events, "replication_distribution_review", "raw", {}, source="wrds_crsp")
    args = ("2020-08-27", "2020-08-28", "2020-08-31")
    targeted = load_cached_panel(*args, return_convention="price", settle_distributions=True)
    assert targeted.metadata["distribution_dataset"] == "replication_distribution_review"
    write_dataset(events, "stock_distributions", "raw", {}, source="wrds_crsp")
    full = load_cached_panel(*args, return_convention="price", settle_distributions=True)
    assert full.metadata["distribution_dataset"] == "stock_distributions"
    np.testing.assert_array_equal(full.prices, targeted.prices)


def test_missing_action_cache_explains_build_command(cache):
    with pytest.raises(FileNotFoundError, match="src.data.build actions"):
        load_cached_panel(
            "2020-08-27", "2020-08-28", "2020-08-31", return_convention="price", settle_distributions=True
        )


def test_distribution_validation_ignores_outside_panel_events(cache):
    events = pd.DataFrame(
        {
            "permno": [999, 1],
            "date": [cache.date.iloc[-1], pd.Timestamp("2030-01-02")],
            "disseqnbr": [1, 1],
            "disordinaryflg": ["N", "N"],
            "distype": ["SP", "SP"],
            "dispaymenttype": ["OS", "OS"],
            "disdetailtype": ["SECSO", "SECSO"],
            "disdivamt": [np.nan, np.nan],
        }
    )
    out = normalize_crsp(cache, distributions=events)
    assert out.cash_dividend.sum() == 0
    assert out.attrs["zero_value_distributions"] == []


def test_secmwm_missing_amount_is_narrow_and_recorded_in_panel_metadata(cache):
    events = pd.DataFrame(
        {
            "permno": [1],
            "date": [cache.date.iloc[-1]],
            "disseqnbr": [1],
            "disordinaryflg": ["N"],
            "distype": ["SP"],
            "dispaymenttype": ["OP"],
            "disdetailtype": ["SECMWM"],
            "disdivamt": [np.nan],
        }
    )
    write_dataset(events, "stock_distributions", "raw", {}, source="wrds_crsp")
    panel = load_cached_panel(
        "2020-08-27", "2020-08-28", "2020-08-31", return_convention="price", settle_distributions=True
    )
    (assumption,) = panel.metadata["zero_value_distributions"]
    assert assumption["permno"] == 1 and assumption["date"] == "2020-08-31"
    assert assumption["assumed_amount"] == 0 and assumption["disdetailtype"] == "SECMWM"
    assert pd.isna(events.disdivamt.iloc[0])
    with pytest.raises(ValueError, match="finite and nonnegative"):
        normalize_crsp(cache, distributions=events.assign(disdetailtype="SECSO"))
    with pytest.raises(ValueError, match="finite and nonnegative"):
        normalize_crsp(cache, distributions=events.assign(disdivamt=-1.0))
    changed = cache.copy()
    changed.loc[2, "dlyprc"] = 46.0
    with pytest.raises(ValueError, match="mismatch"):
        normalize_crsp(changed, distributions=events)  # zero doesnt skip reconciliation
