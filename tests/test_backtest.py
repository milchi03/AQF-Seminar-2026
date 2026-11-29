import numpy as np
import pandas as pd
import pytest

from src.data.panel import build_panel
from src.rl.evaluation.backtest import fixed_weight_backtest
from src.rl.simulation.portfolio import mark_to_market


def zero_cost(trades, prices):
    return np.zeros_like(trades)


def test_split_and_dividend_valuation():
    shares, cash, wealth = mark_to_market([10], [49], [2], [1])
    assert shares.tolist() == [20]
    assert cash == 20
    assert wealth == 1000


def make_panel(prices, splits=None, dividends=None):
    dates = pd.bdate_range("2020-01-02", periods=len(prices))
    stocks = pd.DataFrame(
        {
            "date": dates,
            "permno": 1,
            "price": prices,
            "volume": 10000,
            "split_multiplier": splits if splits is not None else np.ones(len(prices)),
            "cash_dividend": dividends if dividends is not None else np.zeros(len(prices)),
        }
    )
    market = pd.DataFrame({"date": dates, "index_level": np.ones(len(prices)) * 100})
    return build_panel(stocks, market, dates, [1])


def test_split_does_not_destroy_wealth_and_dividends_reinvest_next_day():
    panel = make_panel([100, 50, 49, 50], splits=[1, 2, 1, 1], dividends=[0, 0, 1, 0])
    result = fixed_weight_backtest(panel, [1], 1000, zero_cost)
    np.testing.assert_allclose(result.next_wealth_before, [1000, 1000, 1000 * 50 / 49])
    np.testing.assert_allclose(result.portfolio_return, [0, 0, 50 / 49 - 1])
    assert result.dividend_cash.tolist() == [0, 20, 0]
    assert len(result) == 3  # no trade or liquidation at the final price date


def test_initial_cost_hits_first_interval_and_no_terminal_fee():
    result = fixed_weight_backtest(make_panel([100, 100, 100]), [1], 1_000_000)
    wealth = 1_000_000 / (1 + 0.005 / 100)
    assert result.iloc[0].portfolio_return == pytest.approx(wealth / 1_000_000 - 1)
    assert result.iloc[0].cost == pytest.approx(1_000_000 - wealth)
    assert result.iloc[1].cost == 0
    assert result.iloc[1].portfolio_return == 0


def test_two_stock_fixed_weights_have_hand_calculated_path():
    dates = pd.bdate_range("2020-01-02", periods=3)
    stocks = pd.DataFrame(
        {
            "date": np.repeat(dates, 2),
            "permno": [1, 2] * 3,
            "price": [100, 100, 110, 90, 121, 81],
            "volume": 1000,
            "split_multiplier": 1,
            "cash_dividend": 0,
        }
    )
    panel = build_panel(stocks, pd.DataFrame({"date": dates, "index_level": [100] * 3}), dates, [1, 2])
    result = fixed_weight_backtest(panel, [0.5, 0.5], 1000, zero_cost)
    # daily rebalanced ew returns are zero while buy and hold wouldnt be
    np.testing.assert_allclose(result.next_wealth_before, [1000, 1000])
