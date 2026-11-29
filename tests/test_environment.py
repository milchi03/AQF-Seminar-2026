from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.data.panel import build_panel
from src.rl.config import ReturnConfig
from src.rl.evaluation.backtest import fixed_weight_backtest
from src.rl.evaluation.metrics import tracking_error
from src.rl.simulation.environment import ReturnEnvironment


def panel():
    dates = pd.bdate_range("2020-01-02", periods=8)
    stocks = pd.DataFrame(
        {
            "date": dates,
            "permno": 1,
            "price": [100, 101, 102, 103, 104, 105, 106, 107],
            "volume": np.arange(8) + 100,
            "split_multiplier": 1,
            "cash_dividend": 0,
        }
    )
    market = pd.DataFrame(
        {"date": dates, "index_level": 100.0, "vix": np.arange(8) + 20, "tbill_rate": 0.0001}
    )
    return build_panel(stocks, market, dates, [1])


def test_state_uses_only_information_through_decision_date():
    p = panel()
    cfg = ReturnConfig(lookback_days=2, period_days=3, initial_wealth=1000)
    env = ReturnEnvironment(p, cfg)
    state = env.observation()
    assert state.shape == (2, 5)  # index vix tbill stock return volume
    np.testing.assert_allclose(state[:, 1], [21, 22])
    changed = replace(p, prices=p.prices.copy(), stock_returns=p.stock_returns.copy())
    changed.stock_returns[2:] = 100
    np.testing.assert_array_equal(state, ReturnEnvironment(changed, cfg).observation())


def test_log_volume_matches_fitting_and_batched_states_without_mutating_panel():
    p = panel()
    p = replace(p, volumes=p.volumes.copy())
    p.volumes[1, 0] = 0
    p.volumes[2, 0] = 1e9
    original = p.volumes.copy()
    cfg = ReturnConfig(lookback_days=2, period_days=1, initial_wealth=1000)
    env = ReturnEnvironment(p, cfg)
    expected = np.log1p(original[1:])
    np.testing.assert_allclose(env.feature_rows()[:, -1:], expected)
    np.testing.assert_allclose(env.observation()[:, -1:], expected[:2])
    batch = env.observations([2, 4], dtype=np.float64)
    np.testing.assert_allclose(batch[0, :, -1:], expected[:2])
    np.testing.assert_allclose(batch[1, :, -1:], expected[2:4])
    np.testing.assert_array_equal(p.volumes, original)
    changed = replace(p, volumes=p.volumes.copy())
    changed.volumes[3:] = 1e12
    np.testing.assert_array_equal(env.observation(), ReturnEnvironment(changed, cfg).observation())


def test_period_rewards_partial_boundary_and_holdings_continuity():
    p = panel()
    cfg = ReturnConfig(lookback_days=2, period_days=3, initial_wealth=1000)
    env = ReturnEnvironment(p, cfg)
    first = env.step([1])
    second = env.step([1])
    assert len(first.portfolio_returns) == 3 and not first.truncated
    assert len(second.portfolio_returns) == 2 and second.truncated
    assert first.reward == pytest.approx(-1000 * tracking_error(first.portfolio_returns, [0] * 3))
    assert second.costs.sum() == 0  # no second initial investment
    assert second.reward == pytest.approx(-1000 * tracking_error(second.portfolio_returns, [0] * 2))
    with pytest.raises(RuntimeError):
        env.step([1])
    # baseline and env must share daily accounting
    sliced = replace(
        p,
        dates=p.dates[2:],
        prices=p.prices[2:],
        volumes=p.volumes[2:],
        split_multipliers=p.split_multipliers[2:],
        cash_dividends=p.cash_dividends[2:],
        stock_returns=p.stock_returns[2:],
        index_level=p.index_level[2:],
        index_returns=p.index_returns[2:],
    )
    ledger = fixed_weight_backtest(sliced, [1], 1000)
    np.testing.assert_allclose(
        np.r_[first.portfolio_returns, second.portfolio_returns], ledger.portfolio_return
    )
    assert second.wealth == pytest.approx(ledger.next_wealth_before.iloc[-1])


def test_reset_bounds_and_invalid_weights():
    env = ReturnEnvironment(panel(), ReturnConfig(lookback_days=2, period_days=3))
    with pytest.raises(ValueError):
        env.reset(0)
    with pytest.raises(ValueError):
        env.step([0.5])
    assert env.day == 2
    assert env.reset(3, 4).shape == (2, 5)
    assert env.step([1]).truncated


def test_impact_toggle_accounting_and_no_lookahead():
    from src.rl.simulation.costs import paper_commission, square_root_cost

    p = panel()
    cfg = ReturnConfig(lookback_days=3, period_days=1, initial_wealth=1000, impact_window=2)
    plain = ReturnEnvironment(p, cfg).step([1])
    enabled = replace(cfg, impact_cost=True)
    result = ReturnEnvironment(p, enabled).step([1])
    day = cfg.lookback_days
    sigma = p.stock_returns[:2].std(axis=0, ddof=1)
    adv = p.volumes[1:3].mean(axis=0)
    quantity = result.ledger[0]["wealth_after"] / p.prices[day]
    expected = paper_commission(quantity, p.prices[day]) + square_root_cost(
        quantity, p.prices[day], sigma, adv
    )
    assert result.costs[0] == pytest.approx(expected.sum())
    assert result.costs[0] > plain.costs[0]
    assert result.wealth < plain.wealth
    assert result.reward != plain.reward
    # execution day volume and returns arent used
    changed = replace(p, volumes=p.volumes.copy(), stock_returns=p.stock_returns.copy())
    changed.volumes[day:] *= 100
    changed.stock_returns[day - 1 :] = 100
    assert ReturnEnvironment(changed, enabled).step([1]).costs[0] == result.costs[0]
    zero = ReturnEnvironment(p, replace(enabled, impact_coefficient=0)).step([1])
    np.testing.assert_array_equal(zero.costs, plain.costs)


def test_impact_evaluation_uses_same_costs_and_checks_history():
    from src.rl.baseline import EqualWeightPolicy
    from src.rl.evaluation.backtest import evaluate_policy

    p = panel()
    cfg = ReturnConfig(lookback_days=3, period_days=1, initial_wealth=1000, impact_window=2, impact_cost=True)
    direct = ReturnEnvironment(p, cfg).step([1])
    ledger, _ = evaluate_policy(p, EqualWeightPolicy(1), cfg, start_index=3, end_index=4)
    assert ledger.cost.iloc[0] == direct.costs[0]
    with pytest.raises(ValueError, match="lookback"):
        ReturnConfig(lookback_days=2, impact_window=2, impact_cost=True)
    bad = replace(p, volumes=np.zeros_like(p.volumes))
    with pytest.raises(ValueError, match="ADV"):
        ReturnEnvironment(bad, cfg).step([1])


def test_impact_adv_uses_execution_date_share_units():
    from src.rl.simulation.costs import square_root_cost

    p = panel()
    splits = p.split_multipliers.copy()
    splits[3] = 2  # both prior volumes need post split conversion
    p = replace(p, split_multipliers=splits)
    cfg = ReturnConfig(lookback_days=3, period_days=1, initial_wealth=1000, impact_window=2, impact_cost=True)
    env = ReturnEnvironment(p, cfg, cost_function=lambda q, prices: np.zeros_like(q))
    result = env.step([1])
    quantity = result.ledger[0]["wealth_after"] / p.prices[3]
    expected = square_root_cost(
        quantity, p.prices[3], p.stock_returns[:2].std(axis=0, ddof=1), 2 * p.volumes[1:3].mean(axis=0)
    )
    assert result.costs[0] == pytest.approx(expected.sum())


def test_snapshot_and_batched_observations_are_independent():
    env = ReturnEnvironment(panel(), ReturnConfig(lookback_days=2, period_days=1, initial_wealth=1000))
    state = env.snapshot()
    env.step([1])
    env.restore(state)
    assert env.day == 2 and env.wealth == 1000
    state[2][0] = 123
    assert env.shares[0] == 0
    batch = env.observations([2, 4])
    assert batch.dtype == np.float32
    for i, day in enumerate([2, 4]):
        env.reset(day)
        np.testing.assert_array_equal(batch[i], env.observation().astype(np.float32))
    np.testing.assert_array_equal(env.feature_rows()[2:4], env.observation())


def test_missing_valuation_day_skips_trading_and_preserves_cash():
    p = panel()
    allowed = np.ones(len(p.dates), dtype=bool)
    allowed[3] = False
    p = replace(p, trading_allowed=allowed)
    env = ReturnEnvironment(p, ReturnConfig(lookback_days=2, period_days=1, initial_wealth=1000))
    env.step([1])
    shares = env.shares.copy()
    result = env.step([1])
    assert result.costs[0] == 0 and result.ledger[0]["trade_skipped"]
    np.testing.assert_array_equal(env.shares, shares)
    from src.data.panel import training_prefix

    np.testing.assert_array_equal(training_prefix(p, 4).trading_allowed, allowed[:5])
    # episode starting on the missing date stays in cash till the next valid date
    env.reset(3)
    result = env.step([1])
    assert env.cash == 1000 and env.wealth == 1000 and result.portfolio_returns[0] == 0
    assert result.ledger[0]["dividend_cash"] == 0
