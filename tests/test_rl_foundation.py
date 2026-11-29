import numpy as np
import pytest

from src.rl.evaluation.metrics import tracking_error
from src.rl.simulation.costs import paper_commission, square_root_cost
from src.rl.simulation.portfolio import rebalance


def test_commission_zero_minimum_per_share_and_cap():
    fees = paper_commission([0, 1, -1000, 1], [100, 1000, 100, 1])
    np.testing.assert_allclose(fees, [0, 1, 5, 0.005])


def test_initial_investment_has_analytic_per_share_solution():
    # w a hundred dollar stock the min and cap are inactive
    result = rebalance([0], [100], [1], cash=1_000_000)
    expected = 1_000_000 / (1 + 0.005 / 100)
    assert result.wealth == pytest.approx(expected)
    assert result.wealth + result.cost == pytest.approx(1_000_000)
    assert abs(result.residual) < 1e-6


def test_no_trade_is_free_and_weight_drift_is_corrected():
    unchanged = rebalance([50, 25], [100, 200], [0.5, 0.5])
    assert unchanged.cost == 0
    prices = np.array([110, 180])
    result = rebalance(unchanged.shares, prices, [0.5, 0.5])
    np.testing.assert_allclose(result.shares * prices / result.wealth, [0.5, 0.5])
    assert result.wealth + result.cost == pytest.approx(unchanged.shares @ prices)


def test_cash_flow_and_custom_zero_cost():
    result = rebalance(
        [10], [100], [1], cash_flow=-100, cost_function=lambda trades, prices: np.zeros_like(trades)
    )
    assert result.wealth == 900
    assert result.shares[0] == 9


def test_square_root_cost_units_symmetry_and_scaling():
    cost = square_root_cost([100, -100, 400, 0], [10] * 4, [0.02] * 4, [10000] * 4)
    np.testing.assert_allclose(cost, [2, 2, 16, 0])
    with pytest.raises(ValueError):
        square_root_cost([100], [10], [0.02], [0])


def test_impact_can_be_supplied_to_rebalancing():
    def impact(trades, prices):
        return square_root_cost(trades, prices, [0.02], [10000], coefficient=0.5)

    result = rebalance([0], [10], [1], cash=1000, cost_function=impact)
    assert result.wealth + result.cost == pytest.approx(1000)
    assert result.cost > 0


def test_invalid_inputs_and_nonconvergence_raise():
    with pytest.raises(ValueError, match="sum to one"):
        rebalance([0], [100], [0.5], cash=1000)
    with pytest.raises(ValueError, match="exhaust"):
        rebalance([0], [100], [1], cash=1000, cost_function=lambda q, p: np.array([1001]))
    with pytest.raises(RuntimeError, match="converge"):
        rebalance([0], [100], [1], cash=1_000_000, max_iterations=1)


def test_tracking_error_matches_paper_and_rejects_missing():
    assert tracking_error([0.01, -0.01], [0, 0]) == pytest.approx(0.01)
    assert tracking_error([0, 2], [0, 0], q=1) == 1
    with pytest.raises(ValueError):
        tracking_error([np.nan], [0])
    with pytest.raises(ValueError):
        tracking_error([0, 0], [0])


def test_newton_combined_cost_matches_fixed_point_and_derivatives():
    from src.rl.simulation.costs import paper_commission_derivative, square_root_cost_derivative

    prices = np.array([100.0, 50.0])
    sigma, adv = np.array([0.02, 0.03]), np.array([1e5, 2e5])

    def cost(q, p):
        return paper_commission(q, p) + square_root_cost(q, p, sigma, adv)

    def derivative(q, p):
        return paper_commission_derivative(q, p) + square_root_cost_derivative(q, p, sigma, adv)

    q = np.array([-300.0, 400.0])
    step = 1e-3
    np.testing.assert_allclose(
        derivative(q, prices), (cost(q + step, prices) - cost(q - step, prices)) / (2 * step), rtol=1e-7
    )
    args = ([800.0, 400.0], prices, [0.4, 0.6])
    fixed = rebalance(*args, cost_function=cost)
    newton = rebalance(*args, cost_function=cost, solver="newton", cost_derivative=derivative)
    np.testing.assert_allclose(newton.shares, fixed.shares, rtol=1e-11)
    assert abs(newton.residual) <= 1e-8 + 1e-12 * 100000
    numerical = rebalance(*args, cost_function=cost, solver="newton")
    assert numerical.wealth == pytest.approx(newton.wealth, rel=1e-11)


def test_newton_large_impact_and_failure_checks():
    # fixed point first step is infeasible but newton converges
    cost = lambda q, p: 2 * np.abs(q) ** 1.5
    slope = lambda q, p: 3 * np.sign(q) * np.sqrt(np.abs(q))
    result = rebalance([0], [1], [1], cash=1, cost_function=cost, solver="newton", cost_derivative=slope)
    assert result.wealth + result.cost == pytest.approx(1)
    with pytest.raises(ValueError, match="exhaust"):
        rebalance([0], [1], [1], cash=1, cost_function=cost)
    with pytest.raises(RuntimeError, match="converge"):
        rebalance([0], [1], [1], cash=1, cost_function=cost, solver="newton", max_iterations=1)
    with pytest.raises(RuntimeError, match="derivative"):
        rebalance(
            [0],
            [1],
            [1],
            cash=1,
            cost_function=cost,
            solver="newton",
            cost_derivative=lambda q, p: np.array([-2.0]),
        )
    unchanged = rebalance([1], [1], [1], cost_function=cost, solver="newton", cost_derivative=slope)
    assert unchanged.cost == 0
