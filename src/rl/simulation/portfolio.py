"""Self-financing, long-only rebalancing at supplied executable prices."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from src.rl.simulation.costs import _default_commission, paper_commission, paper_commission_derivative

CostFunction = Callable[[NDArray[np.float64], NDArray[np.float64]], ArrayLike]


def mark_to_market(
    shares: ArrayLike,
    next_prices: ArrayLike,
    split_multipliers: ArrayLike,
    cash_dividends: ArrayLike,
) -> tuple[NDArray[np.float64], float, float]:
    """Advance post-trade holdings to next pre-trade valuation.

    Multipliers are new shares per old share; dividends are USD per new share.
    Returns adjusted shares, dividend cash and pre-trade USD wealth. Dividends
    remain cash until the next rebalance; no synthetic interest is credited.
    """
    shares, prices, splits, dividends = (
        np.asarray(x, dtype=float) for x in (shares, next_prices, split_multipliers, cash_dividends)
    )
    if (
        shares.ndim != 1
        or not len(shares)
        or any(x.shape != shares.shape for x in (prices, splits, dividends))
    ):
        raise ValueError("Daily accounting inputs must be matching nonempty vectors")
    if not all(np.isfinite(x).all() for x in (shares, prices, splits, dividends)):
        raise ValueError("Daily accounting inputs must be finite")
    if (shares < 0).any() or (prices <= 0).any() or (splits <= 0).any() or (dividends < 0).any():
        raise ValueError("Holdings/dividends must be nonnegative; prices/splits positive")
    adjusted = shares * splits
    dividend_cash = float(adjusted @ dividends)
    wealth = float(adjusted @ prices + dividend_cash)
    return adjusted, dividend_cash, wealth


@dataclass(frozen=True)
class RebalanceResult:
    """Post-trade shares, USD wealth/cost and numerical solver diagnostics."""

    shares: NDArray[np.float64]
    wealth: float
    cost: float
    iterations: int
    residual: float


@dataclass(frozen=True)
class DailyResult:
    """Next pre-trade holdings and current daily accounting."""

    shares: NDArray[np.float64]
    cash: float
    wealth: float
    trade: RebalanceResult
    portfolio_return: float


def advance_day(
    shares: ArrayLike,
    cash: float,
    wealth_before: float,
    prices: ArrayLike,
    next_prices: ArrayLike,
    split_multipliers: ArrayLike,
    cash_dividends: ArrayLike,
    weights: ArrayLike,
    cost_function: CostFunction = paper_commission,
    *,
    solver: str = "fixed_point",
    cost_derivative: CostFunction | None = None,
    trading_allowed: bool = True,
) -> DailyResult:
    """Section 2.1: rebalance now and value next day, including the current cost."""
    if not np.isfinite(wealth_before) or wealth_before <= 0:
        raise ValueError("Pre-trade wealth must be positive and finite")
    if not np.isclose(np.asarray(shares) @ np.asarray(prices) + cash, wealth_before, rtol=1e-12):
        raise ValueError("Holdings and cash do not match pre-trade wealth")
    if not trading_allowed:
        # missing valuation so keep holdings and cash and dont trade
        adjusted, dividend_cash, wealth = mark_to_market(
            shares, next_prices, split_multipliers, cash_dividends
        )
        wealth += cash
        trade = RebalanceResult(np.asarray(shares, dtype=float).copy(), wealth_before, 0.0, 0, 0.0)
        return DailyResult(adjusted, cash + dividend_cash, wealth, trade, wealth / wealth_before - 1)
    trade = rebalance(
        shares,
        prices,
        weights,
        cash=cash,
        cost_function=cost_function,
        solver=solver,
        cost_derivative=cost_derivative,
    )
    adjusted, dividend_cash, wealth = mark_to_market(
        trade.shares,
        next_prices,
        split_multipliers,
        cash_dividends,
    )
    return DailyResult(adjusted, dividend_cash, wealth, trade, wealth / wealth_before - 1)


def rebalance(
    shares: ArrayLike,
    prices: ArrayLike,
    weights: ArrayLike,
    cash: float = 0.0,
    cash_flow: float = 0.0,
    cost_function: CostFunction = paper_commission,
    rtol: float = 1e-12,
    atol: float = 1e-8,
    max_iterations: int = 100,
    *,
    solver: str = "fixed_point",
    cost_derivative: CostFunction | None = None,
) -> RebalanceResult:
    """Equations 18-19: solve for post-cost wealth and target holdings.

    Shares are actual shares; prices, cash and cash_flow are USD. The result is
    fully invested. Corporate actions must be applied to input holdings first.
    A custom cost must return nonnegative per-asset costs; convergence is checked,
    but Proposition 3.1 is not claimed for arbitrary costs (including impact).
    solver="newton" uses F(V)=V+C(V)-available, starting at available wealth.
    cost_derivative returns per-asset derivatives with respect to signed shares;
    custom costs without a derivative use finite differences. Invalid steps raise.
    No global Newton guarantee is claimed for combined min/max commissions and impact.
    """
    if solver not in {"fixed_point", "newton"}:
        raise ValueError("Unknown rebalancing solver")
    shares, prices, weights = (np.asarray(x, dtype=float) for x in (shares, prices, weights))
    if shares.ndim != 1 or not len(shares) or shares.shape != prices.shape or shares.shape != weights.shape:
        raise ValueError("Shares, prices and weights must be matching nonempty vectors")
    if not all(np.isfinite(x).all() for x in (shares, prices, weights)):
        raise ValueError("Portfolio inputs must be finite")
    if (shares < 0).any() or (prices <= 0).any() or (weights < 0).any():
        raise ValueError("Long-only holdings/weights and positive prices required")
    if not np.isclose(weights.sum(), 1.0, rtol=0, atol=1e-12):
        raise ValueError("Weights must sum to one")
    if not all(np.isfinite(x) for x in (cash, cash_flow, rtol, atol)) or cash < 0 or rtol < 0 or atol < 0:
        raise ValueError("Cash must be nonnegative and tolerances finite and nonnegative")
    if not isinstance(max_iterations, int) or max_iterations < 1 or rtol + atol == 0:
        raise ValueError("Positive iteration limit and stopping tolerance required")
    available = float(shares @ prices + cash + cash_flow)
    if available <= 0:
        raise ValueError("Available wealth must be positive")

    # default commission skips revalidation bc arrays were checked above
    evaluate_cost = _default_commission if cost_function is paper_commission else cost_function

    def costs(wealth: float) -> tuple[NDArray[np.float64], float]:
        target = weights * wealth / prices
        fees = np.asarray(evaluate_cost(target - shares, prices), dtype=float)
        if fees.shape != shares.shape or not np.isfinite(fees).all() or (fees < 0).any():
            raise ValueError("Cost function must return finite, nonnegative per-asset costs")
        return target, float(fees.sum())

    if solver == "newton":
        # newton from the upper wealth bound and we check convergence
        # bc commission plus impact isnt convex
        derivative = cost_derivative
        if derivative is None and cost_function is paper_commission:
            derivative = paper_commission_derivative
        tolerance = atol + rtol * available
        wealth = available
        for iteration in range(1, max_iterations + 1):
            target, fee = costs(wealth)
            residual = wealth + fee - available
            if abs(residual) <= tolerance:
                return RebalanceResult(target, wealth, fee, iteration, residual)
            if derivative is not None:
                slopes = np.asarray(derivative(target - shares, prices), dtype=float)
                if slopes.shape != shares.shape or not np.isfinite(slopes).all():
                    raise ValueError("Cost derivative must return finite per-asset slopes")
                slope = 1.0 + float(slopes @ (weights / prices))
            else:
                # custom costs may skip derivatives so use a bounded numerical estimate
                step = np.cbrt(np.finfo(float).eps) * available
                lower, upper = max(0.0, wealth - step), min(available, wealth + step)
                slope = 1.0 + (costs(upper)[1] - costs(lower)[1]) / (upper - lower)
            if not np.isfinite(slope) or slope <= 0:
                raise RuntimeError("Newton derivative is nonpositive or nonfinite")
            updated = wealth - residual / slope
            if not np.isfinite(updated) or not 0 < updated <= available:
                raise RuntimeError("Newton step leaves the positive available-wealth domain")
            wealth = updated
        raise RuntimeError("Newton rebalancing failed to converge")

    wealth = available
    for iteration in range(1, max_iterations + 1):
        _, fee = costs(wealth)
        updated = available - fee
        if updated <= 0:
            raise ValueError("Transaction costs exhaust available wealth")
        target, fee = costs(updated)
        residual = updated + fee - available
        tolerance = atol + rtol * available
        if abs(updated - wealth) <= tolerance and abs(residual) <= tolerance:
            return RebalanceResult(target, updated, fee, iteration, residual)
        wealth = updated
    raise RuntimeError("Rebalancing failed to converge; check cost model and tolerances")
