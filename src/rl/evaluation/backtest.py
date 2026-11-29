"""Fixed-weight daily accounting baseline; Section 2.1 daily rebalancing."""

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from src.data.panel import MarketPanel
from src.rl.config import ReturnConfig
from src.rl.models.policy import EvaluationPolicy
from src.rl.simulation.costs import paper_commission
from src.rl.simulation.environment import ReturnEnvironment
from src.rl.simulation.portfolio import CostFunction, advance_day


def fixed_weight_backtest(
    panel: MarketPanel,
    weights: ArrayLike,
    initial_wealth: float,
    cost_function: CostFunction = paper_commission,
) -> pd.DataFrame:
    """Fully invest cash, maintain fixed weights daily, return one row per interval.

    Costs are charged at interval start; final valuation incurs no terminal
    rebalance/liquidation. No cash injections, interest or policy fitting.
    Normalized corporate actions are applied explicitly. Delisting settlement
    and changing investability remain unsupported by this initial baseline.
    """
    if not np.isfinite(initial_wealth) or initial_wealth <= 0:
        raise ValueError("Initial wealth must be finite and positive")
    shares = np.zeros(len(panel.permnos))
    cash = initial_wealth
    wealth_before = initial_wealth
    rows = []
    for day in range(len(panel.dates) - 1):
        result = advance_day(
            shares,
            cash,
            wealth_before,
            panel.prices[day],
            panel.prices[day + 1],
            panel.split_multipliers[day + 1],
            panel.cash_dividends[day + 1],
            weights,
            cost_function,
            trading_allowed=panel.trading_allowed is None or bool(panel.trading_allowed[day]),
        )
        shares, cash, next_wealth = result.shares, result.cash, result.wealth
        traded = result.trade
        rows.append(
            {
                "date": panel.dates[day + 1],
                "trade_date": panel.dates[day],
                "wealth_before": wealth_before,
                "wealth_after": traded.wealth,
                "next_wealth_before": next_wealth,
                "cost": traded.cost,
                "trade_skipped": panel.trading_allowed is not None and not bool(panel.trading_allowed[day]),
                "dividend_cash": float(result.shares @ panel.cash_dividends[day + 1]),
                "portfolio_return": result.portfolio_return,
                "index_return": panel.index_returns[day],
                "solver_residual": traded.residual,
            }
        )
        wealth_before = next_wealth
    return pd.DataFrame(rows)


def evaluate_policy(
    panel: MarketPanel,
    policy: EvaluationPolicy,
    config: ReturnConfig,
    *,
    start_index: int,
    end_index: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sections 2.1/3.3.3: deterministic decisions every M days, daily rebalancing.

    Caller supplies strictly held-out test boundaries and a frozen policy. Initial
    wealth is reset once per test window; holdings persist across decisions.
    Returns a daily ledger and long decision-date target weights, keyed by PERMNO.
    """
    env = ReturnEnvironment(panel, config)
    state = env.reset(start_index, end_index)
    ledger, weights_log = [], []
    while env.day < end_index:
        decision_date = panel.dates[env.day]
        weights = np.asarray(policy.deterministic_weights(state), dtype=float)
        if weights.shape != (len(panel.permnos),):
            raise ValueError("Policy weights must match panel asset order")
        result = env.step(weights)
        ledger.extend(result.ledger)
        weights_log.extend(
            {"date": decision_date, "permno": int(p), "weight": float(w)}
            for p, w in zip(panel.permnos, weights)
        )
        state = result.state
    return pd.DataFrame(ledger), pd.DataFrame(weights_log)
