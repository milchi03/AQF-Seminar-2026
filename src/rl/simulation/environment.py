"""Period-based return tracking; Sections 2.1, 3.2.2 and Equation 21."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from src.data.panel import MarketPanel
from src.rl.config import ReturnConfig
from src.rl.evaluation.metrics import tracking_error
from src.rl.simulation.costs import (
    paper_commission,
    paper_commission_derivative,
    square_root_cost,
    square_root_cost_derivative,
)
from src.rl.simulation.portfolio import CostFunction, advance_day


@dataclass(frozen=True)
class PeriodResult:
    """Next state, period reward, data-boundary flag and daily diagnostics."""

    state: NDArray[np.float64]
    reward: float
    truncated: bool
    portfolio_returns: NDArray[np.float64]
    costs: NDArray[np.float64]
    residuals: NDArray[np.float64]
    wealth: float
    ledger: list[dict]


class ReturnEnvironment:
    """Accept weights, rebalance daily, reward every M days; no policy fitting.

    Data boundaries truncate an infinite-horizon trajectory; future PPO must
    bootstrap there (Section 3.3.2). Missing optional features are omitted only
    for development panels; paper states require T-bill and usually VIX.
    """

    def __init__(
        self,
        panel: MarketPanel,
        config: ReturnConfig | None = None,
        cost_function: CostFunction = paper_commission,
    ) -> None:
        config = ReturnConfig() if config is None else config
        if config.period_days < 1 or config.lookback_days < 1:
            raise ValueError("Period and lookback lengths must be positive")
        if len(panel.dates) <= config.lookback_days + 1:
            raise ValueError("Panel needs lookback history and a future interval")
        if not np.isfinite(config.initial_wealth) or config.initial_wealth <= 0:
            raise ValueError("Initial wealth must be positive")
        self.panel, self.config, self.cost_function = panel, config, cost_function
        self.reset()

    def reset(self, start_index: int | None = None, end_index: int | None = None) -> NDArray[np.float64]:
        """Initialize cash at a decision date; end_index is the last valuation date."""
        start = self.config.lookback_days if start_index is None else start_index
        end = len(self.panel.dates) - 1 if end_index is None else end_index
        if (
            not isinstance(start, int)
            or not isinstance(end, int)
            or not self.config.lookback_days <= start < end < len(self.panel.dates)
        ):
            raise ValueError("Require lookback_days <= start_index < end_index < panel length")
        self.day, self.end = start, end
        self.shares = np.zeros(len(self.panel.permnos))
        self.cash = self.wealth = self.config.initial_wealth
        return self.observation()

    def snapshot(self) -> tuple:
        """Copy episode accounting state for independent worker transport."""
        return self.day, self.end, self.shares.copy(), self.cash, self.wealth

    def restore(self, snapshot: tuple) -> None:
        """Restore a snapshot from an environment with the same panel/config."""
        day, end, shares, cash, wealth = snapshot
        if not self.config.lookback_days <= day <= end < len(self.panel.dates):
            raise ValueError("Snapshot dates outside panel")
        shares = np.asarray(shares, dtype=float)
        if shares.shape != (len(self.panel.permnos),) or not np.isfinite(shares).all() or (shares < 0).any():
            raise ValueError("Invalid snapshot shares")
        if not np.isfinite([cash, wealth]).all() or cash < 0 or wealth <= 0:
            raise ValueError("Invalid snapshot cash/wealth")
        if not np.isclose(shares @ self.panel.prices[day] + cash, wealth, rtol=1e-12):
            raise ValueError("Snapshot holdings do not match wealth")
        self.day, self.end, self.shares, self.cash, self.wealth = day, end, shares.copy(), cash, wealth

    def feature_rows(self) -> NDArray[np.float64]:
        """Daily state features through the panel endpoint, in model column order.

        Volumes enter as log1p shares; training must call this only on a truncated training panel.
        """
        columns = [self.panel.index_returns[:, None]]
        for feature in (self.panel.vix, self.panel.tbill_rate):
            if feature is not None:
                columns.append(feature[1:, None])
        return np.column_stack([*columns, self.panel.stock_returns, np.log1p(self.panel.volumes[1:])])

    def observations(self, days: ArrayLike, *, dtype=np.float32) -> NDArray:
        """Batch lookback windows directly from the panel, without per-state stacking.

        Volumes enter as log1p shares, matching feature_rows() and the fitted scaling.
        """
        days = np.asarray(days)
        if days.ndim != 1 or days.dtype.kind not in "iu" or not len(days):
            raise ValueError("Decision days must be a nonempty integer vector")
        if (days < self.config.lookback_days).any() or (days >= len(self.panel.dates)).any():
            raise ValueError("Decision day outside available history")
        indices = days[:, None] - self.config.lookback_days + np.arange(self.config.lookback_days)
        columns = [self.panel.index_returns[indices, None]]
        for feature in (self.panel.vix, self.panel.tbill_rate):
            if feature is not None:
                columns.append(feature[indices + 1, None])
        columns.extend([self.panel.stock_returns[indices], np.log1p(self.panel.volumes[indices + 1])])
        return np.concatenate(columns, axis=-1).astype(dtype, copy=False)

    def observation(self) -> NDArray[np.float64]:
        """Section 3.2.2: history ending today, with fixed PERMNO ordering."""
        return self.observations([self.day], dtype=np.float64)[0]

    def step(self, weights: ArrayLike) -> PeriodResult:
        """Equations 7/21: one target for M days, reward negative period tracking error."""
        if self.day >= self.end:
            raise RuntimeError("Data boundary reached; reset before stepping")
        stop = min(self.day + self.config.period_days, self.end)
        beginning = self.day
        returns, costs, residuals = [], [], []
        ledger = []
        while self.day < stop:
            day, panel = self.day, self.panel
            wealth_before = self.wealth
            cost_function = self.cost_function
            cost_derivative = None
            if self.config.impact_cost:
                window = self.config.impact_window
                # only completed days before execution bc returns at j end on the next day
                returns_history = panel.stock_returns[day - window - 1 : day - 1]
                sigma = np.std(returns_history, axis=0, ddof=1)
                # convert old volumes to post split share units
                splits = np.cumprod(panel.split_multipliers[day - window + 1 : day + 1][::-1], axis=0)[::-1]
                adv = np.mean(panel.volumes[day - window : day] * splits, axis=0)

                def cost_function(trades, prices, sigma=sigma, adv=adv):
                    return self.cost_function(trades, prices) + square_root_cost(
                        trades, prices, sigma, adv, self.config.impact_coefficient
                    )

                if self.cost_function is paper_commission:

                    def cost_derivative(trades, prices, sigma=sigma, adv=adv):
                        return paper_commission_derivative(trades, prices) + square_root_cost_derivative(
                            trades, prices, sigma, adv, self.config.impact_coefficient
                        )

            result = advance_day(
                self.shares,
                self.cash,
                self.wealth,
                panel.prices[day],
                panel.prices[day + 1],
                panel.split_multipliers[day + 1],
                panel.cash_dividends[day + 1],
                weights,
                cost_function,
                solver="newton" if self.config.impact_cost else "fixed_point",
                cost_derivative=cost_derivative,
                trading_allowed=self.panel.trading_allowed is None or bool(self.panel.trading_allowed[day]),
            )
            self.shares, self.cash, self.wealth = result.shares, result.cash, result.wealth
            returns.append(result.portfolio_return)
            costs.append(result.trade.cost)
            residuals.append(result.trade.residual)
            ledger.append(
                {
                    "date": panel.dates[day + 1],
                    "trade_date": panel.dates[day],
                    "wealth_before": wealth_before,
                    "wealth_after": result.trade.wealth,
                    "next_wealth_before": result.wealth,
                    "cost": result.trade.cost,
                    "trade_skipped": self.panel.trading_allowed is not None
                    and not bool(self.panel.trading_allowed[day]),
                    "dividend_cash": float(result.shares @ panel.cash_dividends[day + 1]),
                    "portfolio_return": result.portfolio_return,
                    "index_return": panel.index_returns[day],
                    "solver_residual": result.trade.residual,
                }
            )
            self.day += 1
        error = tracking_error(returns, self.panel.index_returns[beginning:stop], self.config.q)
        # partial last periods use their actual length
        reward = -self.config.reward_scale * error
        return PeriodResult(
            self.observation(),
            reward,
            self.day == self.end,
            np.array(returns),
            np.array(costs),
            np.array(residuals),
            self.wealth,
            ledger,
        )
