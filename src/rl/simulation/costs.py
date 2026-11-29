"""Per-trade dollar costs; signed trade sizes are in actual shares."""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def paper_commission(
    trades: ArrayLike,
    prices: ArrayLike,
    per_share: float = 0.005,
    minimum: float = 1.0,
    value_cap: float = 0.005,
) -> NDArray[np.float64]:
    """Equation 16: commission per asset in USD, including zero-cost zero trades."""
    trades, prices = np.broadcast_arrays(np.asarray(trades, dtype=float), np.asarray(prices, dtype=float))
    if not np.isfinite(trades).all() or not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("Trades must be finite and prices finite and positive")
    if not all(np.isfinite(x) and x >= 0 for x in (per_share, minimum, value_cap)):
        raise ValueError("Commission parameters must be finite and nonnegative")
    quantity = np.abs(trades)
    return np.minimum(np.maximum(per_share * quantity, minimum), value_cap * prices * quantity)


def _default_commission(trades: NDArray, prices: NDArray) -> NDArray:
    """Default Eq. 16 arithmetic for the solver's already-validated array inputs."""
    quantity = np.abs(trades)
    return np.minimum(np.maximum(0.005 * quantity, 1.0), 0.005 * prices * quantity)


def square_root_cost(
    trades: ArrayLike,
    prices: ArrayLike,
    daily_volatility: ArrayLike,
    average_daily_volume: ArrayLike,
    coefficient: float = 1.0,
) -> NDArray[np.float64]:
    """Extension: average-slippage cost in USD; volatility decimal, ADV shares.

    The coefficient models average execution slippage, not terminal impact.
    Inputs must be estimated using information available before execution.
    """
    quantity, prices, sigma, adv = np.broadcast_arrays(
        np.abs(np.asarray(trades, dtype=float)),
        np.asarray(prices, dtype=float),
        np.asarray(daily_volatility, dtype=float),
        np.asarray(average_daily_volume, dtype=float),
    )
    if not all(np.isfinite(x).all() for x in (quantity, prices, sigma, adv)):
        raise ValueError("Impact inputs must be finite")
    if (prices <= 0).any() or (adv <= 0).any() or (sigma < 0).any():
        raise ValueError("Prices and ADV must be positive; volatility nonnegative")
    if not np.isfinite(coefficient) or coefficient < 0:
        raise ValueError("Impact coefficient must be finite and nonnegative")
    return prices * quantity * coefficient * sigma * np.sqrt(quantity / adv)


def paper_commission_derivative(trades: ArrayLike, prices: ArrayLike) -> NDArray[np.float64]:
    """Signed-share derivative of default Equation 16 fees; one-sided choice at kinks."""
    trades, prices = np.broadcast_arrays(np.asarray(trades, float), np.asarray(prices, float))
    quantity = np.abs(trades)
    per_share, minimum, cap = 0.005 * quantity, 1.0, 0.005 * prices * quantity
    inner = np.maximum(per_share, minimum)
    slope = np.where(cap <= inner, 0.005 * prices, np.where(per_share >= minimum, 0.005, 0.0))
    return np.sign(trades) * slope


def square_root_cost_derivative(
    trades: ArrayLike,
    prices: ArrayLike,
    daily_volatility: ArrayLike,
    average_daily_volume: ArrayLike,
    coefficient: float = 1.0,
) -> NDArray[np.float64]:
    """Proof Eq. (3.3) via chain rule: derivative per signed share; zero at no trade."""
    trades = np.asarray(trades, float)
    return (
        1.5
        * np.asarray(prices)
        * coefficient
        * np.asarray(daily_volatility)
        * np.sign(trades)
        * np.sqrt(np.abs(trades) / np.asarray(average_daily_volume))
    )
