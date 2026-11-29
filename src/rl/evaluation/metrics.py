"""Tracking-error definitions; input observations must already be date-aligned."""

import numpy as np
from numpy.typing import ArrayLike


def tracking_error(portfolio: ArrayLike, benchmark: ArrayLike, q: float = 2.0) -> float:
    """Equations 1/8: L-q mean error, in the same units as the supplied vectors.

    For Equation 1 pass decimal daily returns; for Equation 8 pass pre-trade
    wealth divided by N_0 and the benchmark index level. Missing values raise.
    """
    portfolio, benchmark = (np.asarray(x, dtype=float) for x in (portfolio, benchmark))
    if portfolio.ndim != 1 or not len(portfolio) or portfolio.shape != benchmark.shape:
        raise ValueError("Inputs must be matching nonempty vectors")
    if not np.isfinite(portfolio).all() or not np.isfinite(benchmark).all():
        raise ValueError("Tracking observations must be finite")
    if not np.isfinite(q) or q <= 0:
        raise ValueError("q must be finite and positive")
    return float(np.mean(np.abs(portfolio - benchmark) ** q) ** (1 / q))
