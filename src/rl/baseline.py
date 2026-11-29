"""Equal-weight reference and static MM index-tracking comparison."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from src.data.panel import MarketPanel
from src.rl.config import MMConfig


class EqualWeightPolicy:
    """Unfitted evaluation reference; not the paper's MM comparison method."""

    def __init__(self, n_assets: int) -> None:
        if n_assets < 1:
            raise ValueError("Need at least one asset")
        self.n_assets = n_assets

    def deterministic_weights(self, state: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return fixed weights in the panel's asset order, independent of state."""
        return np.full(self.n_assets, 1 / self.n_assets)


@dataclass(frozen=True)
class MMFit:
    """Fitted weights in supplied column order; in-sample MSE and solver diagnostics."""

    weights: NDArray[np.float64]
    mse: float
    iterations: int
    stage_iterations: tuple[int, ...]


def _capped_simplex(values: NDArray[np.float64], cap: float) -> NDArray[np.float64]:
    """Euclidean projection onto sum(w)=1, 0<=w<=cap via its scalar KKT multiplier."""
    low, high = float(np.min(values) - cap), float(np.max(values))
    for _ in range(100):
        shift = (low + high) / 2
        weights = np.clip(values - shift, 0, cap)
        if abs(weights.sum() - 1) <= 1e-13:
            return weights
        if weights.sum() > 1:
            low = shift
        else:
            high = shift
    raise RuntimeError("Capped-simplex projection failed to reach budget tolerance")


def fit_mm(
    stock_returns: ArrayLike,
    index_returns: ArrayLike,
    settings: MMConfig | None = None,
) -> MMFit:
    """Fit ETE/log-sparsity MM to aligned decimal returns (T,N), (T,).

    Peng Sections 4.1-4.2/Table 3; Benidis et al., Sparse Portfolios (2018),
    Section III and the authors' sparseIndexTracking ETE formulation. This is
    an unaccelerated MM implementation, not a byte-for-byte port of their R code.
    Missing values raise. No dates, universe selection or trading are inferred.
    """
    cfg = MMConfig() if settings is None else settings
    x, target = np.asarray(stock_returns, dtype=float), np.asarray(index_returns, dtype=float)
    if x.ndim != 2 or min(x.shape) < 1 or target.shape != (x.shape[0],):
        raise ValueError("Need stock returns (T,N) and aligned index returns (T,)")
    if not np.isfinite(x).all() or not np.isfinite(target).all():
        raise ValueError("MM needs complete finite training returns; do not zero-pad missing history")
    if not np.isfinite(cfg.weight_cap) or not 0 < cfg.weight_cap <= 1 or x.shape[1] * cfg.weight_cap < 1:
        raise ValueError("Weight cap must be feasible: 0 < cap <= 1 and N*cap >= 1")
    if not np.isfinite(cfg.sparsity) or cfg.sparsity < 0:
        raise ValueError("Sparsity must be finite and nonnegative")
    if not np.isfinite(cfg.threshold) or not 0 <= cfg.threshold < cfg.weight_cap:
        raise ValueError("Threshold must be finite and below the weight cap")
    if (
        not np.isfinite(cfg.tolerance)
        or cfg.tolerance <= 0
        or not isinstance(cfg.max_iterations, int)
        or cfg.max_iterations < 1
    ):
        raise ValueError("Positive tolerance and integer iteration budget required")
    t, n = x.shape
    weights = np.full(n, 1 / n)
    a, g = x.T @ x / t, x.T @ target / t
    largest = float(np.linalg.eigvalsh(a)[-1])
    if largest == 0 and cfg.sparsity > 0:
        raise ValueError("All-zero returns with nonzero sparsity are a degenerate MM problem")
    iterations, stages = 0, []
    # smoothing continuation like sparseindextracking
    smoothing = 10.0 ** (-np.geomspace(1.0, 7.0, 11)) if cfg.sparsity > 0 else [1.0]
    if largest > 0:
        for p in smoothing:
            count = 0
            while True:
                if iterations >= cfg.max_iterations:
                    raise RuntimeError("MM did not converge within its iteration budget")
                # linearize the concave penalty and majorize the quadratic w the top eigenvalue
                penalty_gradient = cfg.sparsity / ((p + weights) * np.log1p(cfg.weight_cap / p))
                candidate = _capped_simplex(
                    weights - (2 * (a @ weights - g) + penalty_gradient) / (2 * largest), cfg.weight_cap
                )
                change = np.max(np.abs(candidate - weights))
                weights = candidate
                iterations += 1
                count += 1
                if change <= cfg.tolerance:
                    break
            stages.append(count)
    # drop tiny weights like peng then fix roundoff and the cap after renorm
    support = weights > cfg.threshold
    if support.sum() * cfg.weight_cap < 1:
        raise ValueError("Threshold leaves too few assets to satisfy the weight cap")
    kept = weights[support] / weights[support].sum()
    weights = np.zeros(n)
    weights[support] = _capped_simplex(kept, cfg.weight_cap)
    return MMFit(weights, float(np.mean((x @ weights - target) ** 2)), iterations, tuple(stages))


class MMPolicy:
    """Fit once before testing; reuse fixed targets with the existing daily simulator.

    This implements the static MM comparison. Dynamic membership changes require
    an explicit team refit/execution rule; do not silently renormalize on removal.
    """

    def __init__(self, fit: MMFit) -> None:
        self.fit = fit
        self.weights = fit.weights.copy()

    def deterministic_weights(self, state: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return fitted targets in original slot order; no fitting during evaluation."""
        return self.weights.copy()


def fit_mm_panel(
    panel: MarketPanel,
    decision_date: str,
    *,
    asset_mask: ArrayLike | None = None,
    history_mask: ArrayLike | None = None,
    settings: MMConfig | None = None,
) -> MMPolicy:
    """Peng Section 4.1: fit on (decision_date - one calendar year, decision_date].

    Uses only returns ending at/before the decision close. Optional active mask
    selects current slots; inactive fitted weights are zero. Every selected asset
    needs complete historical returns. If history is padded, supply a boolean
    history_mask with the same (T-1,N) shape as stock_returns; active missing
    histories are rejected rather than treated as zero realized returns.
    """
    decision = pd.Timestamp(decision_date)
    beginning = decision - pd.DateOffset(years=1)
    if decision not in panel.dates or panel.dates[0] > beginning:
        raise ValueError("Panel must include the decision date and full preceding year")
    active = np.ones(len(panel.permnos), dtype=bool) if asset_mask is None else np.asarray(asset_mask)
    if active.shape != panel.permnos.shape or active.dtype != bool or not active.any():
        raise ValueError("Asset mask must be boolean with one entry per slot and active assets")
    dates = panel.dates[1:]
    window = (dates > beginning) & (dates <= decision)
    if history_mask is not None:
        history = np.asarray(history_mask)
        if history.shape != panel.stock_returns.shape or history.dtype != bool:
            raise ValueError("History mask must be boolean and match interval returns")
        if not history[window][:, active].all():
            raise ValueError("Active assets need complete preceding-year history for MM")
    result = fit_mm(panel.stock_returns[window][:, active], panel.index_returns[window], settings)
    weights = np.zeros(len(panel.permnos))
    weights[active] = result.weights
    return MMPolicy(MMFit(weights, result.mse, result.iterations, result.stage_iterations))
