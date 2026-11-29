from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.data.panel import MarketPanel
from src.rl.baseline import MMPolicy, fit_mm, fit_mm_panel
from src.rl.config import MMConfig


def test_mm_recovers_known_feasible_weights_and_reports_mse():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 0.01, (300, 4))
    target = x @ np.array([0.1, 0.2, 0.3, 0.4])
    result = fit_mm(x, target)
    np.testing.assert_allclose(result.weights, [0.1, 0.2, 0.3, 0.4], atol=1e-6)
    assert result.mse < 1e-16
    assert result.weights.sum() == pytest.approx(1.0, abs=1e-12)
    assert len(result.stage_iterations) == 11
    assert result.iterations == sum(result.stage_iterations)
    policy = MMPolicy(result)
    returned = policy.deterministic_weights(np.zeros((1, 1)))
    returned[:] = 0
    assert policy.weights.sum() == pytest.approx(1.0)


def test_two_asset_solution_matches_analytic_capped_least_squares():
    rng = np.random.default_rng(2)
    x = rng.normal(0, 0.01, (200, 2))
    target = 0.9 * x[:, 0] + 0.1 * x[:, 1]
    result = fit_mm(x, target, MMConfig(weight_cap=0.7, sparsity=0))
    np.testing.assert_allclose(result.weights, [0.7, 0.3], atol=1e-7)


def test_constant_returns_and_infeasible_inputs():
    result = fit_mm(np.zeros((20, 3)), np.zeros(20), MMConfig(sparsity=0))
    np.testing.assert_allclose(result.weights, [1 / 3] * 3)
    with pytest.raises(ValueError, match="feasible"):
        fit_mm(np.ones((10, 1)), np.ones(10))
    with pytest.raises(ValueError, match="finite"):
        fit_mm(np.array([[np.nan, 0.0]]), [0.0])
    with pytest.raises(ValueError, match="Threshold"):
        fit_mm(np.zeros((20, 3)), np.zeros(20), MMConfig(sparsity=0, threshold=0.4))
    rng = np.random.default_rng(3)
    x = rng.normal(size=(30, 3))
    with pytest.raises(RuntimeError, match="converge"):
        fit_mm(x, x[:, 0], MMConfig(max_iterations=1))


def test_fit_panel_uses_only_preceding_year_and_current_mask():
    rng = np.random.default_rng(4)
    dates = pd.bdate_range("2019-01-01", "2021-02-01")
    x = rng.normal(0, 0.01, (len(dates) - 1, 3))
    target = 0.4 * x[:, 0] + 0.6 * x[:, 1]
    panel = MarketPanel(
        dates,
        np.array([1, 2, 3]),
        np.ones((len(dates), 3)),
        np.ones((len(dates), 3)),
        np.ones((len(dates), 3)),
        np.zeros((len(dates), 3)),
        x,
        np.ones(len(dates)),
        target,
        None,
        None,
    )
    mask = np.array([True, True, False])
    cfg = MMConfig(weight_cap=0.7)
    first = fit_mm_panel(panel, "2021-01-04", asset_mask=mask, settings=cfg)
    changed = replace(panel, stock_returns=x.copy(), index_returns=target.copy())
    outside = (dates[1:] <= "2020-01-04") | (dates[1:] > "2021-01-04")
    changed.stock_returns[outside] = 1e6
    changed.index_returns[outside] = -1e6
    changed.stock_returns[:, 2] = np.nan  # inactive slots shouldnt constrain the fit
    second = fit_mm_panel(changed, "2021-01-04", asset_mask=mask, settings=cfg)
    np.testing.assert_allclose(first.weights, [0.4, 0.6, 0.0], atol=1e-6)
    np.testing.assert_array_equal(first.weights, second.weights)
    with pytest.raises(ValueError, match="full preceding year"):
        fit_mm_panel(panel, "2019-06-03")
    history = np.ones(x.shape, dtype=bool)
    history[dates[1:] == "2020-07-01", 0] = False
    with pytest.raises(ValueError, match="complete preceding-year"):
        fit_mm_panel(panel, "2021-01-04", asset_mask=mask, history_mask=history, settings=cfg)


def test_nonzero_sparsity_improves_penalized_objective():
    rng = np.random.default_rng(11)
    x = rng.normal(0, 0.01, (150, 4))
    target = 0.5 * x[:, 0] + 0.5 * x[:, 1]
    cfg = MMConfig(sparsity=1e-3)
    result = fit_mm(x, target, cfg)

    def objective(w):
        return np.mean((x @ w - target) ** 2) + cfg.sparsity * np.log1p(w / 1e-7).sum() / np.log1p(0.5 / 1e-7)

    assert objective(result.weights) < objective(np.full(4, 0.25))
    assert (result.weights <= 0.5 + 1e-12).all()
