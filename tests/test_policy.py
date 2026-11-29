import math

import numpy as np
import pytest
import torch

from src.rl.models.networks import ActorCritic
from src.rl.models.policy import (
    GaussianPolicy,
    action_log_prob,
    portfolio_weights,
    sample_action,
    state_to_tensors,
)


def test_clipped_likelihood_has_boundary_masses_and_masked_gradients():
    mean = torch.zeros((1, 4), dtype=torch.float64, requires_grad=True)
    scale = torch.ones((1, 4), dtype=torch.float64, requires_grad=True)
    action = torch.tensor([[-1.0, 0.0, 1.0, float("nan")]], dtype=torch.float64)
    mask = torch.tensor([[True, True, True, False]])
    log_prob = action_log_prob(action, mean, scale, mask)
    expected = 2 * math.log(0.15865525393145707) - 0.5 * math.log(2 * math.pi)
    assert log_prob.item() == pytest.approx(expected)
    log_prob.backward()
    assert torch.isfinite(mean.grad).all() and torch.isfinite(scale.grad).all()
    assert mean.grad[0, -1] == 0 and scale.grad[0, -1] == 0


def test_far_tail_boundary_likelihood_is_finite():
    mean = torch.tensor([[100.0, -100.0]], dtype=torch.float64, requires_grad=True)
    prob = action_log_prob(
        torch.tensor([[-1.0, 1.0]], dtype=torch.float64),
        mean,
        torch.ones_like(mean),
        torch.ones_like(mean, dtype=torch.bool),
    )
    assert torch.isfinite(prob).all()
    prob.sum().backward()
    assert torch.isfinite(mean.grad).all()


def test_seeded_sampling_clips_and_ignores_inactive_parameters():
    mean = torch.tensor([[-100.0, 100.0, float("nan")]])
    scale = torch.tensor([[0.01, 0.01, float("nan")]])
    mask = torch.tensor([[True, True, False]])
    torch.manual_seed(7)
    first = sample_action(mean, scale, mask)
    torch.manual_seed(7)
    torch.testing.assert_close(first, sample_action(mean, scale, mask))
    torch.testing.assert_close(first, torch.tensor([[-1.0, 1.0, 0.0]]))
    weights = portfolio_weights(first, mask)
    assert weights.dtype == torch.float64 and weights[0, -1] == 0
    assert weights.sum().item() == pytest.approx(1.0, abs=1e-12)
    torch.testing.assert_close(
        portfolio_weights(torch.zeros_like(mean), torch.tensor([[False, True, False]])),
        torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float64),
    )


def model_inputs():
    torch.manual_seed(0)
    model = ActorCritic(2, lookback=3, hidden_width=4, actor_depth=1, critic_depth=1)
    flat = np.arange(21, dtype=float).reshape(3, 7) / 100
    return model, flat, state_to_tensors(flat, model)


def test_converter_preserves_feature_order_and_explicit_masks():
    model, flat, tensors = model_inputs()
    market, stocks, history, assets = tensors
    np.testing.assert_allclose(market[0].numpy(), flat[:, :3], atol=1e-7)
    np.testing.assert_allclose(stocks[0, :, :, 0].numpy(), flat[:, 3:5].T, atol=1e-7)
    np.testing.assert_allclose(stocks[0, :, :, 1].numpy(), flat[:, 5:].T, atol=1e-7)
    assert history.all() and assets.all()
    assets[:, 1] = False
    assert not state_to_tensors(flat, model, asset_mask=assets)[3][0, 1]
    with pytest.raises(ValueError, match="shape"):
        state_to_tensors(flat[:, :-1], model)


def test_policy_recomputed_likelihood_and_gradients():
    model, _, tensors = model_inputs()
    model.eval()  # same frozen norm for old and new likelihoods
    policy = GaussianPolicy(model)
    sample = policy.sample(*tensors)
    assert not sample.actions.requires_grad
    assert sample.log_prob.shape == sample.values.shape == (1,)
    log_prob, value = policy.evaluate_actions(*tensors, sample.actions)
    torch.testing.assert_close(log_prob, sample.log_prob)
    (-log_prob.mean() + value.square().mean()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_deterministic_adapter_freezes_bn_and_restores_mixed_modes():
    model, flat, tensors = model_inputs()
    policy = GaussianPolicy(model).train()
    model.mean_net.eval()  # mixed norm schedule must survive eval too
    before_modes = [m.training for m in policy.modules()]
    before_buffers = {name: value.clone() for name, value in model.named_buffers()}
    weights = policy.deterministic_weights(flat)
    assert weights.shape == (2,) and weights.sum() == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_array_equal(weights, policy.deterministic_weights(flat))
    assert [m.training for m in policy.modules()] == before_modes
    for name, buffer in model.named_buffers():
        torch.testing.assert_close(buffer, before_buffers[name])
    model.eval()
    with torch.no_grad():
        mean, _, _ = model(*tensors)
    expected = portfolio_weights(mean.clamp(-1, 1), tensors[-1])
    np.testing.assert_allclose(weights, expected[0].numpy())


def test_invalid_bounds_actions_and_masks_raise():
    mean = torch.zeros(1, 2)
    mask = torch.ones_like(mean, dtype=torch.bool)
    with pytest.raises(ValueError, match="bound"):
        sample_action(mean, torch.ones_like(mean), mask, bound=0)
    with pytest.raises(ValueError, match="positive"):
        action_log_prob(mean, mean, torch.zeros_like(mean), mask)
    with pytest.raises(ValueError, match="inside"):
        action_log_prob(mean + 2, mean, torch.ones_like(mean), mask)
    with pytest.raises(ValueError, match="active asset"):
        portfolio_weights(mean, ~mask)
