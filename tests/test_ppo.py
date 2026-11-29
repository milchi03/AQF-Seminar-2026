import math

import pytest
import torch

from src.rl.training import ppo


def test_td_residuals_hand_calculated():
    rewards, values, next_values = (
        torch.tensor([-1.0, -2.0]),
        torch.tensor([-10.0, -9.0]),
        torch.tensor([-9.0, -8.0]),
    )
    torch.testing.assert_close(
        ppo.td_residuals(rewards, values, next_values, 0.99), torch.tensor([0.09, -0.92])
    )


def test_advantage_is_backward_recursion_and_keeps_order():
    # gamma lambda is a half and the wrong order would give other values
    torch.testing.assert_close(
        ppo.advantage(torch.tensor([1.0, 2.0, 4.0]), 1.0, 0.5), torch.tensor([3.0, 4.0, 4.0])
    )


def test_advantage_keeps_dtype():
    assert ppo.advantage(torch.tensor([1.0, 2.0], dtype=torch.float64), 0.99, 0.95).dtype == torch.float64


def test_targets_bootstrap_terminal_value():
    targets = ppo.targets(torch.tensor([1.0, 2.0, 4.0]), 8.0, 0.5)
    torch.testing.assert_close(targets, torch.tensor([4.0, 6.0, 8.0]))
    # closed form discounted rewards plus bootstrapped terminal value
    assert targets[0].item() == pytest.approx(1 + 0.5 * 2 + 0.25 * 4 + 0.125 * 8)


def test_clipped_surrogate_unchanged_policy_is_mean_advantage():
    log_probs = torch.tensor([-1.0, -3.0])
    result = ppo.clipped_surrogate(log_probs, log_probs, torch.tensor([1.0, -2.0]), 0.2)
    torch.testing.assert_close(result, torch.tensor(-0.5))


def test_clipped_surrogate_clips_ratio():
    # ratio above one plus eps w positive advantage gets clipped
    result = ppo.clipped_surrogate(
        torch.tensor([math.log(1.5)]), torch.tensor([0.0]), torch.tensor([1.0]), 0.2
    )
    torch.testing.assert_close(result, torch.tensor(1.2))


def test_clipped_surrogate_gradient_is_zero_only_where_clipped():
    new_log_probs = torch.tensor([math.log(1.5), 0.0], requires_grad=True)
    ppo.clipped_surrogate(new_log_probs, torch.zeros(2), torch.tensor([1.0, -2.0]), 0.2).backward()
    # first sample is clipped so no grad and the second has ratio one
    torch.testing.assert_close(new_log_probs.grad, torch.tensor([0.0, -1.0]))


def test_value_loss_rejects_broadcasting_shapes():
    with pytest.raises(AssertionError):
        ppo.value_loss(torch.zeros(3, 1), torch.zeros(3))


def test_combined_loss_value_and_gradients():
    new_log_probs = torch.zeros(2, requires_grad=True)
    values = torch.tensor([1.0, 3.0], requires_grad=True)
    loss = ppo.combined_loss(
        new_log_probs, torch.zeros(2), torch.tensor([1.0, -2.0]), 0.2, values, torch.tensor([0.0, 1.0]), 0.5
    )
    loss.backward()
    torch.testing.assert_close(loss, torch.tensor(1.75))
    torch.testing.assert_close(new_log_probs.grad, torch.tensor([-0.5, 1.0]))
    torch.testing.assert_close(values.grad, torch.tensor([0.5, 1.0]))
