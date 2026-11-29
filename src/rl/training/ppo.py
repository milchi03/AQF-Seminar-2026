import torch as t


def td_residuals(rewards: t.Tensor, values: t.Tensor, next_values: t.Tensor, gamma: float) -> t.Tensor:
    """TD residuals of one episode: delta_t = r_t + gamma * V_old(s_{t+1}) - V_old(s_t).

    Inputs have shape (T,), T = number of decisions in the episode. Values come from the
    old critic and are stored during the rollout (Algorithm 3, line 8). Returns shape (T,).
    """
    return rewards + gamma * next_values - values


def advantage(residuals: t.Tensor, gamma: float, lambda_: float) -> t.Tensor:
    """GAE advantages of one episode (Eq. 35): A_t = delta_t + gamma * lambda * A_{t+1}.

    Input: TD residuals of shape (T,) from td_residuals. The recursion starts at zero after
    the last step and does not carry into the next episode. Returns shape (T,).
    """
    advantages = t.zeros_like(residuals)
    running = 0.0
    for i in reversed(range(len(residuals))):
        running = residuals[i] + gamma * lambda_ * running
        advantages[i] = running
    return advantages


def targets(rewards: t.Tensor, terminal_value: float, gamma: float) -> t.Tensor:
    """Critic targets of one episode (Section 3.3.1): eta_t = r_t + gamma * eta_{t+1}.

    Rewards have shape (T,). The recursion starts at terminal_value = V_old(s_terminal),
    which is never zero (Section 3.3.2). Not equal to A_hat + V_old when lambda < 1.
    Returns shape (T,).
    """
    value_targets = t.zeros_like(rewards)
    running = terminal_value
    for i in reversed(range(len(rewards))):
        running = rewards[i] + gamma * running
        value_targets[i] = running
    return value_targets


def clipped_surrogate(
    new_log_probs: t.Tensor, old_log_probs: t.Tensor, advantages: t.Tensor, eps: float
) -> t.Tensor:
    """Clipped surrogate objective (Eq. 25), averaged over the minibatch; to be maximized.

    Inputs have shape (B,): log-probs of the stored actions under the current policy (with
    gradient) and under the behavior policy (stored, detached), and the stored advantages.
    The ratio is computed from log-probs for numerical stability. Returns a scalar tensor.
    """
    ratio = t.exp(new_log_probs - old_log_probs)
    return t.minimum(ratio * advantages, t.clip(ratio, 1 - eps, 1 + eps) * advantages).mean()


def value_loss(values: t.Tensor, value_targets: t.Tensor) -> t.Tensor:
    """Critic loss (Eq. 26): mean squared error between V_phi(s_t) and the targets eta_t.

    Inputs have shape (B,): current critic values (with gradient) and stored targets from
    targets(). Equal shapes are asserted to rule out silent (B, B) broadcasting.
    Returns a scalar tensor.
    """
    assert values.shape == value_targets.shape
    return ((values - value_targets) ** 2).mean()


def combined_loss(
    new_log_probs: t.Tensor,
    old_log_probs: t.Tensor,
    advantages: t.Tensor,
    eps: float,
    values: t.Tensor,
    value_targets: t.Tensor,
    e1: float,
) -> t.Tensor:
    """PPO loss to minimize (Eq. 27): -L_clip + e1 * L_value.

    Inputs as in clipped_surrogate and value_loss, all of shape (B,). The entropy term is
    omitted because e2 = 0 (Table 3). Returns a scalar tensor for loss.backward().
    """
    loss1 = clipped_surrogate(new_log_probs, old_log_probs, advantages, eps)
    loss2 = value_loss(values, value_targets)
    return -loss1 + e1 * loss2
