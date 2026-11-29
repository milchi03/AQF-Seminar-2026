"""Return policy; Peng v2 Equation 28 and Sections 3.2.2/3.3.3.

Equation 28 clips Gaussian draws, creating tail probability masses at +/-b.
Likelihoods below use those masses, not a Gaussian density at the boundaries.
Dynamic-universe masks are the team's extension; inactive slots carry no weight.
"""

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch
from numpy.typing import ArrayLike, NDArray
from torch import Tensor, nn

from src.rl.models.networks import ActorCritic


class EvaluationPolicy(Protocol):
    """Single-state evaluation interface used by the existing backtest."""

    def deterministic_weights(self, state: NDArray[np.float64]) -> ArrayLike: ...


def _check_mask(values: Tensor, asset_mask: Tensor) -> None:
    if values.ndim != 2 or values.shape != asset_mask.shape or asset_mask.dtype != torch.bool:
        raise ValueError("Expected values (B,N) and matching boolean asset_mask")
    if not asset_mask.any(dim=1).all():
        raise ValueError("Each state needs at least one active asset")


def _check_parameters(mean: Tensor, scale: Tensor, asset_mask: Tensor, bound: float) -> None:
    _check_mask(mean, asset_mask)
    if not math.isfinite(bound) or bound <= 0 or scale.shape != mean.shape:
        raise ValueError("Positive finite bound and matching mean/scale shapes required")
    if not torch.isfinite(mean[asset_mask]).all() or not torch.isfinite(scale[asset_mask]).all():
        raise ValueError("Active Gaussian parameters must be finite")
    if (scale[asset_mask] <= 0).any():
        raise ValueError("Active scales must be positive")


def sample_action(mean: Tensor, scale: Tensor, asset_mask: Tensor, bound: float = 1.0) -> Tensor:
    """Equation 28: a = clip(mu + sigma*z, -b, b); inactive actions are zero."""
    _check_parameters(mean, scale, asset_mask, bound)
    mean = mean.masked_fill(~asset_mask, 0.0)
    scale = scale.masked_fill(~asset_mask, 1.0)
    return (mean + scale * torch.randn_like(mean)).clamp(-bound, bound).masked_fill(~asset_mask, 0.0)


def action_log_prob(
    action: Tensor,
    mean: Tensor,
    scale: Tensor,
    asset_mask: Tensor,
    bound: float = 1.0,
) -> Tensor:
    """Joint log likelihood (B,); sum only over active independent actions.

    Interior: Gaussian density. Lower/upper bounds: Phi((-b-mu)/sigma) and
    Phi((mu-b)/sigma). Use the same saved mask for old/new PPO likelihoods.
    """
    _check_parameters(mean, scale, asset_mask, bound)
    if action.shape != mean.shape:
        raise ValueError("Action shape must match Gaussian parameters")
    active = action[asset_mask]
    if not torch.isfinite(active).all() or (active.abs() > bound).any():
        raise ValueError("Active actions must be finite and inside [-b,b]")
    lower = asset_mask & (action == -bound)
    upper = asset_mask & (action == bound)
    inside = asset_mask & ~lower & ~upper
    terms = torch.zeros_like(mean)
    # point masses at the bounds and log ndtr bc gaussian tails underflow
    terms[lower] = torch.special.log_ndtr((-bound - mean[lower]) / scale[lower])
    terms[upper] = torch.special.log_ndtr((mean[upper] - bound) / scale[upper])
    z = (action[inside] - mean[inside]) / scale[inside]
    terms[inside] = -0.5 * z.square() - scale[inside].log() - 0.5 * math.log(2 * math.pi)
    log_prob = terms.sum(dim=-1)
    if not torch.isfinite(log_prob).all():
        raise FloatingPointError("Nonfinite action likelihood; inspect Gaussian scales/means")
    return log_prob


def portfolio_weights(action: Tensor, asset_mask: Tensor) -> Tensor:
    """Section 3.2.2: softmax over active slots; float64 for share accounting."""
    _check_mask(action, asset_mask)
    if not torch.isfinite(action[asset_mask]).all():
        raise ValueError("Active actions must be finite")
    return action.double().masked_fill(~asset_mask, -torch.inf).softmax(dim=-1)


def state_to_tensors(
    state: ArrayLike,
    model: ActorCritic,
    *,
    history_mask: Tensor | None = None,
    asset_mask: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Convert legacy state (L,F_m+2N) or batches to the four-tensor model input.

    Feature order: market, all returns, all volumes. Omitted masks mean complete
    history/all active, appropriate only for the existing fixed-universe path.
    Dynamic states must supply their real masks; membership is never inferred.
    """
    parameter = next(model.parameters())
    states = torch.as_tensor(state, dtype=parameter.dtype, device=parameter.device)
    if states.ndim == 2:
        states = states.unsqueeze(0)
    n, f = model.n_assets, model.market_features
    if states.ndim != 3 or states.shape[1:] != (model.lookback, f + 2 * n):
        raise ValueError("State shape does not match model lookback and feature/asset layout")
    market = states[..., :f]
    stocks = torch.stack([states[..., f : f + n], states[..., f + n :]], dim=-1).transpose(1, 2)
    if history_mask is None:
        history_mask = torch.ones(stocks.shape[:-1], dtype=torch.bool, device=parameter.device)
    if asset_mask is None:
        asset_mask = torch.ones((states.shape[0], n), dtype=torch.bool, device=parameter.device)
    return market, stocks, history_mask.to(parameter.device), asset_mask.to(parameter.device)


@dataclass(frozen=True)
class PolicySample:
    """Batched clipped actions, float64 weights, joint log likelihoods and critic values."""

    actions: Tensor
    weights: Tensor
    log_prob: Tensor
    values: Tensor


class GaussianPolicy(nn.Module):
    """Thin model wrapper; caller owns training modes, gradient context and RNG seeds.

    sample/evaluate_actions use four tensors and preserve the chosen BN mode.
    deterministic methods use eval/no_grad temporarily and restore that mode.
    """

    def __init__(self, model: ActorCritic, bound: float = 1.0) -> None:
        super().__init__()
        if not math.isfinite(bound) or bound <= 0:
            raise ValueError("Action bound must be finite and positive")
        self.model, self.bound = model, bound

    def sample(
        self, market: Tensor, stocks: Tensor, history_mask: Tensor, asset_mask: Tensor
    ) -> PolicySample:
        """Equation 28 sampling; action draws are detached as PPO observations."""
        mean, scale, values = self.model(market, stocks, history_mask, asset_mask)
        actions = sample_action(mean, scale, asset_mask, self.bound).detach()
        return PolicySample(
            actions,
            portfolio_weights(actions, asset_mask),
            action_log_prob(actions, mean, scale, asset_mask, self.bound),
            values,
        )

    def evaluate_actions(
        self,
        market: Tensor,
        stocks: Tensor,
        history_mask: Tensor,
        asset_mask: Tensor,
        actions: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Recompute likelihoods and values for stored actions; gradients remain enabled."""
        mean, scale, values = self.model(market, stocks, history_mask, asset_mask)
        return action_log_prob(actions.detach(), mean, scale, asset_mask, self.bound), values

    def deterministic(
        self,
        market: Tensor,
        stocks: Tensor,
        history_mask: Tensor,
        asset_mask: Tensor,
    ) -> Tensor:
        """Section 3.3.3: weights from clipped means, with frozen BN statistics."""
        modes = [(module, module.training) for module in self.modules()]
        try:
            self.eval()
            with torch.no_grad():
                mean, _, _ = self.model(market, stocks, history_mask, asset_mask)
                return portfolio_weights(mean.clamp(-self.bound, self.bound), asset_mask)
        finally:
            for module, mode in modes:
                module.training = mode

    def deterministic_weights(self, state: NDArray[np.float64]) -> NDArray[np.float64]:
        """Existing backtest adapter: one complete, unmasked legacy state -> N weights."""
        if np.ndim(state) != 2:
            raise ValueError("Legacy evaluation accepts a single (L,F) state")
        return self.deterministic(*state_to_tensors(state, self.model))[0].cpu().numpy()
