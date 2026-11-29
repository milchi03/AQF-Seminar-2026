"""Return-tracking actor and critic; Peng et al. (v2), Section 3.2.2."""

import torch
from torch import Tensor, nn


def _mlp(input_dim: int, output_dim: int, depth: int, width: int) -> nn.Sequential:
    """Batch normalization before each hidden layer (see refresh_batch_norm); tanh hidden, linear output."""
    layers: list[nn.Module] = []
    for _ in range(depth):
        layers.extend([nn.BatchNorm1d(input_dim, momentum=1.0), nn.Linear(input_dim, width), nn.Tanh()])
        input_dim = width
    layers.append(nn.Linear(input_dim, output_dim))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    """Separate mean/scale FNNs (8 x 128) and critic (6 x 128).

    Inputs: market (B,L,F_m), stocks (B,N,L,2), history_mask (B,N,L),
    asset_mask (B,N). Stock channels are return, volume; market columns are
    index return, optional VIX, T-bill. Keep a consistent stock-slot mapping.
    Team extension: masks zero unavailable histories and inactive asset slots.

    Outputs: mean (B,N), positive scale (B,N), value (B,).
    Batch-norm statistics are set by refresh_batch_norm;
    keep the model in eval() otherwise.
    """

    def __init__(
        self,
        n_assets: int,
        market_features: int = 3,
        lookback: int = 252,
        hidden_width: int = 128,
        actor_depth: int = 8,
        critic_depth: int = 6,
    ) -> None:
        super().__init__()
        if any(
            not isinstance(v, int) or v < 1
            for v in (n_assets, lookback, hidden_width, actor_depth, critic_depth)
        ):
            raise ValueError("Asset count, lookback, widths and depths must be positive integers")
        if not isinstance(market_features, int) or market_features not in (2, 3):
            raise ValueError("Use index return/T-bill, with optional VIX")
        self.n_assets, self.market_features, self.lookback = n_assets, market_features, lookback
        features = market_features + 2 * n_assets
        self.register_buffer("feature_mean", torch.zeros(features))
        self.register_buffer("feature_scale", torch.ones(features))
        input_dim = lookback * features
        # separate nets for mean scale and value like peng
        self.mean_net = _mlp(input_dim, n_assets, actor_depth, hidden_width)
        self.log_scale_net = _mlp(input_dim, n_assets, actor_depth, hidden_width)
        self.value_net = _mlp(input_dim, 1, critic_depth, hidden_width)

    @torch.no_grad()
    def fit_normalization(self, rows: Tensor) -> None:
        """Freeze per-feature mean/std from training-prefix daily rows only.

        Stored as model buffers so evaluation and checkpoints use identical scaling.
        Constant features use scale one. No test observations may be supplied.
        """
        rows = torch.as_tensor(rows, dtype=torch.float64, device=self.feature_mean.device)
        if rows.ndim != 2 or rows.shape[1] != self.feature_mean.numel() or len(rows) < 2:
            raise ValueError("Normalization needs at least two matching training rows")
        if not torch.isfinite(rows).all():
            raise ValueError("Normalization rows must be finite")
        scale = rows.std(dim=0, correction=0)
        self.feature_mean.copy_(rows.mean(dim=0))
        self.feature_scale.copy_(torch.where(scale > 1e-8, scale, torch.ones_like(scale)))

    @torch.no_grad()
    def refresh_batch_norm(
        self, market: Tensor, stocks: Tensor, history_mask: Tensor, asset_mask: Tensor
    ) -> None:
        """Set every BN layer's running mean and variance to those of its inputs over the given states.

        One train-mode pass (momentum 1 overwrites running_mean/var), then eval mode,
        so the statistics stay fixed until the next refresh.
        """
        self.train()
        self(market, stocks, history_mask, asset_mask)
        self.eval()

    def _flatten(
        self,
        market: Tensor,
        stocks: Tensor,
        history_mask: Tensor,
        asset_mask: Tensor,
    ) -> Tensor:
        """Validate and standardize rows in the common actor/critic input order."""
        if market.ndim != 3 or stocks.ndim != 4:
            raise ValueError("Expected market (B,L,F_m) and stocks (B,N,L,2)")
        batch = market.shape[0]
        if batch < 1 or market.shape[1:] != (self.lookback, self.market_features):
            raise ValueError("Market shape does not match model configuration")
        if stocks.shape != (batch, self.n_assets, self.lookback, 2):
            raise ValueError("Stock shape does not match model configuration")
        if history_mask.shape != stocks.shape[:-1] or asset_mask.shape != (batch, self.n_assets):
            raise ValueError("Mask shapes must match stock batch, assets and history")
        if history_mask.dtype != torch.bool or asset_mask.dtype != torch.bool:
            raise ValueError("Masks must be boolean")
        if not asset_mask.any(dim=1).all():
            raise ValueError("Each state needs at least one active asset")
        if not market.is_floating_point() or not stocks.is_floating_point():
            raise ValueError("Market and stock inputs must be floating point")
        # masked entries carry no info even if stored as nan
        valid = history_mask & asset_mask.unsqueeze(-1)
        stocks = torch.where(valid.unsqueeze(-1), stocks, torch.zeros_like(stocks))
        if not torch.isfinite(market).all() or not torch.isfinite(stocks).all():
            raise ValueError("Model inputs must be finite; resolve missing data before inference")
        if self.training and batch < 2:
            raise ValueError("Batch normalization needs batch >= 2 in training; use eval() for inference")
        # per date market then n returns then n volumes then flatten
        rows = torch.cat([market, stocks[..., 0].transpose(1, 2), stocks[..., 1].transpose(1, 2)], dim=-1)
        rows = (rows - self.feature_mean) / self.feature_scale
        # re zero padding after centering so missing stocks stay neutral
        stock_valid = torch.cat([valid.transpose(1, 2)] * 2, dim=-1)
        rows = torch.cat(
            [
                rows[..., : self.market_features],
                rows[..., self.market_features :].masked_fill(~stock_valid, 0.0),
            ],
            dim=-1,
        )
        return rows.flatten(start_dim=1)

    def value(self, market: Tensor, stocks: Tensor, history_mask: Tensor, asset_mask: Tensor) -> Tensor:
        """Critic-only evaluation for terminal bootstrapping, with shared preprocessing."""
        value = self.value_net(self._flatten(market, stocks, history_mask, asset_mask)).squeeze(-1)
        if not torch.isfinite(value).all():
            raise FloatingPointError("Nonfinite critic output")
        return value

    def forward(
        self, market: Tensor, stocks: Tensor, history_mask: Tensor, asset_mask: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return Gaussian mean/scale and critic value from the same normalized state."""
        flat = self._flatten(market, stocks, history_mask, asset_mask)
        mean = self.mean_net(flat)
        # clip log scale for stability bc peng only uses exp
        scale = self.log_scale_net(flat).clamp(-5.0, 2.0).exp()
        value = self.value_net(flat).squeeze(-1)
        if not all(torch.isfinite(x).all() for x in (mean, scale, value)) or (scale <= 0).any():
            raise FloatingPointError(
                "Nonfinite network output or nonpositive scale; inspect inputs/parameters"
            )
        # neutral params for inactive slots and policy must mask likelihoods and softmax too
        return mean.masked_fill(~asset_mask, 0.0), scale.masked_fill(~asset_mask, 1.0), value
