"""Initial S&P 500 return-tracking settings; Peng et al., Table 3 and Section 4.2."""

import math
from dataclasses import dataclass, field
from datetime import date


@dataclass(frozen=True)
class ReturnConfig:
    """Paper defaults; wealth is USD and periods/lookbacks are trading days."""

    initial_wealth: float = 2e10
    period_days: int = 126
    lookback_days: int = 252
    q: float = 2.0
    reward_scale: float = 1000.0
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    learning_rate: float = 1e-5
    action_bound: float = 1.0
    impact_cost: bool = False
    impact_coefficient: float = 1.0
    impact_window: int = 20  # our choice not from peng
    seed: int = 0  # our choice bc peng gives no seed

    def __post_init__(self) -> None:
        if not isinstance(self.impact_cost, bool):
            raise TypeError("impact_cost must be True or False")
        if not isinstance(self.impact_window, int) or self.impact_window < 2:
            raise ValueError("Impact window must be at least two trading days")
        if not math.isfinite(self.impact_coefficient) or self.impact_coefficient < 0:
            raise ValueError("Impact coefficient must be finite and nonnegative")
        if self.impact_cost and self.lookback_days < self.impact_window + 1:
            raise ValueError("Impact requires lookback_days >= impact_window + 1")
        if any(not isinstance(v, int) or v < 1 for v in (self.period_days, self.lookback_days)):
            raise ValueError("Period/lookback must be positive integer trading-day counts")
        if any(
            not math.isfinite(v) or v <= 0
            for v in (self.initial_wealth, self.q, self.reward_scale, self.learning_rate, self.action_bound)
        ):
            raise ValueError("Wealth, q, reward scale, learning rate and bound must be positive and finite")
        if not 0 < self.gamma < 1 or not 0 <= self.gae_lambda <= 1 or not 0 < self.clip_epsilon < 1:
            raise ValueError("Invalid discount, GAE lambda or clipping parameter")


@dataclass(frozen=True)
class TrainingConfig:
    """Table 3 training settings; episodes is the total collection budget."""

    iterations: int = 200_000
    episodes: int = 400  # total episodes per iteration and workers dont change it
    minibatch_size: int = 64
    value_loss_weight: float = 0.5
    early_start_probability: float = 0.25
    batch_norm_states: int = 512
    workers: int = 0  # zero means in process


@dataclass(frozen=True)
class ExperimentConfig:
    """One cached train/test window; test starts at the shared training endpoint."""

    training_start: str
    training_end: str
    evaluation_end: str
    returns: ReturnConfig = field(default_factory=ReturnConfig)
    include_vix: bool = True
    include_tbill: bool = True
    settle_distributions: bool = False
    carry_missing_prices: bool = False
    hold_parent_splitoffs: bool = False
    carry_market_features: bool = False
    return_convention: str = "price"
    development: bool = False

    def __post_init__(self) -> None:
        start, end, last = map(
            date.fromisoformat, (self.training_start, self.training_end, self.evaluation_end)
        )
        if not start < end < last:
            raise ValueError("Require training_start < training_end < evaluation_end")
        if self.return_convention != "price":
            raise ValueError("Only validated price-return accounting is currently supported")


@dataclass(frozen=True)
class MMConfig:
    """Peng Table 3 defaults; smoothing continuation follows sparseIndexTracking."""

    sparsity: float = 1e-20
    weight_cap: float = 0.5
    threshold: float = 1e-9
    tolerance: float = 1e-8
    max_iterations: int = 10_000
