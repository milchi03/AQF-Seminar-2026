"""Cached experiment orchestration and offline accounting example; no learning algorithm."""

import argparse
import json
import platform
from collections.abc import Callable
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.io import code_version, read_manifest, run_path, write_dataset
from src.data.panel import MarketPanel, build_panel, load_cached_panel, training_prefix
from src.rl.baseline import EqualWeightPolicy
from src.rl.config import ExperimentConfig, ReturnConfig, TrainingConfig
from src.rl.evaluation.backtest import evaluate_policy, fixed_weight_backtest
from src.rl.evaluation.metrics import tracking_error
from src.rl.models.policy import EvaluationPolicy
from src.rl.simulation.environment import ReturnEnvironment

Trainer = Callable[[ReturnEnvironment, TrainingConfig], EvaluationPolicy]


def load_config(path: Path) -> ExperimentConfig:
    """Read a single JSON configuration; unknown dataclass fields raise."""
    values = json.loads(path.read_text())
    returns = ReturnConfig(**values.pop("returns", {}))
    return ExperimentConfig(**values, returns=returns)


def run_experiment(
    panel: MarketPanel,
    config: ExperimentConfig,
    run_id: str,
    *,
    trainer: Trainer | None = None,
    training: TrainingConfig | None = None,
    resume: bool = False,
) -> dict:
    """Evaluate baseline or student trainer, saving results through existing data I/O.

    Trainer gets only a copied training prefix, never the test portion. The PPO
    algorithm lives in training/train.py. Saved target weights are decision-date weights;
    the simulator maintains them by daily rebalancing.
    """
    if resume and trainer is None:
        raise ValueError("Resume requires a trainer")
    if resume and not (run_path(run_id) / "training" / "latest.npz").is_file():
        raise FileNotFoundError("No training checkpoint for this run ID")
    # a shutdown can leave a partial summary dir so the run must still be
    # recoverable from its checkpoint
    summary_complete = False
    if resume:
        try:
            summary_complete = read_manifest(f"rl_runs/{run_id}/summary") is not None
        except (OSError, ValueError):
            summary_complete = False
    if run_path(run_id).exists() and (not resume or summary_complete):
        raise FileExistsError(f"Run already exists: {run_id}")
    if panel.dates[0] != pd.Timestamp(config.training_start) or panel.dates[-1] != pd.Timestamp(
        config.evaluation_end
    ):
        raise ValueError("Panel coverage must match configured window")
    boundary = panel.dates.get_indexer([pd.Timestamp(config.training_end)])[0]
    if not config.returns.lookback_days < boundary < len(panel.dates) - 1:
        raise ValueError("Need lookback, a training interval and a subsequent test interval")
    if config.include_vix != (panel.vix is not None) or config.include_tbill != (
        panel.tbill_rate is not None
    ):
        raise ValueError("Panel feature layout does not match configuration")
    if panel.metadata.get("return_convention", config.return_convention) != config.return_convention:
        raise ValueError("Panel return convention does not match configuration")
    settings = TrainingConfig() if training is None else training
    policy = (
        EqualWeightPolicy(len(panel.permnos))
        if trainer is None
        else trainer(
            ReturnEnvironment(training_prefix(panel, boundary), config.returns),
            settings,
        )
    )
    ledger, weights = evaluate_policy(
        panel, policy, config.returns, start_index=int(boundary), end_index=len(panel.dates) - 1
    )
    summary = {
        "tracking_error": tracking_error(ledger.portfolio_return, ledger.index_return, config.returns.q),
        "portfolio_return": float(ledger.next_wealth_before.iloc[-1] / config.returns.initial_wealth - 1),
        "benchmark_return": float(panel.index_level[-1] / panel.index_level[boundary] - 1),
        "total_cost_usd": float(ledger.cost.sum()),
        "max_residual_usd": float(ledger.solver_residual.abs().max()),
        "n_assets": len(panel.permnos),
        "n_intervals": len(ledger),
    }
    provenance = {}
    for dataset in panel.metadata.get("inputs", []):
        layer, name = dataset.split("/", 1)
        provenance[dataset] = read_manifest(name, layer)
    metadata = {
        "config": asdict(config),
        "training_config": asdict(settings) if trainer else None,
        "policy": "equal_weight" if trainer is None else "student_trained",
        "development": config.development,
        "permnos": panel.permnos.tolist(),
        "state_shape": list(ReturnEnvironment(panel, config.returns).observation().shape),
        "state_columns": ["index_return"]
        + (["vix"] if panel.vix is not None else [])
        + (["tbill_rate"] if panel.tbill_rate is not None else [])
        + [f"stock_return_{p}" for p in panel.permnos]
        + [f"volume_{p}" for p in panel.permnos],
        "runtime": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__},
        "panel": panel.metadata,
        "input_manifests": provenance,
        "code_version": code_version(),
    }
    write_dataset(
        ledger,
        f"rl_runs/{run_id}/ledger",
        "processed",
        {**metadata, "units": {"wealth": "USD", "cost": "USD", "returns": "decimal simple returns"}},
    )
    write_dataset(
        weights, f"rl_runs/{run_id}/weights", "processed", {**metadata, "units": {"weight": "fraction"}}
    )
    write_dataset(pd.DataFrame([summary]), f"rl_runs/{run_id}/summary", "processed", metadata)
    return summary


def main() -> None:
    """Run cached evaluation when configured; otherwise show synthetic accounting."""
    parser = argparse.ArgumentParser(description="Offline accounting example or cached-window evaluation.")
    parser.add_argument("--config", type=Path, help="JSON experiment config; omitted runs synthetic example")
    parser.add_argument("--run-id", default="development")
    parser.add_argument("--mode", choices=["baseline", "train"], default="baseline")
    parser.add_argument(
        "--iterations", type=int, default=1, help="Training iterations; default is a smoke run"
    )
    parser.add_argument("--episodes", type=int, default=400, help="Total episodes per iteration")
    parser.add_argument("--workers", type=int, default=0, help="Environment worker processes")
    parser.add_argument("--minibatch-size", type=int, default=64)
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=100,
        help="Save every N completed iterations and at training completion",
    )
    parser.add_argument("--resume", action="store_true", help="Resume this run ID toward --iterations total")
    parser.add_argument(
        "--no-progress", action="store_true", help="Hide live progress; training diagnostics are still saved"
    )
    args = parser.parse_args()
    if args.mode == "train" and not args.config:
        parser.error("Training requires a cached-window --config")
    if args.resume and args.mode != "train":
        parser.error("--resume requires --mode train")
    if args.checkpoint_every < 1:
        parser.error("--checkpoint-every must be positive")
    if args.iterations < 1 or args.episodes < 1 or args.workers < 0 or args.minibatch_size < 1:
        parser.error("Require positive iterations/episodes and nonnegative workers")
    if args.config:
        config = load_config(args.config)
        panel = load_cached_panel(
            config.training_start,
            config.training_end,
            config.evaluation_end,
            settle_distributions=config.settle_distributions,
            carry_missing_prices=config.carry_missing_prices,
            hold_parent_splitoffs=config.hold_parent_splitoffs,
            carry_market_features=config.carry_market_features,
            return_convention=config.return_convention,
            include_vix=config.include_vix,
            include_tbill=config.include_tbill,
        )
        print("Development evaluation" if config.development else f"Configured {args.mode} evaluation")
        trainer, settings = None, None
        if args.mode == "train":
            from src.rl.training.train import train

            trainer = partial(
                train,
                checkpoint_run_id=args.run_id,
                checkpoint_every=args.checkpoint_every,
                resume=args.resume,
                checkpoint_context=asdict(config),
                progress=not args.no_progress,
                log_diagnostics=True,
            )
            settings = TrainingConfig(
                iterations=args.iterations,
                episodes=args.episodes,
                workers=args.workers,
                minibatch_size=args.minibatch_size,
            )
        print(
            json.dumps(
                run_experiment(
                    panel, config, args.run_id, trainer=trainer, training=settings, resume=args.resume
                ),
                indent=2,
            )
        )
        print(f"Saved under {run_path(args.run_id)}")
        return
    config = ReturnConfig()
    dates = pd.DatetimeIndex(["2020-01-02", "2020-01-03", "2020-01-06"])
    stocks = pd.DataFrame(
        {
            "date": np.repeat(dates, 2),
            "permno": [1, 2] * 3,
            "price": [100, 200, 102, 198, 51, 198],
            "volume": [10000] * 6,
            "split_multiplier": [1, 1, 1, 1, 2, 1],
            "cash_dividend": [0] * 6,
        }
    )
    market = pd.DataFrame({"date": dates, "index_level": [100, 100.5, 100.5]})
    panel = build_panel(stocks, market, dates, [1, 2])
    trajectory = fixed_weight_backtest(panel, [0.5, 0.5], config.initial_wealth)
    error = tracking_error(trajectory.portfolio_return, trajectory.index_return, config.q)
    print("Synthetic two-stock trajectory; no WRDS access, files or training.")
    print(trajectory.to_string(index=False))
    print(f"Equation 1 tracking error: {error:.8f}")
    print(f"Equation 21 illustrative period reward: {-config.reward_scale * error:.8f}")


if __name__ == "__main__":
    main()
