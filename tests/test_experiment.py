from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.data.io import read_checkpoint, read_dataset, read_manifest, write_checkpoint
from src.data.panel import build_panel, training_prefix
from src.rl.baseline import EqualWeightPolicy
from src.rl.config import ExperimentConfig, ReturnConfig
from src.rl.evaluation.backtest import evaluate_policy, fixed_weight_backtest
from src.rl.experiment import run_experiment


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setenv("AQF_DATA_DIR", str(tmp_path))
    dates = pd.bdate_range("2020-01-02", periods=10)
    stocks = pd.DataFrame(
        {
            "date": dates,
            "permno": 1,
            "price": np.arange(10) + 100.0,
            "volume": 100.0,
            "split_multiplier": 1.0,
            "cash_dividend": 0.0,
        }
    )
    market = pd.DataFrame({"date": dates, "index_level": 100.0, "vix": 20.0, "tbill_rate": 0.0001})
    panel = build_panel(stocks, market, dates, [1])
    config = ExperimentConfig(
        str(dates[0].date()),
        str(dates[5].date()),
        str(dates[-1].date()),
        returns=ReturnConfig(lookback_days=2, period_days=3, initial_wealth=1000),
        development=True,
    )
    return panel, config


def test_evaluation_equals_fixed_baseline_and_decides_only_each_period(setup):
    panel, config = setup

    class SpyPolicy(EqualWeightPolicy):
        def __init__(self):
            super().__init__(1)
            self.states = []

        def deterministic_weights(self, state):
            self.states.append(state.copy())
            return super().deterministic_weights(state)

    policy = SpyPolicy()
    ledger, weights = evaluate_policy(panel, policy, config.returns, start_index=5, end_index=9)
    assert len(policy.states) == 2  # three intervals then a partial one
    assert weights.date.tolist() == [panel.dates[5], panel.dates[8]]
    np.testing.assert_allclose(policy.states[0][:, 3], panel.stock_returns[3:5, 0])
    sliced = replace(
        panel,
        dates=panel.dates[5:],
        prices=panel.prices[5:],
        volumes=panel.volumes[5:],
        split_multipliers=panel.split_multipliers[5:],
        cash_dividends=panel.cash_dividends[5:],
        stock_returns=panel.stock_returns[5:],
        index_level=panel.index_level[5:],
        index_returns=panel.index_returns[5:],
    )
    pd.testing.assert_frame_equal(ledger, fixed_weight_backtest(sliced, [1], 1000))


def test_runner_physically_excludes_test_data_from_trainer(setup):
    panel, config = setup

    def trainer(env, settings):
        assert env.panel.dates[-1] == pd.Timestamp(config.training_end)
        assert env.end == 5
        assert len(env.panel.stock_returns) == 5
        env.panel.prices[:] = 1  # training copy shouldnt mutate eval data
        return EqualWeightPolicy(1)

    summary = run_experiment(panel, config, "test_run", trainer=trainer)
    assert summary["n_intervals"] == 4
    assert panel.prices[0, 0] == 100
    assert len(read_dataset("rl_runs/test_run/ledger")) == 4
    assert read_manifest("rl_runs/test_run/summary")["config"]["development"]
    with pytest.raises(FileExistsError):
        run_experiment(panel, config, "test_run")


def test_checkpoint_roundtrip_and_context_validation(setup):
    metadata = {"permnos": [1], "state_shape": [2, 5], "seed": 0}
    model = {"layer.weight": np.array([[1.0, 2.0]])}
    optimizer = {"momentum": np.array([0.3])}
    write_checkpoint("checkpoint_test", model, metadata, optimizer)
    restored, restored_optimizer, context = read_checkpoint("checkpoint_test", expected={"permnos": [1]})
    np.testing.assert_array_equal(restored["layer.weight"], model["layer.weight"])
    np.testing.assert_array_equal(restored_optimizer["momentum"], optimizer["momentum"])
    assert context == metadata
    with pytest.raises(ValueError, match="permnos"):
        read_checkpoint("checkpoint_test", expected={"permnos": [2]})
    with pytest.raises(FileExistsError):
        write_checkpoint("checkpoint_test", model, metadata)
    with pytest.raises(ValueError):
        write_checkpoint("../bad", model, metadata)


def test_training_prefix_and_configuration_validation(setup):
    panel, config = setup
    prefix = training_prefix(panel, 5)
    assert len(prefix.dates) == 6 and len(prefix.stock_returns) == 5
    with pytest.raises(ValueError):
        replace(config, training_end=config.evaluation_end)
    with pytest.raises(ValueError):
        ReturnConfig(period_days=0)


def test_resume_after_evaluation_failure(setup, monkeypatch):
    from functools import partial

    from src.rl import experiment
    from src.rl.config import TrainingConfig
    from src.rl.training.train import train

    panel, config = setup
    settings = TrainingConfig(iterations=1, episodes=4, minibatch_size=2)
    trainer = partial(train, checkpoint_run_id="recover", checkpoint_every=1)
    original = experiment.evaluate_policy

    def fail(*args, **kwargs):
        raise RuntimeError("evaluation interrupted")

    monkeypatch.setattr(experiment, "evaluate_policy", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        run_experiment(panel, config, "recover", trainer=trainer, training=settings)
    monkeypatch.setattr(experiment, "evaluate_policy", original)
    trainer = partial(train, checkpoint_run_id="recover", resume=True)
    result = run_experiment(panel, config, "recover", trainer=trainer, training=settings, resume=True)
    assert result["n_intervals"] == 4
    with pytest.raises(FileExistsError):
        run_experiment(panel, config, "recover", trainer=trainer, training=settings, resume=True)


@pytest.mark.parametrize("partial_manifest", [False, True])
def test_resume_after_interrupted_summary_write(setup, monkeypatch, partial_manifest):
    from functools import partial

    from src.data.io import run_path
    from src.rl import experiment
    from src.rl.config import TrainingConfig
    from src.rl.training.train import train

    panel, config = setup
    settings = TrainingConfig(iterations=1, episodes=4, minibatch_size=2)
    original = experiment.write_dataset

    def fail_summary(df, name, *args, **kwargs):
        if name.endswith("/summary"):
            directory = run_path("partial_summary") / "summary"
            directory.mkdir(parents=True)
            if partial_manifest:
                (directory / "_manifest.json").write_text("{")
            raise OSError("interrupted summary write")
        return original(df, name, *args, **kwargs)

    monkeypatch.setattr(experiment, "write_dataset", fail_summary)
    with pytest.raises(OSError, match="interrupted"):
        run_experiment(
            panel,
            config,
            "partial_summary",
            trainer=partial(train, checkpoint_run_id="partial_summary"),
            training=settings,
        )
    monkeypatch.setattr(experiment, "write_dataset", original)
    result = run_experiment(
        panel,
        config,
        "partial_summary",
        trainer=partial(train, checkpoint_run_id="partial_summary", resume=True),
        training=settings,
        resume=True,
    )
    assert result["n_intervals"] == 4


@pytest.mark.parametrize(
    "arguments",
    [
        ["--mode", "train"],
        ["--resume"],
        ["--checkpoint-every", "0"],
        ["--workers", "-1"],
    ],
)
def test_checkpoint_cli_rejects_invalid_arguments(monkeypatch, arguments):
    import sys

    from src.rl.experiment import main

    monkeypatch.setattr(sys, "argv", ["experiment", *arguments])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
