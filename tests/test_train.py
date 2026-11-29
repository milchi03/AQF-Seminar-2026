import math
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch

from src.data.panel import build_panel
from src.rl.config import ReturnConfig, TrainingConfig
from src.rl.models.networks import ActorCritic
from src.rl.simulation.environment import ReturnEnvironment
from src.rl.training import ppo
from src.rl.training.train import train

SMALL = TrainingConfig(iterations=3, episodes=4, minibatch_size=8)


@pytest.fixture
def env():
    """Three stocks over 40 days, 5-day lookback, 3-day periods, T-bill but no VIX."""
    rng = np.random.default_rng(0)
    n, days = 3, 40
    dates = pd.bdate_range("2020-01-02", periods=days)
    prices = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (days, n)), axis=0))
    stocks = pd.DataFrame(
        {
            "date": np.repeat(dates, n),
            "permno": np.tile(np.arange(1, n + 1), days),
            "price": prices.ravel(),
            "volume": 1.0,
            "split_multiplier": 1.0,
            "cash_dividend": 0.0,
        }
    )
    market = pd.DataFrame({"date": dates, "index_level": prices.mean(axis=1), "tbill_rate": 0.0001})
    panel = build_panel(stocks, market, dates, list(range(1, n + 1)))
    return ReturnEnvironment(panel, ReturnConfig(lookback_days=5, period_days=3, initial_wealth=1e6))


def initial_parameters(env):
    """The network train() starts from: same seed, same construction."""
    torch.manual_seed(env.config.seed)
    return list(ActorCritic(n_assets=3, market_features=2, lookback=5).parameters())


def test_parameters_change_and_losses_are_finite(env):
    history = []
    policy = train(env, SMALL, history)
    changed = [not torch.equal(a, b) for a, b in zip(initial_parameters(env), policy.model.parameters())]
    assert all(changed)
    assert len(history) == SMALL.iterations
    updated = [h for h in history if h["n_updates"] > 0]
    assert updated and all(math.isfinite(h["loss"]) for h in updated)


def test_training_is_reproducible(env):
    first, second = train(env, SMALL), train(env, SMALL)
    assert all(torch.equal(a, b) for a, b in zip(first.parameters(), second.parameters()))


def test_ratio_is_one_before_first_update_of_every_iteration(env, monkeypatch):
    calls = []
    original = ppo.combined_loss

    def record(new_log_probs, old_log_probs, *args):
        calls.append((new_log_probs.detach().clone(), old_log_probs.clone()))
        return original(new_log_probs, old_log_probs, *args)

    monkeypatch.setattr(ppo, "combined_loss", record)
    history = []
    train(env, TrainingConfig(iterations=2, episodes=4, minibatch_size=4), history)
    assert all(h["n_updates"] > 0 for h in history)
    for first in (0, history[0]["n_updates"]):
        new, old = calls[first]
        torch.testing.assert_close(new, old)  # frozen bn stats so new policy equals old at old params


def test_no_update_when_buffer_is_smaller_than_minibatch(env):
    history = []
    policy = train(env, TrainingConfig(iterations=1, episodes=2, minibatch_size=10_000), history)
    assert history[0]["n_updates"] == 0 and math.isnan(history[0]["loss"])
    assert all(torch.equal(a, b) for a, b in zip(initial_parameters(env), policy.model.parameters()))


def test_trained_policy_gives_valid_weights(env):
    weights = train(env, SMALL).deterministic_weights(env.reset())
    assert weights.shape == (3,) and weights.dtype == np.float64
    assert (weights >= 0).all() and weights.sum() == pytest.approx(1.0, abs=1e-12)


def test_workers_do_not_change_results(env):
    sequential = train(env, SMALL)
    parallel = train(env, replace(SMALL, workers=2))
    assert all(torch.equal(a, b) for a, b in zip(sequential.parameters(), parallel.parameters()))


def test_normalization_uses_training_prefix_and_stays_frozen(env):
    from src.data.panel import training_prefix

    panel = replace(env.panel, volumes=env.panel.volumes.copy())
    panel.volumes[21:] = 1e9  # held out obs shouldnt affect fitted scaling
    training_env = ReturnEnvironment(training_prefix(panel, 20), env.config)
    policy = train(training_env, TrainingConfig(iterations=1, episodes=4, minibatch_size=8))
    expected = torch.as_tensor(training_env.feature_rows().mean(axis=0), dtype=torch.float32)
    torch.testing.assert_close(policy.model.feature_mean, expected)
    # log transform before fitting and never fit on hold out data
    expected_volume = np.log1p(panel.volumes[1:21])
    torch.testing.assert_close(
        policy.model.feature_mean[-3:], torch.tensor(expected_volume.mean(axis=0), dtype=torch.float32)
    )
    scale = training_env.feature_rows().std(axis=0)
    scale[scale <= 1e-8] = 1.0
    torch.testing.assert_close(policy.model.feature_scale, torch.tensor(scale, dtype=torch.float32))
    before = {k: v.clone() for k, v in policy.model.named_buffers()}
    policy.deterministic_weights(ReturnEnvironment(panel, env.config).reset(30))
    for key, value in policy.model.named_buffers():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)


def test_kl_stop_skips_update_when_policy_has_already_drifted(env, monkeypatch):
    from src.rl.models.policy import GaussianPolicy

    original = GaussianPolicy.evaluate_actions
    calls = 0

    def drift_after_first_update(self, *args):
        nonlocal calls
        log_probs, values = original(self, *args)
        calls += 1
        # rollouts use sample so fake a big drift only at the second update check
        return log_probs - (10.0 if calls > 1 else 0.0), values

    monkeypatch.setattr(GaussianPolicy, "evaluate_actions", drift_after_first_update)
    history = []
    train(env, TrainingConfig(iterations=1, episodes=4, minibatch_size=4), history)
    assert history[0]["n_transitions"] // 4 > 1
    assert calls == 2 and history[0]["n_updates"] == 1


def test_checkpoint_resume_matches_uninterrupted(env, tmp_path, monkeypatch):
    monkeypatch.setenv("AQF_DATA_DIR", str(tmp_path))
    settings = replace(SMALL, minibatch_size=4)
    full_history = []
    full = train(env, settings, full_history)
    train(env, replace(settings, iterations=1), checkpoint_run_id="resume_test", checkpoint_every=1)
    resumed_history = []
    resumed = train(env, settings, resumed_history, checkpoint_run_id="resume_test", resume=True)
    assert resumed_history == full_history[1:]
    assert all(torch.equal(v, resumed.state_dict()[k]) for k, v in full.state_dict().items())
    from src.data.io import read_training_checkpoint

    _, metadata = read_training_checkpoint("resume_test")
    assert metadata["completed"] == SMALL.iterations


def test_checkpoint_rejects_changes_and_accidental_overwrite(env, tmp_path, monkeypatch):
    monkeypatch.setenv("AQF_DATA_DIR", str(tmp_path))
    train(env, replace(SMALL, iterations=1), checkpoint_run_id="resume_test")
    with pytest.raises(FileExistsError):
        train(env, SMALL, checkpoint_run_id="resume_test")
    with pytest.raises(ValueError, match="incompatible"):
        train(env, replace(SMALL, episodes=5), checkpoint_run_id="resume_test", resume=True)
    changed = ReturnEnvironment(replace(env.panel, volumes=env.panel.volumes * 2), env.config)
    with pytest.raises(ValueError, match="panel_sha256"):
        train(changed, SMALL, checkpoint_run_id="resume_test", resume=True)


def test_resume_can_change_worker_count(env, tmp_path, monkeypatch):
    monkeypatch.setenv("AQF_DATA_DIR", str(tmp_path))
    expected = train(env, SMALL)
    train(env, replace(SMALL, iterations=1), checkpoint_run_id="workers")
    actual = train(env, replace(SMALL, workers=2), checkpoint_run_id="workers", resume=True)
    assert all(torch.equal(v, actual.state_dict()[k]) for k, v in expected.state_dict().items())


def test_checkpoint_final_save_and_invalid_resume_budget(env, tmp_path, monkeypatch):
    from src.data.io import read_training_checkpoint

    monkeypatch.setenv("AQF_DATA_DIR", str(tmp_path))
    train(env, SMALL, checkpoint_run_id="final_save", checkpoint_every=100)
    _, metadata = read_training_checkpoint("final_save")
    assert metadata["completed"] == 3
    with pytest.raises(ValueError, match="less than checkpoint"):
        train(env, replace(SMALL, iterations=2), checkpoint_run_id="final_save", resume=True)


def test_resume_rejects_changed_cost_mode_and_context(env, tmp_path, monkeypatch):
    monkeypatch.setenv("AQF_DATA_DIR", str(tmp_path))
    settings = replace(SMALL, iterations=1)
    train(env, settings, checkpoint_run_id="context", checkpoint_context={"window": "original"})
    with pytest.raises(ValueError, match="context"):
        train(
            env, settings, checkpoint_run_id="context", resume=True, checkpoint_context={"window": "changed"}
        )
    changed = ReturnEnvironment(env.panel, replace(env.config, impact_coefficient=0.1))
    with pytest.raises(ValueError, match="returns"):
        train(
            changed,
            settings,
            checkpoint_run_id="context",
            resume=True,
            checkpoint_context={"window": "original"},
        )


@pytest.mark.parametrize("seed", [0, 7, 42])
@pytest.mark.parametrize("stop_before_first_save", [False, True])
def test_repeated_interruptions_resume_exactly(env, tmp_path, monkeypatch, seed, stop_before_first_save):
    """Discard partial updates and RNG draws, including before the first periodic save."""
    import importlib

    from src.data.io import read_training_checkpoint

    module = importlib.import_module("src.rl.training.train")
    monkeypatch.setenv("AQF_DATA_DIR", str(tmp_path))
    env = ReturnEnvironment(env.panel, replace(env.config, seed=seed))
    settings = replace(SMALL, iterations=6, minibatch_size=4)
    full = train(env, settings, checkpoint_run_id="reference", checkpoint_every=2)
    original = module.collect_episodes
    for saved_iteration in [0, 2, 4] if stop_before_first_save else [2, 4]:
        calls = 0
        previous_saved = 0 if saved_iteration <= 2 else 2
        if stop_before_first_save and saved_iteration == 2:
            previous_saved = 0
        allowed = saved_iteration - previous_saved

        def interrupt(*args, _allowed=allowed, **kwargs):
            nonlocal calls
            result = original(*args, **kwargs)  # use up random draws before the interrupt
            if calls == _allowed:
                raise KeyboardInterrupt("simulated interruption during iteration")
            calls += 1
            return result

        monkeypatch.setattr(module, "collect_episodes", interrupt)
        with pytest.raises(KeyboardInterrupt):
            train(
                env,
                settings,
                checkpoint_run_id="interrupted",
                checkpoint_every=2,
                resume=(saved_iteration != (0 if stop_before_first_save else 2)),
            )
        _, metadata = read_training_checkpoint("interrupted")
        assert metadata["completed"] == saved_iteration
    monkeypatch.setattr(module, "collect_episodes", original)
    actual = train(env, settings, checkpoint_run_id="interrupted", checkpoint_every=3, resume=True)
    assert all(torch.equal(v, actual.state_dict()[k]) for k, v in full.state_dict().items())
    expected_arrays, expected_metadata = read_training_checkpoint("reference")
    actual_arrays, actual_metadata = read_training_checkpoint("interrupted")
    assert expected_metadata == actual_metadata
    for key in expected_arrays:
        np.testing.assert_array_equal(expected_arrays[key], actual_arrays[key])


def test_missing_and_corrupt_checkpoints_do_not_restart_training(env, tmp_path, monkeypatch):
    from src.data.io import run_path

    monkeypatch.setenv("AQF_DATA_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError):
        train(env, SMALL, checkpoint_run_id="missing", resume=True)
    path = run_path("corrupt") / "training" / "latest.npz"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"not a checkpoint")
    with pytest.raises(ValueError):
        train(env, SMALL, checkpoint_run_id="corrupt", resume=True)
    assert path.read_bytes() == b"not a checkpoint"


def test_monitoring_preserves_training_and_resumed_diagnostics(env, tmp_path, monkeypatch):
    import importlib

    from src.data.io import read_training_checkpoint, run_path

    module = importlib.import_module("src.rl.training.train")
    monkeypatch.setenv("AQF_DATA_DIR", str(tmp_path))
    settings = replace(SMALL, iterations=4, minibatch_size=4)
    reference_history = []
    reference = train(env, settings, reference_history, checkpoint_run_id="unmonitored")
    original = module.collect_episodes
    calls = 0

    def interrupt(*args, **kwargs):
        nonlocal calls
        if calls == 3:
            raise KeyboardInterrupt("interruption after uncheckpointed iteration")
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "collect_episodes", interrupt)
    with pytest.raises(KeyboardInterrupt):
        train(
            env,
            settings,
            checkpoint_run_id="monitored",
            checkpoint_every=2,
            progress=True,
            log_diagnostics=True,
        )
    path = run_path("monitored") / "training" / "diagnostics.csv"
    assert pd.read_csv(path).iteration.tolist() == [1, 2, 3]
    monkeypatch.setattr(module, "collect_episodes", original)
    actual = train(
        env,
        settings,
        checkpoint_run_id="monitored",
        checkpoint_every=2,
        resume=True,
        progress=True,
        log_diagnostics=True,
    )
    frame = pd.read_csv(path, float_precision="round_trip")
    assert frame.iteration.tolist() == [1, 2, 3, 4]
    assert frame.elapsed_seconds.is_monotonic_increasing
    for column in ["mean_reward", "loss", "approximate_kl", "clip_fraction", "n_transitions", "n_updates"]:
        np.testing.assert_array_equal(frame[column], [row[column] for row in reference_history])
    assert all(torch.equal(v, actual.state_dict()[k]) for k, v in reference.state_dict().items())
    a, ma = read_training_checkpoint("unmonitored")
    b, mb = read_training_checkpoint("monitored")
    assert ma == mb
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])
