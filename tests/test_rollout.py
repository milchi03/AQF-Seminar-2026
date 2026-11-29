import numpy as np
import pandas as pd
import pytest
import torch

from src.data.panel import build_panel
from src.rl.config import ReturnConfig
from src.rl.models.networks import ActorCritic
from src.rl.models.policy import GaussianPolicy, action_log_prob, portfolio_weights, state_to_tensors
from src.rl.simulation.environment import ReturnEnvironment
from src.rl.training import ppo
from src.rl.training.rollout import collect_episode, collect_episodes, sample_start, worker_pool

N, DAYS, LOOKBACK, M = 3, 40, 5, 3


@pytest.fixture
def setup():
    """Three stocks over 40 days, 5-day lookback, 3-day periods; a tiny network in eval mode."""
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2020-01-02", periods=DAYS)
    prices = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (DAYS, N)), axis=0))
    stocks = pd.DataFrame(
        {
            "date": np.repeat(dates, N),
            "permno": np.tile(np.arange(1, N + 1), DAYS),
            "price": prices.ravel(),
            "volume": 1.0,
            "split_multiplier": 1.0,
            "cash_dividend": 0.0,
        }
    )
    market = pd.DataFrame({"date": dates, "index_level": prices.mean(axis=1), "tbill_rate": 0.0001})
    panel = build_panel(stocks, market, dates, list(range(1, N + 1)))
    env = ReturnEnvironment(panel, ReturnConfig(lookback_days=LOOKBACK, period_days=M, initial_wealth=1e6))
    model = ActorCritic(n_assets=N, market_features=2, lookback=LOOKBACK, actor_depth=1, critic_depth=1)
    policy = GaussianPolicy(model)
    policy.eval()
    return env, policy


def test_sample_start_share_and_range():
    rng = np.random.default_rng(0)
    D, lookback = 5040, 252
    starts = np.array([sample_start(0.25, D, lookback, rng) for _ in range(20_000)])
    t0_days = 3780  # three quarters of the training days rounded up
    assert abs(((starts - lookback) < t0_days).mean() - 0.25) < 0.02
    assert starts.min() >= lookback and starts.max() <= lookback + D - 1
    assert isinstance(sample_start(0.25, D, lookback, rng), int)  # env reset rejects numpy ints


def test_sample_start_is_reproducible():
    draws = [[sample_start(0.25, 100, 5, np.random.default_rng(1)) for _ in range(3)] for _ in range(2)]
    assert draws[0] == draws[1]


@pytest.mark.parametrize(("start", "steps"), [(10, 2), (36, 1)])  # cut short at training end
def test_collect_episode_length_and_shapes(setup, start, steps):
    env, policy = setup
    episode = collect_episode(env, policy, start, n=2)
    for key in ("rewards", "values", "next_values", "log_probs"):
        assert episode[key].shape == (steps,)
        assert not episode[key].requires_grad  # old policy and value are frozen
    assert episode["actions"].shape == (steps, N)
    assert len(episode["states"]) == steps
    assert env.day == min(start + 2 * M, DAYS - 1)


def test_collect_episode_bootstraps_terminal_state(setup):
    env, policy = setup
    episode = collect_episode(env, policy, 10, n=2)
    torch.testing.assert_close(episode["next_values"][:-1], episode["values"][1:])
    with torch.no_grad():
        _, _, terminal_value = policy.model(*state_to_tensors(env.observation(), policy.model))
    torch.testing.assert_close(episode["next_values"][-1], terminal_value[0])  # old value not zero


def test_collect_episode_stores_states_before_each_step(setup):
    env, policy = setup
    episode = collect_episode(env, policy, 10, n=2)
    first_market = episode["states"][0][0]
    expected = state_to_tensors(env.reset(10, 16), policy.model)[0]
    torch.testing.assert_close(first_market, expected)


def test_collect_episode_feeds_ppo(setup):
    env, policy = setup
    episode = collect_episode(env, policy, 36, n=2)
    residuals = ppo.td_residuals(episode["rewards"], episode["values"], episode["next_values"], 0.99)
    advantages = ppo.advantage(residuals, 0.99, 0.95)
    targets = ppo.targets(episode["rewards"], episode["next_values"][-1], 0.99)
    assert torch.isfinite(advantages).all()
    # one step episode so eta minus advantage is the old value
    torch.testing.assert_close(targets - advantages, episode["values"])


def copies(env, k):
    """k fresh environments on the same panel and config."""
    return [ReturnEnvironment(env.panel, env.config) for _ in range(k)]


def test_collect_episodes_single_episode_matches_collect_episode(setup):
    env, policy = setup
    torch.manual_seed(1)
    expected = collect_episode(env, policy, 10, n=2)
    torch.manual_seed(1)
    (episode,) = collect_episodes(copies(env, 1), policy, [10], n=2)
    for key in ("rewards", "values", "next_values", "log_probs", "actions"):
        torch.testing.assert_close(episode[key], expected[key], rtol=0, atol=0)
    for got, want in zip(episode["states"], expected["states"]):
        for x, y in zip(got, want):
            torch.testing.assert_close(x, y, rtol=0, atol=0)


def test_collect_episodes_rows_match_single_state_passes(setup):
    env, policy = setup
    starts, lengths = [10, 36, 20], [2, 1, 2]  # cut short at training end
    episodes = collect_episodes(copies(env, 3), policy, starts, n=2)
    for episode, steps in zip(episodes, lengths):
        assert episode["actions"].shape == (steps, N) and len(episode["states"]) == steps
        torch.testing.assert_close(episode["next_values"][:-1], episode["values"][1:])
        with torch.no_grad():
            for t_, state in enumerate(episode["states"]):
                mean, scale, value = policy.model(*state)
                log_prob = action_log_prob(
                    episode["actions"][t_ : t_ + 1], mean, scale, state[3], policy.bound
                )
                torch.testing.assert_close(value[0], episode["values"][t_])
                torch.testing.assert_close(log_prob[0], episode["log_probs"][t_])


def test_collect_episodes_rewards_replay_sequentially(setup):
    env, policy = setup
    starts = [10, 36, 20]
    episodes = collect_episodes(copies(env, 3), policy, starts, n=2)
    for start, episode in zip(starts, episodes):
        env.reset(start, min(start + 2 * M, DAYS - 1))
        for t_, action in enumerate(episode["actions"]):
            weights = portfolio_weights(action[None], torch.ones(1, N, dtype=torch.bool))[0].numpy()
            assert env.step(weights).reward == pytest.approx(episode["rewards"][t_].item(), rel=1e-6)
        with torch.no_grad():
            _, _, terminal = policy.model(*state_to_tensors(env.observation(), policy.model))
        torch.testing.assert_close(episode["next_values"][-1], terminal[0])


def test_collect_episodes_with_workers_is_identical(setup):
    env, policy = setup
    starts = [10, 36, 20, 12, 30]
    torch.manual_seed(2)
    expected = collect_episodes(copies(env, 5), policy, starts, n=2)
    torch.manual_seed(2)
    envs = copies(env, 5)
    with worker_pool(env, 2) as pool:
        episodes = collect_episodes(envs, policy, starts, n=2, pool=pool)
    for got, want in zip(episodes, expected):
        for key in ("rewards", "values", "next_values", "log_probs", "actions"):
            torch.testing.assert_close(got[key], want[key], rtol=0, atol=0)
    assert [e.day for e in envs] == [min(s + 2 * M, DAYS - 1) for s in starts]  # main process envs in sync
