import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch as t

from src.rl.models.policy import GaussianPolicy, state_to_tensors
from src.rl.simulation.environment import ReturnEnvironment

# workers each hold one env and simulate one period of any episode
# net and rng stay in main so results dont depend on worker count
_worker_env: ReturnEnvironment | None = None


def _snapshot(env: ReturnEnvironment) -> tuple:
    """Episode state copied through the public environment interface."""
    return env.snapshot()


def _restore(env: ReturnEnvironment, snapshot: tuple) -> None:
    env.restore(snapshot)


def _init_worker(panel, config, cost_function) -> None:
    global _worker_env
    _worker_env = ReturnEnvironment(panel, config, cost_function)


def _step_period(task: tuple) -> tuple:
    """One period in a worker: (snapshot, weights) -> (new snapshot, reward, truncated)."""
    snapshot, weights = task
    _restore(_worker_env, snapshot)
    result = _worker_env.step(weights)
    return _snapshot(_worker_env), result.reward, result.truncated


def worker_pool(env: ReturnEnvironment, workers: int) -> ProcessPoolExecutor:
    """Processes that simulate periods of env for collect_episodes; use as a context manager.

    The panel is pickled once per worker (spawn on macOS), not per task. The cost
    function must be picklable, i.e. defined at module level. Scripts that create a pool
    need an `if __name__ == "__main__":` guard on macOS.
    """
    return ProcessPoolExecutor(
        workers, initializer=_init_worker, initargs=(env.panel, env.config, env.cost_function)
    )


def sample_start(zeta: float, D: int, lookback_days: int, rng: np.random.Generator) -> int:
    """Episode start index (Eq. 32), in trading days of the training prefix.

    D: trading days from the first decision date t = 0 (index lookback_days) to T_train.
    With probability zeta, draw uniformly from the first T0 days, otherwise from the
    remaining ones; T0 = ceil(3/4 * (D - 1)) days (Table 3). Returns the index for
    env.reset, i.e. lookback_days + k with k in {0, ..., D - 1}.
    """
    T0_days = math.ceil(0.75 * (D - 1))
    early = rng.random() < zeta
    if early:
        k = rng.integers(0, T0_days)
    else:
        k = rng.integers(T0_days, D)
    return lookback_days + int(k)


def collect_episode(env: ReturnEnvironment, policy: GaussianPolicy, start: int, n: int) -> dict:
    """One on-policy episode under the frozen behavior policy (Algorithm 3, lines 6-15).

    start: environment index of the first decision (from sample_start); n: decisions per
    episode (n = 252 / M). The episode ends after n periods of M days or at T_train, with a
    shorter final period if needed (Eq. 31). The model must be in eval() mode (batch of one).
    Returns tensors of shape (T,) for rewards, values V_old(s_t), next_values V_old(s_{t+1})
    and log_probs log pi_old(a_t|s_t); actions (T, N); states as a list of T four-tensor
    tuples (Eq. 30). The terminal state is bootstrapped with V_old, never zero (Section 3.3.2).
    All stored quantities are detached.
    """
    M = env.config.period_days
    last = len(env.panel.dates) - 1
    end = min(start + n * M, last)

    state = env.reset(start, end)

    rewards = []
    values = []
    log_probs = []
    actions = []
    states = []

    with t.no_grad():
        while True:
            tensors = state_to_tensors(state, policy.model)
            s = policy.sample(*tensors)
            result = env.step(s.weights[0].cpu().numpy())
            state = result.state

            rewards.append(result.reward)
            values.append(s.values[0])
            log_probs.append(s.log_prob[0])
            actions.append(s.actions[0])
            states.append(tensors)

            if result.truncated:
                break

        terminal_value = policy.model.value(*state_to_tensors(state, policy.model))
        next_values = values[1:] + [terminal_value[0]]

        return {
            "rewards": t.tensor(rewards),
            "values": t.stack(values),
            "next_values": t.stack(next_values),
            "log_probs": t.stack(log_probs),
            "actions": t.stack(actions),
            "states": states,
        }


def collect_episodes(
    envs: list[ReturnEnvironment],
    policy: GaussianPolicy,
    starts: list[int],
    n: int,
    pool: ProcessPoolExecutor | None = None,
) -> list[dict]:
    """Batched collect_episode: episode k runs in envs[k] from starts[k], all in lockstep.

    Each decision step is one forward pass over the unfinished episodes; finished ones
    (n periods or T_train, Eq. 31) drop out. In eval() mode every output row equals the
    single-state pass, so each dict matches collect_episode up to the order of the
    random draws (identical for one episode). envs must share panel and config.
    With pool (from worker_pool), the periods are simulated in worker processes and
    envs[k] is updated to the result, so the output is identical to pool=None.
    Returns one dict per episode, in the order of starts, with collect_episode's keys.
    """
    M = envs[0].config.period_days
    last = len(envs[0].panel.dates) - 1
    observations = [env.reset(start, min(start + n * M, last)) for env, start in zip(envs, starts)]
    episodes = [{"rewards": [], "values": [], "log_probs": [], "actions": [], "states": []} for _ in envs]
    active = list(range(len(envs)))

    with t.no_grad():
        while active:
            batch = state_to_tensors(envs[0].observations([envs[k].day for k in active]), policy.model)
            s = policy.sample(*batch)
            weights = s.weights.cpu().numpy()
            if pool is None:
                results = [envs[k].step(weights[j]) for j, k in enumerate(active)]
                outcomes = [(result.state, result.reward, result.truncated) for result in results]
            else:
                # send only snapshot and weights bc obs get built in a batch later
                tasks = [(_snapshot(envs[k]), weights[j]) for j, k in enumerate(active)]
                outcomes = []
                for k, (snapshot, reward, truncated) in zip(
                    active, pool.map(_step_period, tasks, chunksize=max(1, len(tasks) // 50))
                ):
                    _restore(envs[k], snapshot)
                    outcomes.append((envs[k].observation(), reward, truncated))
            still_active = []
            for j, (k, (state, reward, truncated)) in enumerate(zip(active, outcomes)):
                episode = episodes[k]
                episode["rewards"].append(reward)
                episode["values"].append(s.values[j])
                episode["log_probs"].append(s.log_prob[j])
                episode["actions"].append(s.actions[j])
                episode["states"].append(tuple(x[j : j + 1] for x in batch))  # same shape as collect episode
                observations[k] = state
                if not truncated:
                    still_active.append(k)
            active = still_active

        terminal_values = policy.model.value(
            *state_to_tensors(envs[0].observations([env.day for env in envs]), policy.model)
        )

    return [
        {
            "rewards": t.tensor(episode["rewards"]),
            "values": t.stack(episode["values"]),
            "next_values": t.stack(episode["values"][1:] + [terminal_values[k]]),
            "log_probs": t.stack(episode["log_probs"]),
            "actions": t.stack(episode["actions"]),
            "states": episode["states"],
        }
        for k, episode in enumerate(episodes)
    ]
