import time
from contextlib import nullcontext

import numpy as np
import torch as t

from src.data.io import TrainingDiagnostics, run_path
from src.rl.config import TrainingConfig
from src.rl.models.networks import ActorCritic
from src.rl.models.policy import GaussianPolicy, state_to_tensors
from src.rl.simulation.environment import ReturnEnvironment
from src.rl.training import checkpoint, ppo
from src.rl.training.progress import TrainingProgress
from src.rl.training.rollout import collect_episodes, sample_start, worker_pool

# stop the minibatch pass once approx kl goes above this
KL_LIMIT = 0.05


def train(
    env: ReturnEnvironment,
    settings: TrainingConfig,
    history: list[dict] | None = None,
    *,
    checkpoint_run_id: str | None = None,
    checkpoint_every: int = 100,
    resume: bool = False,
    checkpoint_context: dict | None = None,
    progress: bool = False,
    log_diagnostics: bool = False,
) -> GaussianPolicy:
    """PPO training loop (Peng Algorithm 3), sequential, on the training prefix in env.

    Per iteration: collect settings.episodes episodes from Eq. 32 starts, compute advantages
    and critic targets per episode (Eqs. 33-35), shuffle the buffer once and take one Adam
    step per minibatch of settings.minibatch_size, dropping the incomplete remainder (Eq. 27).
    The pass stops early once the approximate KL exceeds KL_LIMIT. The model stays in eval()
    mode; its batch-norm statistics are refreshed on a fixed Eq. 32 sample before training and
    after every iteration. PPO parameters and the seed come from env.config (ReturnConfig). If
    history is given, one dict of diagnostics per iteration is appended (NaN losses if no full
    minibatch fits).
    Returns the trained policy; its deterministic_weights is the EvaluationPolicy interface.
    """
    if checkpoint_every < 1:
        raise ValueError("checkpoint_every must be positive")
    if resume and checkpoint_run_id is None:
        raise ValueError("Resume requires a checkpoint run ID")
    if log_diagnostics and checkpoint_run_id is None:
        raise ValueError("Persistent diagnostics require a checkpoint run ID")
    if checkpoint_run_id and not resume and (run_path(checkpoint_run_id) / "training").exists():
        raise FileExistsError("Training checkpoint already exists; use resume or a new run ID")
    t.manual_seed(env.config.seed)
    rng = np.random.default_rng(env.config.seed)

    model = ActorCritic(
        n_assets=len(env.panel.permnos),
        market_features=1 + (env.panel.vix is not None) + (env.panel.tbill_rate is not None),
        lookback=env.config.lookback_days,
    )

    model.fit_normalization(t.from_numpy(env.feature_rows()))
    policy = GaussianPolicy(model, bound=env.config.action_bound)
    policy.eval()

    M = env.config.period_days
    n = 252 // M
    D = len(env.panel.dates) - 1 - env.config.lookback_days

    # fixed bn sample drawn like episode starts
    bn_days = [
        sample_start(settings.early_start_probability, D, env.config.lookback_days, rng)
        for _ in range(settings.batch_norm_states)
    ]
    bn_states = state_to_tensors(env.observations(bn_days), model)
    model.refresh_batch_norm(*bn_states)

    optimizer = t.optim.Adam(policy.parameters(), lr=env.config.learning_rate)
    expected = checkpoint.compatibility(env, settings, checkpoint_context) if checkpoint_run_id else None
    completed = 0
    if resume:
        completed = checkpoint.restore(checkpoint_run_id, policy, optimizer, rng, expected)
        if completed > settings.iterations:
            raise ValueError("Requested total iterations is less than checkpoint progress")
        print(f"Resuming after iteration {completed}; target {settings.iterations}", flush=True)
    elif checkpoint_run_id:
        checkpoint.save(checkpoint_run_id, policy, optimizer, rng, completed, expected)

    envs = [ReturnEnvironment(env.panel, env.config, env.cost_function) for _ in range(settings.episodes)]

    last_saved = completed if checkpoint_run_id else None
    with (
        TrainingDiagnostics(checkpoint_run_id, completed, resume)
        if log_diagnostics
        else nullcontext() as diagnostics,
        TrainingProgress(
            settings.iterations,
            completed,
            progress,
            diagnostics.elapsed_seconds if diagnostics else 0.0,
            last_saved,
        ) as display,
        worker_pool(env, settings.workers) if settings.workers > 0 else nullcontext() as pool,
    ):
        for iteration in range(completed, settings.iterations):
            iteration_started = time.perf_counter()
            # sample starts then run all episodes in lockstep
            starts = [
                sample_start(settings.early_start_probability, D, env.config.lookback_days, rng)
                for _ in range(settings.episodes)
            ]
            episodes = collect_episodes(envs, policy, starts, n, pool)

            for ep in episodes:
                residuals = ppo.td_residuals(ep["rewards"], ep["values"], ep["next_values"], env.config.gamma)
                ep["advantages"] = ppo.advantage(residuals, env.config.gamma, env.config.gae_lambda)
                ep["targets"] = ppo.targets(ep["rewards"], ep["next_values"][-1], env.config.gamma)

            buffer = {
                "log_probs": t.cat([ep["log_probs"] for ep in episodes]),
                "actions": t.cat([ep["actions"] for ep in episodes]),
                "advantages": t.cat([ep["advantages"] for ep in episodes]),
                "targets": t.cat([ep["targets"] for ep in episodes]),
            }
            market = t.cat([s[0] for ep in episodes for s in ep["states"]])
            stocks = t.cat([s[1] for ep in episodes for s in ep["states"]])
            history_mask = t.cat([s[2] for ep in episodes for s in ep["states"]])
            asset_mask = t.cat([s[3] for ep in episodes for s in ep["states"]])

            # ppo update on the batch
            R = buffer["advantages"].shape[0]
            perm = t.as_tensor(rng.permutation(R))
            B = settings.minibatch_size
            losses, kls, clip_fractions = [], [], []

            for i in range(0, R - B + 1, B):
                mb = perm[i : i + B]
                new_log_probs, values = policy.evaluate_actions(
                    market[mb], stocks[mb], history_mask[mb], asset_mask[mb], buffer["actions"][mb]
                )
                # approx kl of this minibatch before its update
                with t.no_grad():
                    log_ratio = new_log_probs - buffer["log_probs"][mb]
                    kl = -log_ratio.mean().item()
                if kl > KL_LIMIT:
                    break

                loss = ppo.combined_loss(
                    new_log_probs,
                    buffer["log_probs"][mb],
                    buffer["advantages"][mb],
                    env.config.clip_epsilon,
                    values,
                    buffer["targets"][mb],
                    settings.value_loss_weight,
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                with t.no_grad():
                    losses.append(loss.item())
                    kls.append(kl)
                    clip_fractions.append(
                        ((log_ratio.exp() - 1).abs() > env.config.clip_epsilon).float().mean().item()
                    )

            if history is not None or log_diagnostics or progress:
                metrics = {
                    "iteration": iteration,
                    "mean_reward": t.cat([ep["rewards"] for ep in episodes]).mean().item(),
                    "loss": float(np.mean(losses)) if losses else float("nan"),
                    "approximate_kl": float(np.mean(kls)) if kls else float("nan"),
                    "clip_fraction": float(np.mean(clip_fractions)) if clip_fractions else float("nan"),
                    "n_transitions": R,
                    "n_updates": len(losses),
                }
                if history is not None:
                    with t.no_grad():
                        _, scale, _ = policy.model(market, stocks, history_mask, asset_mask)
                    history.append({**metrics, "mean_sigma": scale[asset_mask].mean().item()})
                if diagnostics:
                    diagnostics.append(
                        {
                            **metrics,
                            "iteration": iteration + 1,
                            "iteration_seconds": time.perf_counter() - iteration_started,
                            "elapsed_seconds": display.elapsed_seconds,
                        }
                    )

            # refresh bn stats for the next collection under the new weights
            model.refresh_batch_norm(*bn_states)

            completed = iteration + 1
            if checkpoint_run_id and (completed % checkpoint_every == 0 or completed == settings.iterations):
                checkpoint.save(checkpoint_run_id, policy, optimizer, rng, completed, expected)
                last_saved = completed
                if not progress:
                    print(f"Checkpoint saved: iteration {completed}/{settings.iterations}", flush=True)
            if progress:
                display.update(completed, metrics, last_saved)

    return policy
