import pytest
import torch
from torch import nn

from src.rl.models.networks import ActorCritic


def inputs(batch=2, features=3):
    return (
        torch.randn(batch, 3, features),
        torch.randn(batch, 2, 3, 2),
        torch.ones(batch, 2, 3, dtype=torch.bool),
        torch.ones(batch, 2, dtype=torch.bool),
    )


def test_paper_architecture_and_shapes():
    model = ActorCritic(n_assets=2, lookback=3)
    assert sum(isinstance(x, nn.Linear) for x in model.mean_net) == 9
    assert sum(isinstance(x, nn.Linear) for x in model.log_scale_net) == 9
    assert sum(isinstance(x, nn.Linear) for x in model.value_net) == 7
    assert model.mean_net[1].out_features == 128
    assert model.mean_net[1].weight is not model.log_scale_net[1].weight
    mean, scale, value = model(*inputs())
    assert mean.shape == scale.shape == (2, 2)
    assert value.shape == (2,)
    assert (scale > 0).all()
    (mean.square().mean() + scale.mean() + value.square().mean()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_flattening_is_market_then_returns_then_volumes_per_date():
    model = ActorCritic(2, market_features=2, lookback=3, hidden_width=4, actor_depth=1, critic_depth=1)
    model.eval()
    market = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]])
    stocks = torch.tensor(
        [[[[10.0, 100.0], [11.0, 101.0], [12.0, 102.0]], [[20.0, 200.0], [21.0, 201.0], [22.0, 202.0]]]]
    )
    captured = []
    hook = model.mean_net.register_forward_pre_hook(lambda module, args: captured.append(args[0].detach()))
    model(market, stocks, torch.ones(1, 2, 3, dtype=torch.bool), torch.ones(1, 2, dtype=torch.bool))
    hook.remove()
    torch.testing.assert_close(
        captured[0],
        torch.tensor(
            [
                [
                    1.0,
                    2.0,
                    10.0,
                    20.0,
                    100.0,
                    200.0,
                    3.0,
                    4.0,
                    11.0,
                    21.0,
                    101.0,
                    201.0,
                    5.0,
                    6.0,
                    12.0,
                    22.0,
                    102.0,
                    202.0,
                ]
            ]
        ),
    )


def test_eval_single_state_preserves_batchnorm_statistics():
    model = ActorCritic(2, lookback=3, hidden_width=4, actor_depth=1, critic_depth=1)
    model(*inputs())
    model.eval()
    before = {name: value.clone() for name, value in model.named_buffers()}
    with torch.no_grad():
        mean, scale, value = model(*inputs(batch=1))
    assert mean.shape == scale.shape == (1, 2) and value.shape == (1,)
    for name, buffer in model.named_buffers():
        torch.testing.assert_close(buffer, before[name])


def test_invalid_masks_missing_data_and_training_singleton_raise():
    model = ActorCritic(2, lookback=3, hidden_width=4, actor_depth=1, critic_depth=1)
    market, stocks, history, assets = inputs()
    assets[:] = False
    with pytest.raises(ValueError, match="active asset"):
        model(market, stocks, history, assets)
    assets[:] = True
    with pytest.raises(ValueError, match="boolean"):
        model(market, stocks, history.float(), assets)
    market[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        model(market, stocks, history, assets)
    with pytest.raises(ValueError, match="eval"):
        model(*inputs(batch=1))


def test_masked_history_and_inactive_slots_do_not_affect_outputs():
    model = ActorCritic(2, lookback=3, hidden_width=4, actor_depth=1, critic_depth=1).eval()
    market, stocks, history, assets = inputs()
    history[:, 0, 0] = False
    assets[:, 1] = False
    with torch.no_grad():
        original = model(market, stocks, history, assets)
        stocks[:, 0, 0] = float("nan")
        stocks[:, 1] = 1e20
        changed = model(market, stocks, history, assets)
    for a, b in zip(original, changed):
        torch.testing.assert_close(a, b)
    assert (changed[0][:, 1] == 0).all() and (changed[1][:, 1] == 1).all()


def test_frozen_scaling_preserves_gradients_and_critic_only_path():
    model = ActorCritic(n_assets=2, market_features=2, lookback=3, hidden_width=8)
    model.eval()
    rows = torch.randn(40, 6)
    rows[:, 4:] = 1e6 + rows[:, 4:] * 1e5
    model.fit_normalization(rows)
    market = rows[:6, :2].reshape(2, 3, 2)
    stocks = torch.stack([rows[:6, 2:4], rows[:6, 4:]], dim=-1).reshape(2, 3, 2, 2).transpose(1, 2)
    hm, am = torch.ones(2, 2, 3, dtype=torch.bool), torch.ones(2, 2, dtype=torch.bool)
    mean, scale, value = model(market, stocks, hm, am)
    torch.testing.assert_close(value, model.value(market, stocks, hm, am))
    (mean.sum() + scale.sum() + value.sum()).backward()
    for net in [model.mean_net, model.log_scale_net, model.value_net]:
        assert net[1].weight.grad.norm() > 0
    restored = ActorCritic(n_assets=2, market_features=2, lookback=3, hidden_width=8).eval()
    restored.load_state_dict(model.state_dict())
    torch.testing.assert_close(restored.value(market, stocks, hm, am), value)


def test_refresh_batch_norm_stores_activation_statistics():
    model = ActorCritic(2, lookback=3, hidden_width=4, actor_depth=2, critic_depth=1)
    batch = inputs(batch=6)
    model.refresh_batch_norm(*batch)
    assert not model.training
    flat = model._flatten(*batch)
    first, second = model.mean_net[0], model.mean_net[3]
    torch.testing.assert_close(first.running_mean, flat.mean(dim=0))
    torch.testing.assert_close(first.running_var, flat.var(dim=0))
    normalized = (flat - flat.mean(dim=0)) / torch.sqrt(flat.var(dim=0, correction=0) + first.eps)
    hidden = model.mean_net[2](model.mean_net[1](first.weight * normalized + first.bias))
    torch.testing.assert_close(second.running_mean, hidden.mean(dim=0))
    torch.testing.assert_close(second.running_var, hidden.var(dim=0))


@pytest.mark.parametrize("logit, expected", [(-100.0, -5.0), (100.0, 2.0)])
def test_scale_stays_finite_at_extreme_logits(logit, expected):
    model = ActorCritic(2, lookback=3, hidden_width=8, actor_depth=1, critic_depth=1).eval()
    with torch.no_grad():
        model.log_scale_net[-1].weight.zero_()
        model.log_scale_net[-1].bias.fill_(logit)
    _, scale, _ = model(*inputs(batch=1))
    torch.testing.assert_close(scale, torch.full_like(scale, expected).exp())
    assert torch.isfinite(scale).all()
