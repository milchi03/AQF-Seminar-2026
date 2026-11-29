"""Numeric-only serialization and compatibility checks for CPU PPO recovery."""

import hashlib
from dataclasses import asdict, fields

import numpy as np
import torch

from src.data.io import read_training_checkpoint, write_training_checkpoint


def compatibility(env, settings, context: dict | None) -> dict:
    """Identify training data, feature conventions, hyperparameters and runtime."""
    digest = hashlib.sha256()
    for field in fields(env.panel):
        value = getattr(env.panel, field.name)
        if isinstance(value, np.ndarray):
            digest.update(field.name.encode())
            digest.update(str((value.shape, value.dtype)).encode())
            digest.update(np.ascontiguousarray(value).tobytes())
    digest.update(env.panel.dates.asi8.tobytes())
    training = asdict(settings)
    for key in ("iterations", "workers"):
        training.pop(key)
    return {
        "schema": 1,
        "returns": asdict(env.config),
        "training": training,
        "panel_sha256": digest.hexdigest(),
        "context": context,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "cost_function": f"{env.cost_function.__module__}.{env.cost_function.__qualname__}",
    }


def save(run_id: str, policy, optimizer, rng, completed: int, expected: dict) -> None:
    """Save model buffers, optimizer, random streams and the completed iteration count."""
    arrays = {}

    def encode(value):
        if isinstance(value, (torch.Tensor, np.ndarray)):
            key = f"array_{len(arrays)}"
            arrays[key] = value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else value
            return {"kind": "tensor" if isinstance(value, torch.Tensor) else "array", "key": key}
        if isinstance(value, dict):
            return {"kind": "dict", "items": [[encode(k), encode(v)] for k, v in value.items()]}
        if isinstance(value, (tuple, list)):
            return {
                "kind": "tuple" if isinstance(value, tuple) else "list",
                "items": [encode(v) for v in value],
            }
        if value is None or isinstance(value, (str, int, float, bool)):
            return {"kind": "scalar", "value": value}
        raise TypeError(f"Unsupported checkpoint value: {type(value)}")

    tree = encode(
        {
            "model": policy.state_dict(),
            "optimizer": optimizer.state_dict(),
            "numpy_rng": rng.bit_generator.state,
            "torch_rng": torch.get_rng_state(),
        }
    )
    write_training_checkpoint(
        run_id, arrays, {"compatibility": expected, "completed": completed, "tree": tree}
    )


def restore(run_id: str, policy, optimizer, rng, expected: dict) -> int:
    """Validate before restoring; iterations and worker count may change on resume."""
    arrays, metadata = read_training_checkpoint(run_id)
    if metadata["compatibility"] != expected:
        changed = [key for key, value in expected.items() if metadata["compatibility"].get(key) != value]
        raise ValueError(f"Checkpoint incompatible: {', '.join(changed)}")

    def decode(node):
        kind = node["kind"]
        if kind == "tensor":
            return torch.from_numpy(arrays[node["key"]])
        if kind == "array":
            return arrays[node["key"]]
        if kind == "dict":
            return {decode(k): decode(v) for k, v in node["items"]}
        if kind in ("list", "tuple"):
            values = [decode(v) for v in node["items"]]
            return tuple(values) if kind == "tuple" else values
        if kind == "scalar":
            return node["value"]
        raise ValueError(f"Unknown checkpoint node: {kind}")

    state = decode(metadata["tree"])
    policy.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    rng.bit_generator.state = state["numpy_rng"]
    torch.set_rng_state(state["torch_rng"])
    return metadata["completed"]
