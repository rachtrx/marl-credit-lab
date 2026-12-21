"""Environment and reward-model adapters shared by online training and evaluation.

Saved episodes use [batch, time, agent, feature]; STAS and TAR² expect
[batch, agent, time, feature]. Keep the conversion in one place.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
STAS_ROOT = ROOT / "external/STAS"
sys.path.insert(0, str(ROOT / "external/TAR2"))
sys.path.insert(0, str(STAS_ROOT))
from models.reward_model.mard.mard import STAS  # noqa: E402
from MAPPO.TARR.TARR import Time_Agent_Transformer  # noqa: E402


SUCCESS_ALICE = [0, 3, 3, 1, 0, 3, 3, 1, 0, 1, 0, 1, 0, 1]
SUCCESS_BOB = [1, 3, 3, 1, 0, 1, 0, 1, 0, 3, 3, 0, 3, 3]


def action_scripts(max_steps: int) -> dict[str, list[tuple[int, int]]]:
    if max_steps < len(SUCCESS_ALICE):
        raise ValueError("max_steps must be at least 14 so the success path can finish")
    success = list(zip(SUCCESS_ALICE, SUCCESS_BOB))
    no_keys = [(0, 1) if t % 2 == 0 else (1, 0) for t in range(max_steps)]

    def wait_after(prefix: list[tuple[int, int]]) -> list[tuple[int, int]]:
        remaining = max_steps - len(prefix)
        return prefix + [(0, 0) if t % 2 == 0 else (1, 1) for t in range(remaining)]

    return {
        "success": success,
        "failure_no_keys": no_keys,
        "failure_one_key": wait_after(success[:4]),
        "failure_two_keys": wait_after(success[:8]),
    }


def load_environment(source: Path):
    if not source.is_file():
        raise FileNotFoundError(f"Alice and Bob source not found: {source}")
    spec = importlib.util.spec_from_file_location("alice_and_bob_fixture_source", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Alice_and_Bob


def resolve_environment_source(config: dict) -> Path:
    """Use the recorded environment, or the pinned local STAS checkout after migration."""
    recorded = Path(config["env_source"])
    if recorded.is_file():
        return recorded
    fallback = STAS_ROOT / "envs/alice_and_bob/alice_and_bob.py"
    if fallback.is_file():
        return fallback
    raise FileNotFoundError(f"Alice and Bob environment not found: {recorded} or {fallback}")


def as_arrays(episodes, max_steps):
    count = len(episodes)
    obs = np.zeros((count, max_steps, 2, 19), dtype=np.float32)
    state = np.zeros((count, max_steps, 81), dtype=np.float32)
    actions = np.zeros((count, max_steps, 2), dtype=np.int64)
    mask = np.zeros((count, max_steps, 2), dtype=np.float32)
    event = np.zeros((count, max_steps, 2), dtype=np.int16)
    lengths = np.zeros(count, dtype=np.int64)
    returns = np.zeros(count, dtype=np.float32)
    for j, (o, s, a, e, r) in enumerate(episodes):
        t = len(a)
        obs[j, :t], state[j, :t], actions[j, :t] = o, s, a
        mask[j, :t], event[j, :t], lengths[j], returns[j] = 1, e, t, r
    return dict(obs=obs, state=state, actions=actions, mask=mask,
                event_diagnostic=event, lengths=lengths, returns=returns)


def tensors(data, indices):
    # Stored obs [batch, time, agent, feature] -> model [batch, agent, time, feature].
    obs = torch.from_numpy(data["obs"][indices]).permute(0, 2, 1, 3)
    state = torch.from_numpy(data["state"][indices])
    actions = torch.from_numpy(data["actions"][indices]).permute(0, 2, 1)
    mask = torch.from_numpy(data["mask"][indices])
    lengths = torch.from_numpy(data["lengths"][indices])
    returns = torch.from_numpy(data["returns"][indices])
    return obs, state, actions, mask, lengths, returns


def build_models(max_steps):
    device = torch.device("cpu")
    stas = STAS(19, 4, 32, 4, 1, max_steps, 2, 2, device,
                dropout=0.0, emb_dropout=0.0)
    tarr = Time_Agent_Transformer("GFootball", 19, 1, 81, 4, 4, 1,
                                  max_steps, 2, 1, True, 0.0, True, 32, device)
    return {"stas": stas, "tarr": tarr}


def predict(model, method, batch):
    obs, state, actions, mask, lengths, returns = batch
    if method == "stas":
        credit = model(obs, actions, lengths).transpose(1, 2) * mask
        return credit, None
    credit, _, _, _, _, action_logits = model(
        obs, None, state, actions, returns, mask)
    return credit * mask, action_logits
