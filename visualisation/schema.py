"""Version 1 replay bundle and evidence shape checks.

A bundle contains one episode. Stacking agent evidence across episodes gives
[batch, time, agent, value]; team evidence gives [batch, time, value].
The last axis names channels, even when it contains only one number.
"""

from __future__ import annotations

import math

import numpy as np


SCHEMA_VERSION = 1


def evidence(name: str, scope: str, values, channels: list[str], *, kind: str,
             units: str, expected_sum=None) -> dict:
    array = np.asarray(values, dtype=np.float64)
    required_rank = {"agent_time": 3, "team_time": 2}
    if scope not in required_rank or array.ndim != required_rank[scope]:
        raise ValueError(f"{name}: {scope} requires rank {required_rank.get(scope)}")
    if not channels or array.shape[-1] != len(channels):
        raise ValueError(f"{name}: channel count does not match last axis")
    if not np.isfinite(array).all():
        raise ValueError(f"{name}: evidence must contain finite values")
    return {"name": name, "scope": scope, "kind": kind, "units": units,
            "channels": channels, "values": array.tolist(),
            "expected_sum": expected_sum}


def validate(bundle: dict) -> None:
    if bundle.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported replay schema")
    frames, transitions = bundle["frames"], bundle["transitions"]
    agents = bundle["agents"]
    if not agents or len(frames) != len(transitions) + 1:
        raise ValueError("expected T+1 frames for T transitions")
    if not transitions:
        raise ValueError("episode must contain at least one transition")
    for t, transition in enumerate(transitions):
        if len(transition["actions"]) != len(agents) or len(transition["events"]) != len(agents):
            raise ValueError(f"transition {t}: agent axis mismatch")
        if not math.isfinite(transition["team_reward"]):
            raise ValueError(f"transition {t}: invalid team reward")
    for item in bundle["evidence"]:
        array = np.asarray(item["values"], dtype=np.float64)
        expected = (len(transitions), len(agents), len(item["channels"])) if item["scope"] == "agent_time" else (len(transitions), len(item["channels"]))
        if array.shape != expected or not np.isfinite(array).all():
            raise ValueError(f"{item['name']}: expected evidence shape {expected}, got {array.shape}")
    final_return = sum(t["team_reward"] for t in transitions)
    if not math.isclose(final_return, bundle["team_return"], abs_tol=1e-6):
        raise ValueError("team return does not equal transition rewards")
