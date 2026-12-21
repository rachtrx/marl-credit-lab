"""Convert a saved Alice and Bob episode into verified replay frames."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/A_and_B"))
from alice_bob_support import load_environment  # noqa: E402

from visualisation.schema import SCHEMA_VERSION, evidence, validate  # noqa: E402


EVENTS = {-1: "wall", 0: "", 2: "key 0", 3: "key 1", 7: "treasure"}
ACTIONS = ["up", "down", "left", "right"]


def frame(env) -> dict:
    # The source indexes occupancy[x, y]; x increases right, y increases up.
    return {"grid": np.asarray(env.occupancy, dtype=np.int8).tolist(),
            "positions": [list(map(int, pos)) for pos in env.agt_pos],
            "keys_active": [bool(value) for value in env.keys_sta]}


def to_bundle(*, identifier: str, title: str, source: Path, actions,
              observed, states, event_codes, credit, method: str,
              team_return: float, provenance: dict) -> dict:
    env_class = load_environment(source)
    env = env_class()
    current = np.asarray(env.reset(), dtype=np.float32)
    actions = np.asarray(actions, dtype=np.int64)
    observed = np.asarray(observed, dtype=np.float32)
    states = np.asarray(states, dtype=np.float32)
    event_codes = np.asarray(event_codes, dtype=np.int16)
    credit = np.asarray(credit, dtype=np.float32)
    steps = len(actions)
    if actions.shape != (steps, 2) or observed.shape != (steps, 2, 19) or states.shape != (steps, 81):
        raise ValueError("saved episode has unexpected Alice and Bob axes")
    if event_codes.shape != (steps, 2) or credit.shape != (steps, 2):
        raise ValueError("event or credit array is not [time, agent]")
    if steps > 25:
        raise ValueError("episode exceeds the saved 25-step cap")

    frames = [frame(env)]
    transitions = []
    for t, pair in enumerate(actions):
        if not np.allclose(current, observed[t], atol=1e-6):
            raise ValueError(f"step {t}: replay observation differs from saved episode")
        if not np.allclose(env.get_state(), states[t], atol=1e-6):
            raise ValueError(f"step {t}: replay state differs from saved episode")
        subsequent, _native_rewards, done, events = env.step(pair)
        if not np.array_equal(events, event_codes[t]):
            raise ValueError(f"step {t}: replay event differs from saved episode")
        terminated = bool(all(done))
        if terminated and t != steps - 1:
            raise ValueError("saved actions continue after termination")
        transitions.append({"actions": pair.tolist(), "events": [EVENTS.get(int(x), str(int(x))) for x in events],
                            "event_codes": [int(x) for x in events],
                            "team_reward": float(terminated), "terminated": terminated,
                            "truncated": bool(t == steps - 1 and not terminated)})
        frames.append(frame(env))
        current = np.asarray(subsequent, dtype=np.float32)
    if not np.isclose(float(team_return), sum(t["team_reward"] for t in transitions)):
        raise ValueError("saved team return differs from replay")

    credit_kind = "redistributed reward" if method == "tarr" else "estimated credit"
    bundle = {"schema_version": SCHEMA_VERSION, "id": identifier, "title": title,
              "environment": "alice_bob", "agents": ["Alice", "Bob"],
              "frame_axes": "grid[x][y]; x right, y up", "action_names": ACTIONS,
              "frames": frames, "transitions": transitions,
              "team_return": float(team_return),
              "reward_definition": "1 at treasure termination, 0 otherwise; native wall penalties excluded",
              "evidence": [
                  evidence(method.upper() if method == "stas" else "TAR²" if method == "tarr" else method,
                           "agent_time", credit[:, :, None], ["credit"], kind=credit_kind,
                           units="model output", expected_sum=float(team_return)),
                  evidence("Environment team reward", "team_time",
                           np.asarray([t["team_reward"] for t in transitions])[:, None],
                           ["reward"], kind="observed team reward", units="reward",
                           expected_sum=float(team_return)),
              ],
              "provenance": {**provenance, "environment_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                             "environment_source": str(source)}}
    validate(bundle)
    return bundle
