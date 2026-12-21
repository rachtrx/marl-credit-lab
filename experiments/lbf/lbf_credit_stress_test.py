"""Controlled LBF stress test for agent-temporal credit assignment.

This does not import or modify the repository's MAPPO/QMIX entry points. It
uses a small independent tabular learner to isolate the supervision problem
from neural optimisation.
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import sys
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np


def _import_lbf():
    try:
        import gymnasium as gym
        import lbforaging  # noqa: F401
        return gym
    except ImportError:
        sibling = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../external/lb-foraging"))
        if sibling not in sys.path:
            sys.path.insert(0, sibling)
        import gymnasium as gym
        import lbforaging  # noqa: F401
        return gym


gym = _import_lbf()


@dataclass
class Transition:
    states: Tuple[object, ...]
    actions: Tuple[int, ...]
    next_states: Tuple[object, ...]


class AmbiguousLBF:
    """Ordinary cooperative LBF plus hidden, episode-dependent deadlines."""

    def __init__(self, seed: int, max_steps: int = 30, deadline_low: int = 4, deadline_high: int = 30):
        self.max_steps = max_steps
        self.deadline_low = deadline_low
        self.deadline_high = deadline_high
        self.env = gym.make("Foraging-8x8-2p-1f-coop-v3", max_episode_steps=max_steps)
        self.rng = np.random.default_rng(seed)
        self.deadline = max_steps

    @property
    def n_agents(self) -> int:
        return 2

    @property
    def n_actions(self) -> int:
        return 6

    def reset(self):
        obs, info = self.env.reset(seed=int(self.rng.integers(0, 2**31 - 1)))
        self.deadline = int(self.rng.integers(self.deadline_low, self.deadline_high + 1))
        return tuple(obs), info

    def potential(self) -> float:
        """Privileged progress diagnostic, never exposed to the learner."""
        raw = self.env.unwrapped
        food = np.argwhere(np.asarray(raw.field) > 0)
        if len(food) == 0:
            return 1.0
        positions = [np.asarray(p.position, dtype=float) for p in raw.players]
        distance = min(float(np.abs(pos - food[0]).sum()) for pos in positions)
        max_distance = float(raw.field.shape[0] * 2)
        return float(np.clip(0.7 * (1.0 - distance / max_distance), 0.0, 0.7))

    def step(self, actions: Sequence[int]):
        obs, rewards, terminated, truncated, info = self.env.step(list(actions))
        forced_failure = not terminated and self.env.unwrapped.current_step >= self.deadline
        if forced_failure:
            terminated = True
            truncated = False
            rewards = [0.0, 0.0]
        info = dict(info)
        info.update(
            {
                "failure_deadline": self.deadline,
                "forced_failure": forced_failure,
                "privileged_progress": self.potential(),
                "privileged_success": bool(not forced_failure and self.env.unwrapped.field.sum() == 0),
            }
        )
        return tuple(obs), np.asarray(rewards, dtype=np.float32), bool(terminated), bool(truncated), info

    def close(self):
        self.env.close()


def obs_key(obs) -> Tuple[int, ...]:
    """Make LBF's nested namedtuple observation hashable and compact."""
    if isinstance(obs, np.ndarray):
        return tuple(int(x) for x in obs.astype(np.int16, copy=False).reshape(-1))
    field = np.asarray(obs.field, dtype=np.int8).reshape(-1)
    own = obs.players[0] if obs.is_self else obs.players[1]
    position = tuple(int(x) for x in own.position)
    return tuple(int(x) for x in field) + position + (int(obs.current_step),)


class IndependentQLearners:
    def __init__(self, n_agents: int, n_actions: int, seed: int, alpha: float, gamma: float):
        self.q: List[Dict[Tuple[int, ...], np.ndarray]] = [defaultdict(lambda: np.zeros(n_actions, dtype=np.float32)) for _ in range(n_agents)]
        self.rng = np.random.default_rng(seed)
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma

    def act(self, states: Sequence[object], epsilon: float) -> Tuple[int, ...]:
        actions = []
        for i, state in enumerate(states):
            key = obs_key(state)
            if self.rng.random() < epsilon:
                actions.append(int(self.rng.integers(self.n_actions)))
            else:
                values = self.q[i][key]
                best = np.flatnonzero(values == values.max())
                actions.append(int(self.rng.choice(best)))
        return tuple(actions)

    def update(self, transition: Transition, rewards: Sequence[float], done: bool):
        for i, reward in enumerate(rewards):
            key = obs_key(transition.states[i])
            next_key = obs_key(transition.next_states[i])
            values = self.q[i][key]
            target = float(reward)
            if not done:
                target += self.gamma * float(self.q[i][next_key].max())
            values[transition.actions[i]] += self.alpha * (target - values[transition.actions[i]])


def run(args) -> str:
    random.seed(args.seed)
    np.random.seed(args.seed)
    env = AmbiguousLBF(args.seed, args.max_steps, args.deadline_low, args.deadline_high)
    learner = IndependentQLearners(env.n_agents, env.n_actions, args.seed, args.alpha, args.gamma)
    rows = []

    for episode in range(1, args.episodes + 1):
        states, _ = env.reset()
        transitions: List[Transition] = []
        potentials = [env.potential()]
        final_info = {}
        raw_rewards = np.zeros(env.n_agents, dtype=np.float32)
        epsilon = max(args.epsilon_end, args.epsilon_start - (args.epsilon_start - args.epsilon_end) * episode / args.epsilon_decay_episodes)

        for _ in range(args.max_steps):
            actions = learner.act(states, epsilon)
            next_states, raw_rewards, terminated, truncated, info = env.step(actions)
            transitions.append(Transition(states, actions, next_states))
            potentials.append(float(info["privileged_progress"]))
            states = next_states
            final_info = info
            if terminated or truncated:
                break

        team_return = float(np.sum(raw_rewards)) if final_info.get("privileged_success", False) else 0.0
        if args.mode == "terminal":
            redistributed = [0.0] * (len(transitions) - 1) + [team_return]
        elif args.mode == "uniform":
            redistributed = [team_return / max(1, len(transitions))] * len(transitions)
        elif args.mode == "oracle_progress":
            deltas = np.maximum(0.0, np.diff(np.asarray(potentials, dtype=np.float32)))
            redistributed = deltas.tolist()
            if redistributed:
                redistributed[-1] += team_return
        else:
            raise ValueError(args.mode)

        for i, transition in enumerate(transitions):
            learner.update(transition, [redistributed[i]] * env.n_agents, i == len(transitions) - 1)

        rows.append(
            {
                "seed": args.seed,
                "episode": episode,
                "mode": args.mode,
                "return": team_return,
                "success": int(final_info.get("privileged_success", False)),
                "forced_failure": int(final_info.get("forced_failure", False)),
                "deadline": int(final_info.get("failure_deadline", args.max_steps)),
                "length": len(transitions),
                "max_progress": max(potentials),
                "final_progress": potentials[-1],
                "epsilon": epsilon,
            }
        )

        if args.progress_every and episode % args.progress_every == 0:
            recent = rows[-args.progress_every :]
            print(f"seed={args.seed} mode={args.mode} episode={episode} success={np.mean([r['success'] for r in recent]):.3f}", flush=True)

    env.close()
    os.makedirs(args.output_dir, exist_ok=True)
    path = os.path.join(args.output_dir, f"lbf_{args.mode}_seed{args.seed}.csv")
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("terminal", "uniform", "oracle_progress"), required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--episodes", type=int, default=20000)
    p.add_argument("--max-steps", type=int, default=30)
    p.add_argument("--deadline-low", type=int, default=4)
    p.add_argument("--deadline-high", type=int, default=30)
    p.add_argument("--alpha", type=float, default=0.2)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--epsilon-start", type=float, default=1.0)
    p.add_argument("--epsilon-end", type=float, default=0.05)
    p.add_argument("--epsilon-decay-episodes", type=int, default=15000)
    p.add_argument("--progress-every", type=int, default=1000)
    p.add_argument("--output-dir", default="results/lbf_credit_stress")
    return p


if __name__ == "__main__":
    parsed = parser().parse_args()
    print(run(parsed), flush=True)
