"""LBF-specific MAPPO + TARR experiment runner.

This is intentionally separate from MAPPO/train_agent.py.  It reuses the
repository's Policy, V_network, and TARR implementations, but owns the LBF
rollout format and PPO update so no GFootball/SMAC assumptions leak into LBF.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
LBF_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../external/lb-foraging"))
sys.path.insert(0, os.path.join(ROOT, "external/TAR2/MAPPO"))
sys.path.insert(0, LBF_ROOT)

from model import Policy, V_network
from TARR.TARR import Time_Agent_Transformer
from lbf_tarr_runner import LBFEnv


@dataclass
class Rollout:
    obs: np.ndarray
    global_obs: np.ndarray
    actions: np.ndarray
    logprobs: np.ndarray
    values: np.ndarray
    rewards: np.ndarray
    mask: np.ndarray
    done: np.ndarray
    terminal_return: float
    success: int
    max_progress: float
    oracle_credit: np.ndarray


def make_rollout(args, actor, critic, env, device):
    obs = env.reset()
    a, d = obs.shape
    h_actor = np.zeros((args.rnn_layers, a, args.hidden), dtype=np.float32)
    h_critic = np.zeros((args.rnn_layers, a, args.hidden), dtype=np.float32)
    last_actions = np.full(a, args.n_actions, dtype=np.int64)
    rows = []
    oracle_rows = []
    final_info = {}
    total_reward = 0.0
    max_progress = env.progress()

    for _ in range(args.max_steps):
        global_obs = np.tile(obs.reshape(-1), (a, 1)).astype(np.float32)
        local_t = torch.from_numpy(obs).float().unsqueeze(0).unsqueeze(1).to(device)
        last_t = torch.from_numpy(last_actions).long().unsqueeze(0).unsqueeze(1).to(device)
        action_mask = torch.ones((1, 1, a, args.n_actions), dtype=torch.bool, device=device)
        ha = torch.from_numpy(h_actor).float().to(device)
        with torch.no_grad():
            dists, next_ha, latent = actor(local_t, last_t, ha, action_mask)
            actions_t = Categorical(dists.squeeze(0).squeeze(0)).sample()
            logp = Categorical(dists.squeeze(0).squeeze(0)).log_prob(actions_t)
            global_t = torch.from_numpy(global_obs[None, None]).float().to(device)
            critic_mask = torch.ones((1, 1, a), dtype=torch.float32, device=device)
            hc = torch.from_numpy(h_critic).float().to(device)
            values, next_hc = critic(local_t, global_t, None, None, actions_t[None, None], hc, critic_mask)
        actions = actions_t.cpu().numpy()
        next_obs, terminal_reward, done, final_info = env.step(actions)
        rows.append((obs.copy(), global_obs.copy(), actions.copy(), logp.cpu().numpy(), values.squeeze(0).cpu().numpy(), terminal_reward, done, max_progress))
        oracle_rows.append(np.asarray(final_info["oracle_credit"], dtype=np.float32))
        obs = next_obs
        h_actor = next_ha.cpu().numpy()
        h_critic = next_hc.cpu().numpy()
        last_actions = actions
        total_reward = terminal_reward
        max_progress = max(max_progress, final_info["progress"])
        if done:
            break

    t = len(rows)
    out = Rollout(
        obs=np.stack([x[0] for x in rows]),
        global_obs=np.stack([x[1] for x in rows]),
        actions=np.stack([x[2] for x in rows]),
        logprobs=np.stack([x[3] for x in rows]),
        values=np.stack([x[4] for x in rows]),
        rewards=np.zeros((t, a), dtype=np.float32),
        mask=np.ones((t, a), dtype=np.float32),
        done=np.asarray([x[6] for x in rows], dtype=np.float32),
        terminal_return=float(total_reward),
        success=int(final_info.get("success", False)),
        max_progress=float(max_progress),
        oracle_credit=np.stack(oracle_rows),
    )
    return out


def batch_arrays(rollouts, args):
    b, a, d = len(rollouts), args.n_agents, rollouts[0].obs.shape[-1]
    obs = np.zeros((b, args.max_steps, a, d), dtype=np.float32)
    glob = np.zeros((b, args.max_steps, a, a * d), dtype=np.float32)
    actions = np.zeros((b, args.max_steps, a), dtype=np.int64)
    old_logp = np.zeros((b, args.max_steps, a), dtype=np.float32)
    values = np.zeros((b, args.max_steps, a), dtype=np.float32)
    mask = np.zeros((b, args.max_steps, a), dtype=np.float32)
    done = np.ones((b, args.max_steps), dtype=np.float32)
    returns = np.zeros(b, dtype=np.float32)
    oracle = np.zeros((b, args.max_steps, a), dtype=np.float32)
    for i, r in enumerate(rollouts):
        t = len(r.obs)
        obs[i, :t], glob[i, :t] = r.obs, r.global_obs
        actions[i, :t], old_logp[i, :t] = r.actions, r.logprobs
        values[i, :t], mask[i, :t], done[i, :t] = r.values, r.mask, r.done
        returns[i] = r.terminal_return
        oracle[i, :t] = r.oracle_credit
    return obs, glob, actions, old_logp, values, mask, done, returns, oracle


def redistributed_rewards(args, rollouts, tarr, tarr_optimizer, device):
    obs, glob, actions, old_logp, values, mask, done, returns, oracle = batch_arrays(rollouts, args)
    if args.mode == "terminal":
        rewards = np.zeros_like(mask)
        for i, r in enumerate(rollouts):
            rewards[i, len(r.obs) - 1] = r.terminal_return
    elif args.mode == "uniform":
        rewards = np.zeros_like(mask)
        for i, r in enumerate(rollouts):
            rewards[i, :len(r.obs)] = r.terminal_return / max(1, len(r.obs))
    else:
        ally = torch.from_numpy(obs).permute(0, 2, 1, 3).to(device)
        common = torch.from_numpy(glob[:, :, 0, :]).to(device)
        acts = torch.from_numpy(actions).permute(0, 2, 1).to(device)
        m = torch.from_numpy(mask).to(device)
        episodic = torch.from_numpy(returns * args.n_agents).to(device)
        pred, temporal, agents, _, _, dynamics = tarr(ally, None, common, acts, episodic, m)
        dyn = F.cross_entropy(dynamics.reshape(-1, args.n_actions), acts.reshape(-1), reduction="none")
        dyn = (dyn * m.permute(0, 2, 1).reshape(-1)).sum() / (m.sum() + 1e-6)
        pred_loss = F.mse_loss((pred * m).sum(dim=(1, 2)), episodic)
        loss = pred_loss + args.dynamic_coeff * dyn
        tarr_optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(tarr.parameters(), 0.5)
        tarr_optimizer.step()
        rewards = pred.detach().cpu().numpy() * mask
        return rewards, float(loss.detach().cpu()), float(pred_loss.detach().cpu()), oracle, pred.detach().cpu().numpy()
    return rewards, 0.0, 0.0, oracle, None


def ppo_update(args, rollouts, rewards, actor, critic, actor_opt, critic_opt, device):
    obs, glob, actions, old_logp, values, mask, done, _, _ = batch_arrays(rollouts, args)
    b, t, a, d = obs.shape
    returns = np.zeros_like(values)
    advantages = np.zeros_like(values)
    gae = np.zeros((b, a), dtype=np.float32)
    for k in reversed(range(t)):
        active = mask[:, k]
        next_values = values[:, k + 1] if k + 1 < t else np.zeros((b, a), dtype=np.float32)
        delta = rewards[:, k] + args.gamma * next_values * (1.0 - done[:, k, None]) - values[:, k]
        gae = delta + args.gamma * args.gae_lambda * gae * (1.0 - done[:, k, None])
        advantages[:, k] = gae * active
        returns[:, k] = (advantages[:, k] + values[:, k]) * active
    flat_adv = advantages[mask.astype(bool)]
    advantages = (advantages - flat_adv.mean()) / (flat_adv.std() + 1e-6)

    local = torch.from_numpy(obs).float().to(device)
    # The repository critic expects one global-state row per agent.
    global_obs = torch.from_numpy(glob).float().to(device)
    act = torch.from_numpy(actions).long().to(device)
    old = torch.from_numpy(old_logp).float().to(device)
    adv = torch.from_numpy(advantages).float().to(device)
    target = torch.from_numpy(returns).float().to(device)
    m = torch.from_numpy(mask).float().to(device)
    am = torch.ones((b, t, a, args.n_actions), dtype=torch.bool, device=device)
    last = torch.full((b, t, a), args.n_actions, dtype=torch.long, device=device)
    last[:, 1:] = act[:, :-1]
    zero_a = torch.zeros((args.rnn_layers, b * a, args.hidden), device=device)
    zero_v = torch.zeros((args.rnn_layers, b * a, args.hidden), device=device)
    for _ in range(args.ppo_epochs):
        dists, _, _ = actor(local, last, zero_a, am)
        logp = Categorical(dists).log_prob(act)
        entropy = Categorical(dists).entropy()
        vals, _ = critic(local, global_obs, None, None, act, zero_v, m)
        vals = vals.reshape(b, t, a)
        ratio = torch.exp(logp - old)
        s1, s2 = ratio * adv, torch.clamp(ratio, 1 - args.clip, 1 + args.clip) * adv
        policy_loss = -(torch.min(s1, s2) * m).sum() / (m.sum() + 1e-6)
        value_loss = F.huber_loss(vals * m, target * m, reduction="sum") / (m.sum() + 1e-6)
        entropy_loss = (entropy * m).sum() / (m.sum() + 1e-6)
        actor_opt.zero_grad(); (policy_loss - args.entropy_coef * entropy_loss).backward(); torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.5); actor_opt.step()
        critic_opt.zero_grad(); value_loss.backward(); torch.nn.utils.clip_grad_norm_(critic.parameters(), 0.5); critic_opt.step()
    return float(policy_loss.detach().cpu()), float(value_loss.detach().cpu())


def run(args):
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device(args.device)
    env = LBFEnv(args.seed, args.max_steps, args.ambiguous, args.ambiguity)
    probe = env.reset(); obs_dim = probe.shape[-1]; global_dim = args.n_agents * obs_dim
    actor = Policy(True, obs_dim, args.n_actions, args.n_agents, args.rnn_layers, args.hidden, device).to(device)
    critic = V_network("GFootball", True, True, obs_dim, global_dim, obs_dim, None, args.n_agents, None, args.n_actions, args.rnn_layers, args.hidden, device).to(device)
    tarr = Time_Agent_Transformer("GFootball", obs_dim, 1, global_dim, args.n_actions, args.heads, args.depth, args.max_steps, args.n_agents, 1, True, 0.0, True, args.embedding, device).to(device)
    actor_opt = torch.optim.Adam(actor.parameters(), lr=args.policy_lr)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=args.value_lr)
    tarr_opt = torch.optim.Adam(tarr.parameters(), lr=args.tarr_lr)
    os.makedirs(args.output_dir, exist_ok=True)
    checkpoint_dir = os.path.join(args.output_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    path = os.path.join(args.output_dir, f"lbf_mappo_{args.mode}_seed{args.seed}.csv")
    rows, batch = [], []

    def save_checkpoint(episode, final=False):
        name = "final.pt" if final else f"checkpoint_ep{episode:07d}.pt"
        torch.save(
            {
                "episode": episode,
                "mode": args.mode,
                "args": vars(args),
                "actor": actor.state_dict(),
                "critic": critic.state_dict(),
                "tarr": tarr.state_dict(),
                "actor_optimizer": actor_opt.state_dict(),
                "critic_optimizer": critic_opt.state_dict(),
                "tarr_optimizer": tarr_opt.state_dict(),
            },
            os.path.join(checkpoint_dir, name),
        )

    for episode in range(1, args.episodes + 1):
        r = make_rollout(args, actor, critic, env, device); batch.append(r)
        if len(batch) == args.update_batch:
            rewards, reward_loss, prediction_loss, oracle, predicted = redistributed_rewards(args, batch, tarr, tarr_opt, device)
            policy_loss, value_loss = ppo_update(args, batch, rewards, actor, critic, actor_opt, critic_opt, device)
            if predicted is None:
                oracle_mse = 0.0
                failed_oracle_mass = float(np.mean([r.oracle_credit.sum() for r in batch if not r.success])) if any(not r.success for r in batch) else 0.0
            else:
                failed = [i for i, r in enumerate(batch) if not r.success]
                oracle_mse = float(np.mean((predicted * np.asarray([r.success for r in batch])[:, None, None] - oracle) ** 2))
                failed_oracle_mass = float(np.mean([oracle[i].sum() for i in failed])) if failed else 0.0
            batch = []
        else:
            reward_loss = prediction_loss = policy_loss = value_loss = oracle_mse = failed_oracle_mass = 0.0
        rows.append({"episode": episode, "mode": args.mode, "return": r.terminal_return, "success": r.success, "length": len(r.obs), "max_progress": r.max_progress, "oracle_credit_mass": float(r.oracle_credit.sum()), "reward_loss": reward_loss, "prediction_loss": prediction_loss, "oracle_mse": oracle_mse, "failed_oracle_mass": failed_oracle_mass, "policy_loss": policy_loss, "value_loss": value_loss})
        if episode % args.log_every == 0:
            recent = rows[-args.log_every:]
            print(f"episode={episode} mode={args.mode} success={np.mean([x['success'] for x in recent]):.3f}", flush=True)
        if args.checkpoint_every and episode % args.checkpoint_every == 0:
            save_checkpoint(episode)
    env.close()
    save_checkpoint(args.episodes, final=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print(path, flush=True)


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("terminal", "uniform", "tarr"), required=True)
    # EPyMARL MAPPO default: 20,050,000 environment steps / 50-step horizon.
    p.add_argument("--episodes", type=int, default=401000)
    p.add_argument("--max-steps", type=int, default=50)
    p.add_argument("--update-batch", type=int, default=64)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--ambiguous", action="store_true")
    p.add_argument("--ambiguity", choices=("early", "mixed", "late"), default="mixed")
    p.add_argument("--n-agents", type=int, default=2); p.add_argument("--n-actions", type=int, default=6)
    p.add_argument("--hidden", type=int, default=128); p.add_argument("--rnn-layers", type=int, default=1)
    p.add_argument("--embedding", type=int, default=64); p.add_argument("--heads", type=int, default=4); p.add_argument("--depth", type=int, default=2)
    p.add_argument("--policy-lr", type=float, default=3e-4); p.add_argument("--value-lr", type=float, default=5e-4); p.add_argument("--tarr-lr", type=float, default=5e-4)
    p.add_argument("--gamma", type=float, default=0.99); p.add_argument("--gae-lambda", type=float, default=0.95); p.add_argument("--clip", type=float, default=0.2); p.add_argument("--entropy-coef", type=float, default=0.001); p.add_argument("--dynamic-coeff", type=float, default=0.05)
    p.add_argument("--log-every", type=int, default=500); p.add_argument("--output-dir", default="results/lbf_mappo_tarr")
    p.add_argument("--checkpoint-every", type=int, default=100000)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
