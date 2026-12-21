"""Export verified online Alice and Bob episodes for the replay viewer.

Uses saved greedy evaluation arrays and, optionally, samples one failure from
the same checkpoint. This runs inference and environment replay, not training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/A_and_B"))
from alice_bob_support import build_models, load_environment, resolve_environment_source  # noqa: E402
from train_online_credit import ActorCritic, assign_credit, rollout  # noqa: E402

from visualisation.adapters.alice_bob import to_bundle  # noqa: E402


def read_greedy(verification_dir: Path) -> dict:
    with np.load(verification_dir / "greedy_episode.npz", allow_pickle=False) as saved:
        return {key: saved[key] for key in saved.files}


def export_one(verification_dir: Path, include_failure: bool, max_attempts: int) -> list[dict]:
    summary = json.loads((verification_dir / "summary.json").read_text())
    checkpoint_path = Path(summary["checkpoint"])
    if not checkpoint_path.is_file():
        checkpoint_path = verification_dir.parent / checkpoint_path.name
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    source = resolve_environment_source(config)
    actual_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    if actual_hash != config["env_sha256"] or summary["method"] != config["method"]:
        raise ValueError("checkpoint, verification summary, or environment source mismatch")
    method = summary["credit_source"]
    if method != config["method"]:
        raise ValueError("only model-scored verification episodes are supported")

    label = f"{method.upper() if method == 'stas' else 'TAR²'} · checkpoint {checkpoint['episode']}"
    identifier = f"alice_bob_{method}_ep{checkpoint['episode']}_seed{summary['sampled_evaluation_seed']}"
    common = {"checkpoint": str(checkpoint_path), "training_episode": int(checkpoint["episode"]),
              "training_seed": int(config["seed"]), "evaluation_seed": int(summary["sampled_evaluation_seed"]),
              "bootstrap_expert_steps": int(config["bootstrap_expert_steps"]),
              "bootstrap_reward_episodes": int(config["bootstrap_reward_episodes"]),
              "code_revision": config["git"], "evidence_source": "saved online reward model output"}
    saved = read_greedy(verification_dir)
    greedy = to_bundle(identifier=identifier + "_greedy", title=label + " · greedy success",
                       source=source, actions=saved["actions"], observed=saved["obs"],
                       states=saved["state"], event_codes=saved["event_diagnostic"],
                       credit=saved["credit"], method=method,
                       team_return=float(saved["terminal_return"]),
                       provenance={**common, "policy_source": "greedy checkpoint evaluation",
                                   "saved_episode": str(verification_dir / "greedy_episode.npz")})
    output = [greedy]
    if not include_failure:
        return output

    env_class = load_environment(source)
    policy = ActorCritic(config["hidden"])
    policy.load_state_dict(checkpoint["policy"])
    policy.eval()
    model = build_models(config["max_steps"])[method]
    model.load_state_dict(checkpoint["reward_model"])
    model.eval()
    generator = torch.Generator().manual_seed(summary["sampled_evaluation_seed"])
    failure = None
    for attempt in range(1, max_attempts + 1):
        episode = rollout(env_class, policy, config["max_steps"], greedy=False, generator=generator)
        if episode.terminal_return == 0:
            failure = episode
            break
    if failure is None:
        raise RuntimeError(f"no sampled failure in {max_attempts} episodes for {method}")
    torch.manual_seed(summary["sampled_evaluation_seed"] + 1)
    credit, _ = assign_credit([failure, failure], method, model, config["max_steps"])
    output.append(to_bundle(identifier=identifier + "_failure", title=label + " · sampled failure",
                            source=source, actions=failure.actions, observed=failure.obs,
                            states=failure.state, event_codes=failure.events,
                            credit=credit[0, :len(failure.actions)], method=method,
                            team_return=failure.terminal_return,
                            provenance={**common, "policy_source": "sampled checkpoint evaluation",
                                        "sample_index": attempt - 1,
                                        "credit_seed": summary["sampled_evaluation_seed"] + 1}))
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("verification_dirs", type=Path, nargs="+",
                        help="directories containing summary.json and greedy_episode.npz")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "visualisation/public/data")
    parser.add_argument("--skip-failures", action="store_true")
    parser.add_argument("--max-attempts", type=int, default=1000)
    args = parser.parse_args()
    if args.max_attempts < 1:
        parser.error("max-attempts must be positive")
    torch.set_num_threads(1)
    bundles = [bundle for folder in args.verification_dirs
               for bundle in export_one(folder, not args.skip_failures, args.max_attempts)]
    names = [bundle["id"] + ".json" for bundle in bundles]
    paths = [args.output_dir / name for name in names] + [args.output_dir / "index.json"]
    existing = [str(path) for path in paths if path.exists()]
    if existing:
        raise FileExistsError(f"refusing to overwrite viewer data: {existing}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for bundle, path in zip(bundles, paths):
        path.write_text(json.dumps(bundle, separators=(",", ":")) + "\n")
    index = [{"id": bundle["id"], "title": bundle["title"], "file": name,
              "method": bundle["evidence"][0]["name"], "steps": len(bundle["transitions"]),
              "team_return": bundle["team_return"]} for bundle, name in zip(bundles, names)]
    (args.output_dir / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    print(json.dumps(index, indent=2))


if __name__ == "__main__":
    main()
