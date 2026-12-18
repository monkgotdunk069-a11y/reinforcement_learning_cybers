"""Train the DQN automated-defence agent on top of a trained detector.

    python train_defender.py                 # 150k steps (a few minutes on CPU)
    python train_defender.py --steps 20000   # quick smoke run
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from cybershield.baselines import DQNPolicy, run_episodes
from cybershield.defense_env import DefenseEnv
from cybershield.detector import DQNDetector
from cybershield.dqn import DQNAgent, DQNConfig, train_agent
from cybershield.experiment import DEFENDER_VAL_SEEDS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=150_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--name", default="defender", help="output file stem (use e.g. defender_s1 for extra seeds)")
    a = ap.parse_args()

    detector = DQNDetector.load(a.artifacts)
    env, val_env = DefenseEnv(detector), DefenseEnv(detector)
    cfg = DQNConfig(obs_dim=env.obs_dim, n_actions=env.n_actions, hidden=(128, 128), dueling=True, double=True,
                    gamma=0.97, lr=5e-4, batch_size=128, buffer_size=100_000, learning_starts=2_000,
                    target_update=1_000, eps_decay_steps=max(1, a.steps // 3), eps_end=0.05, seed=a.seed)
    agent = DQNAgent(cfg)

    def val_return(ag):  # held-out scenario seeds, greedy policy
        return float(np.mean([e["return"] for e in run_episodes(val_env, DQNPolicy(ag), DEFENDER_VAL_SEEDS)]))

    print(f"Training DQN defender for {a.steps} steps ...")
    hist = train_agent(env, agent, a.steps, reward_scale=0.25, eval_fn=val_return,
                       eval_every=max(1, a.steps // 15), seed=a.seed)
    agent.save(os.path.join(a.artifacts, f"{a.name}.pt"))
    with open(os.path.join(a.artifacts, f"{a.name}_history.json"), "w") as f:
        json.dump({"eval": [(int(s), float(v)) for s, v in hist["eval"]],
                   "episode_return": hist["episode_return"], "episode_step": hist["episode_step"],
                   "best_val_return": float(hist["best_score"]), "args": vars(a)}, f)
    print(f"Saved {a.name}.pt (best val return {hist['best_score']:.2f})")


if __name__ == "__main__":
    main()
