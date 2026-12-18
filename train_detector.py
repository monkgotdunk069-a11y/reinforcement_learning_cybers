"""Train the DQN intrusion detector.

    python train_detector.py                       # synthetic simulator (default)
    python train_detector.py --steps 8000          # quick smoke run
    python train_detector.py --data nslkdd --train-file KDDTrain+.txt --test-file KDDTest+.txt
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from cybershield.detector import DQNDetector
from cybershield.dqn import DQNAgent, DQNConfig, train_agent
from cybershield.experiment import (SEED_TEST, SEED_VAL, fit_scaler, fit_sklearn_baselines, importance_weights,
                                    make_eval_set, make_train_set, predict_cost_sensitive, train_priors)
from cybershield.ids_env import IDSEnv, default_reward_matrix
from cybershield.metrics import classification_report, mean_reward
from cybershield.traffic import TEST_PRIORS, ArraySampler, Scaler, SyntheticSampler, TrafficConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=60_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", choices=["synthetic", "nslkdd"], default="synthetic")
    ap.add_argument("--train-file")
    ap.add_argument("--test-file")
    ap.add_argument("--out", default="artifacts")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    R = default_reward_matrix()

    if a.data == "synthetic":
        scaler = fit_scaler()
        sampler = SyntheticSampler(train_priors(), TrafficConfig(), scaler)
        Xv, yv = make_eval_set(scaler, TrafficConfig(), 10_000, SEED_VAL)
        Xt, yt = make_eval_set(scaler, TrafficConfig(), 20_000, SEED_TEST)
        name = "detector"
        base_train = make_train_set(scaler, a.steps, seed=a.seed + 77)
    else:
        from cybershield.nslkdd import load_nslkdd
        X_tr, y_tr, Xt, yt, _ = load_nslkdd(a.train_file, a.test_file)
        # hold out 15 % of the TRAIN file for model selection; KDDTest+ stays untouched until the end
        rng = np.random.default_rng(a.seed)
        perm = rng.permutation(len(X_tr))
        cut = int(0.85 * len(perm))
        tr_idx, va_idx = perm[:cut], perm[cut:]
        Xv, yv = X_tr[va_idx], y_tr[va_idx]
        sampler = ArraySampler(X_tr[tr_idx], y_tr[tr_idx], class_power=0.5)
        scaler = Scaler(np.zeros(X_tr.shape[1], np.float32), np.ones(X_tr.shape[1], np.float32))
        name = "detector_nslkdd"
        base_train = (X_tr[tr_idx], y_tr[tr_idx])

    # Training re-balances rare classes; importance weights restore the deployment-optimal decision rule.
    # (Skipping this made the detector over-flag: false-alarm rate 0.09 vs 0.045 in our ablation.)
    if a.data == "synthetic":
        deploy = TEST_PRIORS
    else:
        deploy = np.bincount(y_tr[tr_idx], minlength=sampler.n_classes) / len(tr_idx)
    W = importance_weights(deploy, sampler.priors if a.data == "synthetic" else sampler.p)
    env = IDSEnv(sampler, episode_len=256, reward_matrix=R, class_weights=W)
    cfg = DQNConfig(obs_dim=sampler.obs_dim, n_actions=sampler.n_classes, hidden=(128, 128), dueling=True,
                    gamma=0.0,          # contextual bandit (see ids_env.py)
                    loss="mse",         # Q must equal the conditional MEAN reward for posterior recovery
                    lr=1e-3, lr_final=1e-5, lr_decay_steps=a.steps,
                    batch_size=128, learning_starts=2_000, eps_decay_steps=max(1, a.steps // 4),
                    eps_end=0.05, seed=a.seed)
    agent = DQNAgent(cfg)

    def val_macro_f1(ag):
        return classification_report(yv, ag.q_values(Xv).argmax(1))["macro_f1"]

    print(f"Training DQN detector ({a.data}) for {a.steps} steps ...")
    hist = train_agent(env, agent, a.steps, reward_scale=1.0, eval_fn=val_macro_f1,
                       eval_every=max(1, a.steps // 12), seed=a.seed)

    det = DQNDetector(agent, scaler, R)
    det.save(a.out, name)

    rep = {"val": classification_report(yv, det.agent.q_values(Xv).argmax(1)),
           "test": classification_report(yt, det.agent.q_values(Xt).argmax(1))}
    rep["val"]["mean_reward"] = mean_reward(yv, det.agent.q_values(Xv).argmax(1), R)
    rep["test"]["mean_reward"] = mean_reward(yt, det.agent.q_values(Xt).argmax(1), R)

    print("\nBaselines on the same test set (trained on the same amount of data):")
    base = fit_sklearn_baselines(*base_train, seed=a.seed)
    rep["baselines"] = {}
    for k, m in base.items():
        p = m.predict(Xt)
        rep["baselines"][k] = {**classification_report(yt, p), "mean_reward": mean_reward(yt, p, R)}
        if k == "random-forest":     # same decision theory as the DQN: prior correction + cost-sensitive argmax
            p = predict_cost_sensitive(m, Xt, R, W)
            rep["baselines"]["random-forest (cost-sensitive)"] = {
                **classification_report(yt, p), "mean_reward": mean_reward(yt, p, R)}
    print(f"{'model':28s} macro-F1  det.rate  false-alarm  mean-reward")
    row = lambda n, r: print(f"{n:28s} {r['macro_f1']:.3f}    {r['detection_rate']:.3f}    {r['false_alarm_rate']:.3f}"
                             f"        {r['mean_reward']:.3f}")
    row("DQN detector", rep["test"])
    for k, v in rep["baselines"].items():
        row(k, v)

    hist["eval"] = [(int(s), float(v)) for s, v in hist["eval"]]
    with open(os.path.join(a.out, f"{name}_report.json"), "w") as f:
        json.dump({"report": rep, "history": {"eval": hist["eval"], "loss": hist["loss"]}, "args": vars(a)}, f)
    print(f"\nSaved {name} to {a.out}/")


if __name__ == "__main__":
    main()
