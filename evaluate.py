"""Full evaluation: detector (vs supervised baselines, stress tests, calibration) and defender
(vs hand-written policies, paired scenarios, 95 % CIs, per-attack-type behaviour).

    python evaluate.py              # writes results/*.png and results/summary.json
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cybershield.baselines import (AlwaysAllow, ArgmaxBlock, DQNPolicy, GaussianBayesDetector, OraclePolicy,
                                   RandomPolicy, run_episodes, tune_threshold_policy)
from cybershield.defense_env import ACTIONS, DefenseEnv
from cybershield.detector import DQNDetector
from cybershield.dqn import DQNAgent
from cybershield.experiment import (DEFENDER_TEST_SEEDS, DEFENDER_VAL_SEEDS, SEED_TEST, STRESS, fit_sklearn_baselines,
                                    importance_weights, make_eval_set, make_train_set, predict_cost_sensitive,
                                    train_priors)
from cybershield.metrics import classification_report, mean_ci, mean_reward, reliability
from cybershield.traffic import CLASSES, TEST_PRIORS, TrafficConfig


def eval_detector(det, art, out, train_steps):
    R = det.R
    W = importance_weights(TEST_PRIORS, train_priors())
    base = fit_sklearn_baselines(*make_train_set(det.scaler, train_steps, seed=77))
    summary, cms = {}, {}
    print("\n=== DETECTOR (n=20,000 per condition; true class priors) ===")
    print(f"{'condition':10s} {'model':34s} macroF1  det.rate  false-alarm  mean-reward")
    for cond, tcfg in STRESS.items():
        X, y = make_eval_set(det.scaler, tcfg, 20_000, SEED_TEST + 1)
        preds = {"DQN detector": det.agent.q_values(X).argmax(1),
                 "Gaussian-Bayes (knows generator)": GaussianBayesDetector().predict(
                     X * det.scaler.std + det.scaler.mean)}
        for k, m in base.items():
            preds[k] = m.predict(X)
            if k == "random-forest":
                preds["random-forest (cost-sensitive)"] = predict_cost_sensitive(m, X, R, W)
        summary[cond] = {}
        for k, p in preds.items():
            r = classification_report(y, p)
            r["mean_reward"] = mean_reward(y, p, R)
            summary[cond][k] = {kk: r[kk] for kk in ("macro_f1", "detection_rate", "false_alarm_rate", "mean_reward")}
            summary[cond][k]["per_class_recall"] = {c: r["per_class"][c]["recall"] for c in CLASSES}
            print(f"{cond:10s} {k:34s} {r['macro_f1']:.3f}    {r['detection_rate']:.3f}    "
                  f"{r['false_alarm_rate']:.3f}        {r['mean_reward']:.3f}")
            if cond == "test" and k == "DQN detector":
                cms["dqn"] = np.array(r["confusion"])
                dqn_report = r
        print()

    # calibration of the posterior recovered from Q-values
    X, y = make_eval_set(det.scaler, TrafficConfig(), 20_000, SEED_TEST + 1)
    p_att = 1.0 - det.posterior(X * det.scaler.std + det.scaler.mean)[:, 0]
    rows, ece = reliability(p_att, (y != 0).astype(float))
    summary["posterior_ece_attack"] = ece
    print(f"Posterior-from-Q calibration for P(attack): ECE = {ece:.3f}")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    cm = cms["dqn"].astype(float)
    cmn = cm / cm.sum(1, keepdims=True)
    im = ax[0].imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax[0].set_xticks(range(5), CLASSES, rotation=30)
    ax[0].set_yticks(range(5), CLASSES)
    ax[0].set_xlabel("predicted")
    ax[0].set_ylabel("true")
    ax[0].set_title("DQN detector - row-normalised confusion (test)")
    for i in range(5):
        for j in range(5):
            ax[0].text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center",
                       color="white" if cmn[i, j] > 0.5 else "black", fontsize=8)
    mp, of = [r[1] for r in rows], [r[2] for r in rows]
    ax[1].plot([0, 1], [0, 1], "--", color="gray", label="perfect")
    ax[1].plot(mp, of, "o-", label=f"posterior from Q (ECE {ece:.3f})")
    ax[1].set_xlabel("predicted P(attack)")
    ax[1].set_ylabel("observed frequency")
    ax[1].set_title("Reliability of recovered posterior")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, "detector_eval.png"), dpi=130)
    plt.close(fig)
    return summary


def eval_defender(det, art, out):
    env = DefenseEnv(det)
    agent = DQNAgent.load(os.path.join(art, "defender.pt"))
    thr = tune_threshold_policy(env, DEFENDER_VAL_SEEDS)           # tuned on VALIDATION seeds only
    policies = [AlwaysAllow(), RandomPolicy(0), ArgmaxBlock(), thr, DQNPolicy(agent), OraclePolicy()]
    bayes_env = DefenseEnv(GaussianBayesDetector())
    print("\n=== DEFENDER (200 held-out paired scenarios) ===")
    print(f"{'policy':44s} return (95% CI)       damage  collateral  compromises  attackers-mitigated  benign-mitigated")
    results, summary = {}, {}
    rows = [(p, env, "") for p in policies]
    rows.append((DQNPolicy(agent, "DQN defender + Bayes detector (mismatch)"), bayes_env, ""))
    for pol, e, _ in rows:
        eps = run_episodes(e, pol, DEFENDER_TEST_SEEDS)
        results[pol.name] = eps
        m, h = mean_ci([x["return"] for x in eps])
        agg = lambda k: float(np.mean([x[k] for x in eps]))
        am = sum(x["attackers_mitigated"] for x in eps) / max(sum(x["n_attackers"] for x in eps), 1)
        bm = sum(x["benign_mitigated"] for x in eps) / max(sum(x["n_benign"] for x in eps), 1)
        summary[pol.name] = {"return": m, "ci95": h, "damage": agg("damage"), "collateral": agg("collateral"),
                             "compromises": agg("compromises"), "attackers_mitigated": am, "benign_mitigated": bm}
        print(f"{pol.name:44s} {m:7.2f} ± {h:5.2f}   {agg('damage'):6.2f}  {agg('collateral'):9.2f}  "
              f"{agg('compromises'):10.2f}  {am:18.3f}  {bm:15.3f}")

    # paired comparison DQN vs tuned threshold (same scenario seeds)
    d = np.array([a["return"] - b["return"] for a, b in zip(results[DQNPolicy(agent).name], results[thr.name])])
    pm, ph = mean_ci(d)
    summary["paired_dqn_minus_threshold"] = {"mean": pm, "ci95": ph, "dqn_better_frac": float((d > 0).mean())}
    print(f"\nPaired DQN - tuned-threshold return: {pm:+.2f} ± {ph:.2f} (DQN better in {100 * (d > 0).mean():.0f}% of scenarios)")

    # robustness: same agent, drifted traffic (detector AND defender never saw drift)
    for cond in ("drift", "stealth50", "noisy"):
        e2 = DefenseEnv(det, traffic=STRESS[cond])
        for pol in (DQNPolicy(agent), thr, AlwaysAllow()):
            eps = run_episodes(e2, pol, DEFENDER_TEST_SEEDS[:100])
            m, h = mean_ci([x["return"] for x in eps])
            summary.setdefault("stress", {}).setdefault(cond, {})[pol.name] = {"return": m, "ci95": h}
            print(f"  stress={cond:9s} {pol.name:44s} {m:7.2f} ± {h:5.2f}")

    # what does the DQN actually do per true source type?
    am = sum(x["action_matrix"] for x in results[DQNPolicy(agent).name]).astype(float)
    amn = am / np.maximum(am.sum(1, keepdims=True), 1)
    summary["dqn_action_share_by_true_type"] = {CLASSES[i]: dict(zip(ACTIONS, amn[i].round(3).tolist())) for i in range(5)}
    print("\nDQN action share by TRUE source type (rows sum to 1):")
    print(f"{'':8s}" + "".join(f"{a:>12s}" for a in ACTIONS))
    for i in range(5):
        print(f"{CLASSES[i]:8s}" + "".join(f"{amn[i, j]:12.2f}" for j in range(4)))

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.35, 1]})
    names = list(results)
    means = [summary[n]["return"] for n in names]
    errs = [summary[n]["ci95"] for n in names]
    colors = ["#c0392b" if "DQN defender" in n or n == DQNPolicy(agent).name else "#7f8c8d" for n in names]
    ax[0].barh(range(len(names)), means, xerr=errs, color=colors)
    ax[0].set_yticks(range(len(names)), [n.replace(" (", "\n(") for n in names], fontsize=7.5)
    ax[0].invert_yaxis()
    ax[0].set_xlabel("mean episode return (higher = better, 95% CI)")
    ax[0].set_title("Automated defence, 200 held-out scenarios")
    im = ax[1].imshow(amn, cmap="Reds", vmin=0, vmax=1)
    ax[1].set_xticks(range(4), ACTIONS, rotation=25, fontsize=8)
    ax[1].set_yticks(range(5), [f"true: {c}" for c in CLASSES])
    ax[1].set_title("DQN actions by true source type")
    for i in range(5):
        for j in range(4):
            ax[1].text(j, i, f"{amn[i, j]:.2f}", ha="center", va="center",
                       color="white" if amn[i, j] > 0.5 else "black", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "defender_eval.png"), dpi=130)
    plt.close(fig)
    return summary


def plot_training(art, out):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for axis, name, title, ylabel in ((ax[0], "detector_report.json", "Detector: validation macro-F1", "macro-F1"),
                                      (ax[1], "defender_history.json", "Defender: validation return", "mean return")):
        p = os.path.join(art, name)
        if not os.path.exists(p):
            continue
        h = json.load(open(p))
        ev = np.array((h["history"]["eval"] if "history" in h else h["eval"]))
        axis.plot(ev[:, 0], ev[:, 1], "o-")
        axis.set_title(title)
        axis.set_xlabel("training steps")
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "training_curves.png"), dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    det = DQNDetector.load(a.artifacts)
    steps = json.load(open(os.path.join(a.artifacts, "detector_report.json")))["args"]["steps"]
    summary = {"detector": eval_detector(det, a.artifacts, a.out, steps)}
    if os.path.exists(os.path.join(a.artifacts, "defender.pt")):
        summary["defender"] = eval_defender(det, a.artifacts, a.out)
    plot_training(a.artifacts, a.out)
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1, default=float)
    print(f"\nWrote {a.out}/summary.json and plots.")


if __name__ == "__main__":
    main()
