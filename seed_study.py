"""Variance across defender training seeds, evaluated on the SAME 200 held-out paired scenarios.

    python train_defender.py --seed 1 --name defender_s1
    python train_defender.py --seed 2 --name defender_s2
    python seed_study.py
"""
import glob
import json
import os
import re

import numpy as np

from cybershield.baselines import DQNPolicy, ThresholdPolicy, run_episodes
from cybershield.defense_env import DefenseEnv
from cybershield.detector import DQNDetector
from cybershield.dqn import DQNAgent
from cybershield.experiment import DEFENDER_TEST_SEEDS
from cybershield.metrics import mean_ci

ART = "artifacts"
det = DQNDetector.load(ART)
env = DefenseEnv(det)
summary = json.load(open("results/summary.json"))["defender"]
thr_name = next(k for k in summary if k.startswith("threshold("))
m = re.match(r"threshold\(block>=([\d.]+), limit>=([\d.]+)\)", thr_name)
thr = run_episodes(env, ThresholdPolicy(float(m.group(1)), float(m.group(2))), DEFENDER_TEST_SEEDS)
thr_ret = np.array([e["return"] for e in thr])

out = {"threshold": {"return": float(thr_ret.mean())}, "agents": {}}
print(f"{'agent':14s} return (95% CI)      paired vs tuned threshold    compromises  benign-mitigated")
print(f"{'threshold':14s} {thr_ret.mean():7.2f} ± {mean_ci(thr_ret)[1]:.2f}")
for path in sorted(glob.glob(os.path.join(ART, "defender*.pt"))):
    name = os.path.basename(path)[:-3]
    eps = run_episodes(env, DQNPolicy(DQNAgent.load(path)), DEFENDER_TEST_SEEDS)
    r = np.array([e["return"] for e in eps])
    d = r - thr_ret
    pm, ph = mean_ci(d)
    comp = float(np.mean([e["compromises"] for e in eps]))
    bm = sum(e["benign_mitigated"] for e in eps) / sum(e["n_benign"] for e in eps)
    out["agents"][name] = {"return": float(r.mean()), "ci95": mean_ci(r)[1], "paired_vs_threshold": pm,
                           "paired_ci95": ph, "compromises": comp, "benign_mitigated": bm}
    print(f"{name:14s} {r.mean():7.2f} ± {mean_ci(r)[1]:.2f}   {pm:+6.2f} ± {ph:.2f}                 {comp:.2f}        {bm:.3f}")
rets = [v["return"] for v in out["agents"].values()]
print(f"\nAcross {len(rets)} training seeds: mean {np.mean(rets):.2f}, min {np.min(rets):.2f}, max {np.max(rets):.2f}")
json.dump(out, open("results/seed_study.json", "w"), indent=1)
