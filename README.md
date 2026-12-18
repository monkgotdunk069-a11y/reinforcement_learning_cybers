# CyberShield-RL

**Stop the attack, not the users.**

CyberShield-RL is a teaching and research testbed for *learned* network defence. Two Deep Q-Networks (DQN) work together:

| Component | Question it answers | Learning problem |
|---|---|---|
| **Detector** | "What kind of traffic is this flow?" (normal, DoS, scan, credential attack, privilege escalation) | Contextual bandit, asymmetric costs |
| **Defender** | "Given what we know about this source, should we allow, throttle, block or divert it?" | Sequential decision problem (MDP) |

Everything runs on **simulated** traffic, so it is safe to experiment with and fully reproducible. It is **not** a production intrusion-detection system.

![Defender evaluation](results/defender_eval.png)

## Why this exists

Most intrusion-detection projects stop at "classify the flow". A real operator also has to decide *what to do*, and every response has a price: a blocked attacker saves money, a blocked customer loses it. This project makes that trade-off explicit and measurable, and it is honest about where reinforcement learning helps and where a simple rule does just as well (see [Results](#results)).

## Quick start

```powershell
cd cybershield-rl                   # run everything from this folder
pip install -r requirements.txt

python train_detector.py            # a few minutes on CPU, writes artifacts/detector*
python train_defender.py            # a few minutes on CPU, writes artifacts/defender*
python evaluate.py                  # tables + plots in results/
python -m streamlit run app.py      # interactive dashboard
python -m pytest -q                 # test suite
```

On Windows machines with an Application Control policy, `streamlit run app.py` can fail with "an Application Control policy has blocked this file" because it launches `streamlit.exe`. `python -m streamlit run app.py` avoids that. The same applies to `pytest`.

Add `--steps 8000` (detector) or `--steps 20000` (defender) for a quick smoke run.

## Results

All numbers are on held-out data, with seeds disjoint from training and validation (see the [documentation](docs/DOCUMENTATION.md#7-evaluation-protocol)). Defender return is a cost, so closer to zero is better.

**Defender, 200 held-out paired scenarios (mean return, 95% CI)**

| Policy | Return | Attack damage | Legit users disrupted |
|---|---|---|---|
| No defence | -139.3 ± 9.9 | 136.3 | 0.0 |
| Random actions | -56.3 ± 2.3 | 12.5 | 41.8 |
| Block whenever the detector says "attack" | -30.3 ± 4.0 | 21.7 | 7.3 |
| Threshold rule, tuned on validation scenarios | -25.4 ± 3.3 | 16.1 | 8.2 |
| **CyberShield DQN** | **-23.6 ± 2.3** | 10.8 | 10.6 |
| Oracle (reads true labels, not deployable) | -7.3 ± 1.0 | 6.4 | 0.0 |

**What this does and does not show.** The DQN removes about 83% of the cost of having no defence. Against the tuned threshold rule the paired difference is +1.8 ± 2.7, and the DQN wins in only 43% of scenarios, so **this simulator does not demonstrate an advantage over a well-tuned rule**. The DQN row above is the first of three training seeds; across all three the returns are -23.6, -24.2 and -27.0 (mean -24.9, versus -25.4 for the rule), so treat the DQN and the tuned rule as equivalent here. The gap to the oracle comes mostly from detector uncertainty on stealthy attacks. Details in the [documentation](docs/DOCUMENTATION.md#training-seed-variance).

**Detector, 20,000 held-out flows at realistic class frequencies**

| Model | Macro-F1 | Attacks caught | False alarms | Mean reward |
|---|---|---|---|---|
| DQN detector | 0.861 | 0.910 | 0.039 | 0.848 |
| Logistic regression | 0.891 | 0.908 | 0.043 | 0.855 |
| Random forest | 0.898 | 0.920 | 0.042 | 0.867 |
| Random forest, cost-sensitive | 0.900 | 0.899 | 0.030 | 0.865 |

The DQN matches logistic regression and trails random forest slightly. That is expected: classifying one flow at a time has no sequential structure, so RL brings no inherent advantage there.

## Repository map

```
cybershield/
  traffic.py       flow simulator, scaler, samplers
  ids_env.py       detector environment + reward matrix
  dqn.py           DQN (double, dueling, action masking) + training loop
  detector.py      inference wrapper, posterior recovery from Q-values
  defense_env.py   stateful attack/defence environment
  baselines.py     comparison policies and detectors
  nslkdd.py        optional loader for the real NSL-KDD dataset
  experiment.py    shared seeds, splits, supervised baselines
  metrics.py       classification metrics, confidence intervals, calibration
train_detector.py  train_defender.py  evaluate.py  seed_study.py
app.py             Streamlit dashboard
tests/             pytest suite (reward logic, leakage, masking, dashboard)
docs/DOCUMENTATION.md   full documentation
```

## Documentation

[docs/DOCUMENTATION.md](docs/DOCUMENTATION.md) covers the problem, the design decisions and their reasons, the full evaluation protocol, limitations, how to use and extend the project, and a glossary.

## Limitations in one paragraph

The traffic is synthetic; attackers follow fixed scripts and do not adapt; the cost numbers are illustrative, not measured from a real organisation; flows from one source are independent given its type. Conclusions apply to this simulator. To make claims about real networks, retrain the detector on real data (an NSL-KDD loader is included, tested only on a small hand-made file) and re-derive the cost model with the people who would operate the system.
