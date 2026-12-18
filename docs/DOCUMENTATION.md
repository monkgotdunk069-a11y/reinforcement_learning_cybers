# CyberShield-RL Documentation

> **Stop the attack, not the users.**

## Contents

1. [Purpose and motto](#1-purpose-and-motto)
2. [The problem and why it matters](#2-the-problem-and-why-it-matters)
3. [System overview](#3-system-overview)
4. [The detector](#4-the-detector)
5. [The defender](#5-the-defender)
6. [The simulated data](#6-the-simulated-data)
7. [Evaluation protocol](#7-evaluation-protocol)
8. [Results and what they mean](#8-results-and-what-they-mean)
9. [How to use it](#9-how-to-use-it)
10. [Reading the dashboard](#10-reading-the-dashboard)
11. [Limitations and threats to validity](#11-limitations-and-threats-to-validity)
12. [Where to take it next](#12-where-to-take-it-next)
13. [Glossary](#13-glossary)
14. [References](#14-references)

---

## 1. Purpose and motto

CyberShield-RL is a **learning and research testbed** that shows how reinforcement learning can be applied to two linked tasks in network security: recognising malicious traffic, and choosing a proportionate response to it.

The motto, *stop the attack, not the users*, states the design principle. A defence that stops every attack by blocking everyone is worthless. Every decision in this project is scored on **both** sides: harm that gets through, and harm done to legitimate users.

It is intended for:

- students learning DQN, reward design and honest evaluation on a concrete problem;
- researchers who want a small, reproducible environment for comparing response policies and cost assumptions;
- anyone who wants a template for plugging a real detector into a learned response policy.

It is **not** intended for protecting a live network. See [section 11](#11-limitations-and-threats-to-validity).

## 2. The problem and why it matters

An intrusion-detection system (IDS) sees a stream of network flows. Two separate difficulties follow.

**Detection is imperfect.** Attacks differ in how loud they are. A flood is obvious; a patient privilege-escalation attempt can look like normal traffic. Some legitimate traffic (a flash crowd after a product launch) looks like an attack. Any detector will make both kinds of error.

**Response is a trade-off under that uncertainty.** Once a flow looks suspicious, the operator can ignore it, throttle it, block it, or divert it to a sandbox. Each option has a different cost depending on whether the source is actually hostile:

| If you... | and the source is an attacker | and the source is a legitimate user |
|---|---|---|
| Allow | attack continues, damage grows each tick | no cost |
| Rate-limit | damage cut to 35%, but a break-in is only slowed | small, reversible cost |
| Block | attack stops | ongoing loss for the rest of the incident |
| Honeypot | damage cut to 10%, set-up cost, only 2 slots | moderate cost |

Because attackers keep acting while you hesitate, and blocked users keep losing service, the right action depends on timing and on accumulated evidence. That is a **sequential decision problem under uncertainty**, which is the setting reinforcement learning was designed for.

**Why not just use a rule?** A threshold rule ("block above 80% attack probability") is simple, auditable and often strong. This project keeps that rule as a serious baseline, tunes it fairly, and reports honestly when the learned policy does not beat it.

## 3. System overview

```
 network flow (13 statistics)
        |
        v
 +-----------------+      attack probability      +------------------+      ALLOW
 |  Detector DQN   | ---------------------------> |  Defender DQN    | ---> RATE_LIMIT
 |  5 classes      |   per flow and per source    |  picks a response|      BLOCK
 +-----------------+                              +------------------+      HONEYPOT
                                                          ^   |
                                  damage, compromises,    |   v
                                  next source        +------------------+
                                                     |  Network world   |
                                                     |  (attackers keep |
                                                     |   acting)        |
                                                     +------------------+
```

**Detector.** Reads one flow and outputs a Q-value for each of five labels. The Q-values are converted to class probabilities (section 4.3).

**Defender.** Sees one source at a time. Its observation holds the detector's verdict on the latest flow, a running summary of everything seen from that source, and a few global signals (time, compromised hosts, free honeypot capacity, recent damage). It picks one of four responses.

**World.** Several sources are active at once. Every tick, each unmitigated attacker does damage. A credential attacker slowly gains a foothold and, if left alone long enough, compromises a host. Blocked legitimate sources keep costing the business every tick.

## 4. The detector

### 4.1 Formulation: a contextual bandit

At each step the agent sees a flow `x`, predicts a class `a`, and receives reward `R[true, a]`. The next flow is drawn independently of the prediction. There is no state carried forward, so the discount factor is **gamma = 0**, and Q(x, a) is simply the expected immediate reward E[R(y, a) | x].

This matters for how to read the results. With gamma = 0 a DQN is supervised learning with a cost matrix. We therefore compare it with supervised models and do not expect RL to win. The project is honest about this rather than dressing detection up as a sequential problem.

### 4.2 The reward matrix

Rewards encode asymmetric security costs (`default_reward_matrix` in `cybershield/ids_env.py`):

| Outcome | Reward |
|---|---|
| Correct class | +1 |
| Attack called normal (missed intrusion) | -2 |
| Normal called attack (false alarm) | -1 |
| Attack called the wrong attack type | -0.5 (it was at least flagged) |

### 4.3 From Q-values to probabilities

With gamma = 0 and an ideal estimator, `q = R^T p`, where `p` is the class posterior. The reward matrix is invertible, so the detector recovers `p = (R^T)^-1 q`, clips tiny negatives caused by estimation noise, and renormalises. The defender uses these probabilities as input.

This only holds if Q estimates the conditional **mean** reward, which is why the detector is trained with mean-squared error rather than Huber loss. Calibration is not guaranteed; the dashboard shows a reliability curve (the recovered probabilities over-state attack risk in the 20 to 60% range, calibration error about 0.087).

### 4.4 A bug worth learning from: prior shift

Rare attacks are oversampled during training so the agent sees enough of them. The first version trained on this re-balanced mix but was evaluated on realistic frequencies. Result: the detector over-flagged (false-alarm rate 0.089 versus 0.044 for a random forest), because it maximised reward under the *wrong* class mix.

Hypotheses ruled out by ablation before finding the cause: Huber vs MSE loss, and learning-rate decay (neither fixed it). The fix is **importance weighting**: multiply each reward by `w_y = pi_deploy(y) / pi_train(y)`. The weight is positive and depends only on the true class, so the best action is unchanged by the extra factor and the posterior renormalisation absorbs it. False alarms fell to 0.039. A regression test (`test_importance_weights_restore_deployment_expected_reward`) guards it.

The supervised baselines receive the same correction (the "cost-sensitive" random forest) so the comparison is fair.

### 4.5 Training configuration

| Setting | Value |
|---|---|
| Network | MLP 13 -> 128 -> 128 -> 5, dueling head |
| Discount | 0 |
| Loss | Mean squared error |
| Optimiser | Adam, learning rate 1e-3 decaying linearly to 1e-5 |
| Batch / steps | 128 / 60,000 |
| Exploration | epsilon 1.0 -> 0.05 over the first 15,000 steps |
| Model selection | best validation macro-F1 out of 12 checkpoints |

## 5. The defender

### 5.1 Formulation

A Markov decision process with episodes of **80 ticks**, **6 to 10 sources**, about **40% attackers**. At each tick one source is shown (DoS sources twice as often, because they are noisy).

**Actions** (4): `ALLOW`, `RATE_LIMIT`, `BLOCK`, `HONEYPOT`. The honeypot has two slots per episode; when they are used up the action is **masked**, both when acting and when computing the bootstrap target.

**Observation** (17 numbers):

| Index | Meaning |
|---|---|
| 0-4 | Detector probabilities for the latest flow from this source |
| 5-9 | Running (exponentially weighted) probabilities for this source |
| 10 | How many times this source has been seen (capped at 10, scaled) |
| 11 | Source is currently rate-limited |
| 12 | Fraction of the episode elapsed |
| 13 | Hosts compromised so far (capped at 3, scaled) |
| 14 | Fraction of honeypot slots free |
| 15 | Fraction of sources still undecided |
| 16 | Damage in the previous tick (capped, scaled) |

The agent never sees the true label. Features 13 and 16 are plausible telemetry (a compromise alert, a load alarm) that does not say *which* source is responsible.

**Reward** (always a cost, so returns are negative and closer to zero is better):

```
reward = - attack damage this tick
         - cost of disrupting legitimate users this tick
         - cost of the chosen action
         - 4.0 once, when a credential attack compromises a host
```

| Quantity | Value |
|---|---|
| Damage per tick, unmitigated | DoS 0.6, probe 0.1, credential attack 0.7 (after compromise), privilege attack 0.8 |
| Damage multiplier | rate-limited 0.35, honeypot 0.10, blocked 0 |
| Legit-user cost per tick | rate-limited 0.02, blocked 0.15, honeypot 0.05 |
| Action cost | allow 0, rate-limit 0.01, block 0.03, honeypot 0.25 |
| Compromise | progress 0.12 per unmitigated tick (about 9 ticks), reduced by rate-limiting |

Blocking a legitimate source is **not a one-off**: it costs 0.15 every remaining tick. That is what makes over-blocking genuinely expensive.

These numbers are illustrative. They are the most important assumption in the project; see [section 12](#12-where-to-take-it-next) for how to test their influence.

### 5.2 Training configuration

| Setting | Value |
|---|---|
| Network | MLP 17 -> 128 -> 128 -> 4, dueling, Double DQN |
| Discount | 0.97 |
| Loss | Huber |
| Optimiser | Adam, learning rate 5e-4 |
| Batch / buffer | 128 / 100,000 transitions |
| Target network | hard update every 1,000 gradient steps |
| Reward scale | 0.25 (shown back in true units in the dashboard) |
| Exploration | epsilon 1.0 -> 0.05 over the first 50,000 steps |
| Steps | 150,000 |
| Model selection | best mean return on 40 validation scenarios, checked 15 times |

Episodes end by time (tick 80) or when no undecided source remains. Time is part of the observation, so the end of the episode is a true terminal state and bootstrapping stops there.

## 6. The simulated data

Flows are drawn from class-conditional Gaussians over 13 features (packet rate, SYN ratio, failed logins, distinct ports and hosts, payload entropy, privileged operations, and so on). Five classes follow the KDD'99 / NSL-KDD taxonomy: `normal`, `dos`, `probe`, `r2l` (remote-to-local, here credential attacks), `u2r` (user-to-root, here privilege escalation and data theft).

Two features keep the task from being trivially separable:

- **Stealthy attacks.** 20% of attack flows are blended 45 to 85% toward normal statistics. In the defender, a stealthy attacker stays stealthy for the whole episode.
- **Hard negatives.** 5% of legitimate flows are blended 30 to 60% toward an attack class (a flash crowd, a backup job). In the defender, about 12% of legitimate sources behave this way.

Realistic class frequencies are skewed: 70% normal, 14% DoS, 8% probe, 6% r2l, 2% u2r.

**Stress conditions** never seen in training: `drift` (all feature means shifted, simulating a different network), `stealth50` (half of attacks stealthy), `noisy` (40% more measurement noise).

**Real data.** `cybershield/nslkdd.py` loads NSL-KDD (`train_detector.py --data nslkdd --train-file ... --test-file ...`). Nothing is downloaded automatically. The loader fits all vocabularies and scaling on the training file only. It was verified against a small hand-made file in the official layout, not against the official files, so check row and class counts on your copy. The defender still uses the simulator.

## 7. Evaluation protocol

**Seeds are disjoint by design** (`cybershield/experiment.py`):

| Purpose | Seeds |
|---|---|
| Scaler fit | 1000 |
| Detector validation / test | 2000 / 3000 |
| Defender validation (40 scenarios) | 10000-10039 |
| Defender test (200 scenarios) | 20000-20199 |

**Leakage checks.** A test asserts no identical feature row appears across train, validation and test sets. The scaler is fitted on training data only; the drift test deliberately uses the same scaler, so the shift is visible rather than normalised away.

**Baselines.** Detector: logistic regression, random forest, class-balanced random forest, and a cost-sensitive random forest with the same prior correction as the DQN, all trained on the same number of examples. Defender: no defence, random valid actions, block-on-detection, a two-threshold rule whose thresholds are **grid-searched on the validation scenarios** (so the baseline is tuned, not a strawman), and an oracle that reads true labels.

**Paired scenarios.** All defender policies are run on the same 200 scenario seeds, so differences are measured within each scenario and confidence intervals reflect that pairing.

**Metrics.** Detector: macro-F1, detection rate (attack versus normal), false-alarm rate, mean reward under the same reward matrix, calibration error. Defender: mean return with 95% confidence interval, split into attack damage, legitimate-user disruption and other costs.

## 8. Results and what they mean

**Defender, 200 held-out scenarios**

| Policy | Return (95% CI) | Attack damage | Legit disruption | Compromises / episode |
|---|---|---|---|---|
| No defence | -139.3 ± 9.9 | 136.3 | 0.0 | 0.74 |
| Random actions | -56.3 ± 2.3 | 12.5 | 41.8 | 0.34 |
| Block on detection | -30.3 ± 4.0 | 21.7 | 7.3 | 0.30 |
| Tuned threshold rule | -25.4 ± 3.3 | 16.1 | 8.2 | 0.24 |
| **CyberShield DQN** | **-23.6 ± 2.3** | 10.8 | 10.6 | 0.36 |
| Oracle | -7.3 ± 1.0 | 6.4 | 0.0 | 0.18 |

Paired DQN minus tuned threshold: **+1.77 ± 2.72**, DQN better in 43% of scenarios.

How to read this:

1. **Any sensible defence is vastly better than none.** The DQN removes about 83% of the cost of no defence.
2. **The DQN is not shown to beat a well-tuned rule.** The interval includes zero. It does trade differently: less attack damage (10.8 versus 16.1) for more disruption of legitimate users (10.6 versus 8.2). Whether that trade is good depends entirely on the cost numbers in section 5.1.
3. **The gap to the oracle is mostly detector uncertainty.** Credential and privilege attacks receive mostly `RATE_LIMIT` (56 to 57%), which slows but does not stop a break-in. The DQN's compromise rate (0.36 per episode) is *worse* than the threshold rule's (0.24).
4. **Under stress** (100 scenarios each, conditions never seen in training) the DQN is somewhat ahead of the rule with noisier measurements (-27.2 ± 3.5 versus -32.6 ± 3.5; the unpaired intervals only just separate), level under traffic drift (-22.3 versus -23.9), and slightly behind with 50% stealthy attacks (-24.3 versus -23.6). Treat these as indications, not findings.

**Detector, 20,000 held-out flows**

| Model | Macro-F1 | Attacks caught | False alarms | Mean reward |
|---|---|---|---|---|
| DQN detector | 0.861 | 0.910 | 0.039 | 0.848 |
| Logistic regression | 0.891 | 0.908 | 0.043 | 0.855 |
| Random forest | 0.898 | 0.920 | 0.042 | 0.867 |
| Random forest, cost-sensitive | 0.900 | 0.899 | 0.030 | 0.865 |

Per-class weaknesses of the DQN detector: 28% of `u2r` flows are called normal (recall 0.65) and 14% of `r2l` flows (recall 0.78). With 50% stealthy attacks every model degrades to a mean reward of 0.73 to 0.76.

### Training-seed variance

The defender was trained three times with different seeds (0, 1, 2) and each model was evaluated on the same 200 held-out scenarios (`seed_study.py`, results in `results/seed_study.json`).

| Training seed | Return (95% CI) | Paired vs tuned threshold | Compromises / episode | Legit sources cut off |
|---|---|---|---|---|
| 0 (the model used elsewhere) | -23.6 ± 2.3 | +1.8 ± 2.7 | 0.36 | 44% |
| 1 | -24.2 ± 2.1 | +1.2 ± 2.8 | 0.35 | 43% |
| 2 | -27.0 ± 2.2 | -1.7 ± 3.0 | 0.33 | 67% |
| Tuned threshold rule | -25.4 ± 3.3 | - | 0.24 | 18% |

What this tells us:

- **Mean over seeds is -24.9, versus -25.4 for the rule.** The learned policy and the tuned rule are statistically indistinguishable here. The headline -23.6 elsewhere in this document is the first seed that was run, and it happens to be the best of the three; the mean is the fairer summary.
- **The seed-to-seed spread (3.4) is bigger than the evaluation error bars.** One training run is not enough to rank policies this close.
- **Seeds learn different risk postures at similar return.** Seed 2 cuts off 67% of legitimate sources by the end of an episode, against 43 to 44% for the others, because it blocks more readily when uncertain. A single return number hides that difference, which matters if blocking a real user is costlier than the model assumes.
- **All three DQNs have more compromises than the rule** (0.33 to 0.36 versus 0.24 per episode). They trade breaches for lower damage elsewhere, which may not be the trade an operator wants.

The honest summary is that, in this simulator, the DQN defender **matches** a well-tuned two-threshold rule and clearly beats naive or no defence. It does not demonstrate superiority. A stronger claim would need more seeds, a larger or different scenario distribution, or a setting where a fixed rule is hard to write (for example many interacting response options).

## 9. How to use it

### Install

```powershell
pip install -r requirements.txt
```

Tested with Python 3.14, PyTorch 2.13, NumPy 2.4, scikit-learn 1.8, Streamlit 1.55, Altair 6.

### Train and evaluate

```powershell
python train_detector.py                          # writes artifacts/detector*.pt, scaler, report
python train_defender.py                          # writes artifacts/defender.pt, history
python evaluate.py                                # results/summary.json and plots
python train_defender.py --seed 1 --name defender_s1   # extra seeds
python seed_study.py                              # compare seeds on the same test scenarios
```

### Use the trained models from Python

```python
from cybershield import DQNDetector, DefenseEnv, DQNAgent
from cybershield.baselines import DQNPolicy, run_episodes

det = DQNDetector.load("artifacts")
agent = DQNAgent.load("artifacts/defender.pt")
episodes = run_episodes(DefenseEnv(det), DQNPolicy(agent), seeds=range(20000, 20010))
print([round(e["return"], 1) for e in episodes])
```

### Change the assumptions

Costs and scenario shape live in `DefenseConfig` (`cybershield/defense_env.py`). For example, to make a blocked customer twice as expensive:

```python
from cybershield.defense_env import DefenseConfig, DefenseEnv
cfg = DefenseConfig(collateral=(0.0, 0.02, 0.30, 0.10))
env = DefenseEnv(det, cfg)
```

Retrain the defender on the changed environment before drawing conclusions; a policy trained under one cost model is not valid under another.

### Plug in a different detector

`DefenseEnv` needs any object with `probs_one(raw_flow) -> 5 probabilities`. `GaussianBayesDetector` in `baselines.py` is a worked example. That is the seam for real-data detectors.

### Run the tests

```powershell
python -m pytest -q
```

They cover the reward logic of both environments, action masking, the importance-weight correction, absence of train/test overlap, the DQN on a toy problem, model save/load, the NSL-KDD loader, and a headless run of the dashboard through every policy and condition.

## 10. Reading the dashboard

Start it from the `cybershield-rl` folder with `python -m streamlit run app.py` (the `-m` form avoids `streamlit.exe`, which some Windows policies block).

- **Overview.** What the system is, the four responses and their costs, and the headline numbers read directly from `results/summary.json`.
- **Scenario walkthrough.** Pick a scenario seed, a network condition and a policy. It describes the situation in words, draws every decision on a per-source timeline (a black cross marks a mistake), shows where the cost came from, compares all policies on the same scenario, and has a **decision inspector**: step through decisions to see what the detector believed and how much worse each alternative action was expected to be. Seeds 20000 to 20199 are the held-out evaluation scenarios.
- **Policy comparison.** Returns with confidence intervals, cost breakdown, the damage-versus-disruption trade-off, what the DQN does for each type of source, robustness under stress, and seed variance.
- **Detector diagnostics.** What each traffic type looks like, the confusion matrix, calibration, and comparison with supervised models.
- **Flow inspector.** Generate one flow, vary its stealth, and see how the detector's answer and the unusual features change.

## 11. Limitations and threats to validity

- **Synthetic traffic.** Every result describes the simulator. Real traffic has correlations, protocols and drift that this generator lacks. Sommer and Paxson's well-known critique of machine learning for intrusion detection applies fully.
- **Scripted attackers.** Attackers do not adapt to the defence. A learned defender would be probed and evaded by adaptive adversaries; that is not modelled.
- **Independent flows per source.** Repeated flows from one source are independent given its type (plus a fixed stealth level), which makes accumulated evidence more informative than it would be in practice.
- **Invented costs.** The relative cost of a blocked user, a compromised host and a honeypot slot is the dominant assumption. Different numbers change which policy is best.
- **Selection effects.** Checkpoints are selected on validation scenarios; the threshold baseline is tuned on the same scenarios. Both are fair to each other, but validation scores are optimistic and only the 200 test scenarios are clean.
- **Training variance.** One training run is one sample from a noisy process. Three seeds were run (see the seed study in section 8), which is enough to show the spread but not to estimate it precisely.
- **Uncertainty in the detector numbers.** The detector test set has 20,000 flows but only about 400 are `u2r`, so per-class figures for that class are imprecise.
- **Not a security product.** No hardening, no latency analysis, no integration with real enforcement points.

## 12. Where to take it next

Suggested directions, roughly in order of how much they would strengthen the work:

1. **Cost sensitivity.** Sweep the legit-user cost and the compromise penalty. At what cost ratio does the DQN overtake the rule, or lose to it? This is the question an operator would actually ask.
2. **More seeds and a bigger test set.** Report the DQN as a distribution over 10 training seeds.
3. **Real detector input.** Train the detector on NSL-KDD or a newer flow dataset such as CIC-IDS2017 (check its known labelling issues first), then feed its probabilities to the defender.
4. **Correlated, adaptive attackers.** Let attackers change tactics when blocked or throttled, and train the defender against them.
5. **Better use of history.** Give the defender a recurrent network or a longer per-source history instead of one exponentially weighted summary.
6. **Explain the policy.** Compare the learned policy with a small decision tree distilled from it to see whether it has found something a human rule missed.
7. **Safer exploration.** Study what constraints (never block more than N sources) cost in return.

Questions a reviewer should be able to answer after reading this project: Who would operate this? What do they lose when it is wrong? Why is the learned policy better than a rule, and how would you know?

## 13. Glossary

- **Contextual bandit.** A decision problem with context but no consequences for future states.
- **DQN.** Deep Q-Network: a neural network that estimates the expected total future reward of each action.
- **Double DQN.** Uses the online network to choose the next action and the target network to value it, reducing over-estimation.
- **Dueling head.** Splits the network output into a state value and per-action advantages.
- **Action mask.** Marks actions that are currently impossible so they are never chosen or used in targets.
- **Episode / tick.** One simulated scenario / one time step within it.
- **Return.** Sum of rewards over an episode (here, negative costs).
- **Oracle.** A policy that reads the true labels. An upper bound that cannot be deployed.
- **Prior shift.** Training and deployment having different class frequencies.
- **Importance weight.** A factor that re-weights training examples to mimic the deployment distribution.
- **Calibration (ECE).** Whether a predicted 70% really corresponds to 70% observed; expected calibration error averages the gap.
- **Paired comparison.** Comparing two methods on the same scenarios and analysing the per-scenario differences.
- **Stealthy attack.** An attack whose traffic statistics resemble normal traffic.
- **Honeypot.** A decoy system that traps and observes an attacker.

## 14. References

Please verify bibliographic details before citing them in a report.

- Mnih, V. et al. (2015). Human-level control through deep reinforcement learning. *Nature* 518.
- van Hasselt, H., Guez, A., Silver, D. (2016). Deep reinforcement learning with Double Q-learning. *AAAI*.
- Wang, Z. et al. (2016). Dueling network architectures for deep reinforcement learning. *ICML*.
- Tavallaee, M., Bagheri, E., Lu, W., Ghorbani, A. (2009). A detailed analysis of the KDD CUP 99 data set. *IEEE CISDA* (introduces NSL-KDD).
- Sommer, R., Paxson, V. (2010). Outside the closed world: On using machine learning for network intrusion detection. *IEEE Symposium on Security and Privacy*.
