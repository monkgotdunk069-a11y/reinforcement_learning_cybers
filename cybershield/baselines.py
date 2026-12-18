"""Reference policies/detectors the DQN must beat to justify its complexity.

Defence policies have the signature ``policy(obs, mask, env) -> action``.
"""
from __future__ import annotations

import itertools

import numpy as np

from .defense_env import ALLOW, BLOCK, HONEYPOT, RATE_LIMIT, DefenseEnv
from .traffic import _MU, _SD, TEST_PRIORS

CUR, EMA = slice(0, 5), slice(5, 10)


# ----------------------------------------------------------------- defenders
class AlwaysAllow:
    name = "always-allow (no defence)"

    def __call__(self, obs, mask, env):
        return ALLOW


class RandomPolicy:
    name = "random (valid actions)"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def __call__(self, obs, mask, env):
        return int(self.rng.choice(np.flatnonzero(mask)))


class ArgmaxBlock:
    """Classic IPS: block whenever the detector's top class for this flow is not 'normal'."""
    name = "detector-argmax -> block"

    def __call__(self, obs, mask, env):
        return BLOCK if int(np.argmax(obs[CUR])) != 0 else ALLOW


class ThresholdPolicy:
    """Two-threshold rule on the per-source attack probability (1 - P(normal))."""

    def __init__(self, t_block: float = 0.85, t_limit: float = 0.5):
        self.t_block, self.t_limit = t_block, t_limit
        self.name = f"threshold(block>={t_block:.2f}, limit>={t_limit:.2f})"

    def __call__(self, obs, mask, env):
        p_att = 1.0 - float(obs[EMA][0])
        if p_att >= self.t_block:
            return BLOCK
        if p_att >= self.t_limit:
            return RATE_LIMIT
        return ALLOW


class OraclePolicy:
    """Uses ground truth (not deployable): blocks every attacker the first time it is seen."""
    name = "oracle (true labels)"

    def __call__(self, obs, mask, env):
        return BLOCK if env.current_is_attacker else ALLOW


class DQNPolicy:
    def __init__(self, agent, name="CyberShield DQN"):
        self.agent, self.name = agent, name

    def __call__(self, obs, mask, env):
        return self.agent.act(obs, mask, greedy=True)


def run_episodes(env: DefenseEnv, policy, seeds) -> list[dict]:
    """Roll out ``policy`` on fixed scenario seeds (paired across policies)."""
    out = []
    for s in seeds:
        obs, info = env.reset(seed=int(s))
        mask = info["mask"]
        while True:
            a = policy(obs, mask, env)
            obs, _, term, trunc, info = env.step(a)
            mask = info["mask"]
            if term or trunc:
                out.append(info["episode"])
                break
    return out


def tune_threshold_policy(env: DefenseEnv, seeds, grid=(0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)) -> ThresholdPolicy:
    """Grid-search the hand-written baseline on VALIDATION seeds so the comparison is fair."""
    best, best_ret = None, -np.inf
    for t_limit, t_block in itertools.product(grid, grid):
        if t_limit > t_block:
            continue
        pol = ThresholdPolicy(t_block, t_limit)
        r = np.mean([e["return"] for e in run_episodes(env, pol, seeds)])
        if r > best_ret:
            best, best_ret = pol, r
    return best


# ----------------------------------------------------------------- detectors
class GaussianBayesDetector:
    """Model-based detector that *knows the simulator's class means* (naive-Bayes style).

    Not deployable on real data; used as a reference to see how much the learned DQN
    detector loses relative to a detector with privileged knowledge of the generator.
    Exposes the same interface as DQNDetector (probs_one / posterior / predict).
    """

    def __init__(self, priors=TEST_PRIORS):
        self.log_prior = np.log(np.asarray(priors) / np.sum(priors))

    def posterior(self, X_raw):
        X = np.atleast_2d(X_raw).astype(np.float64)
        z = (X[:, None, :] - _MU[None]) / _SD
        ll = -0.5 * (z ** 2).sum(-1) + self.log_prior
        ll -= ll.max(1, keepdims=True)
        p = np.exp(ll)
        return (p / p.sum(1, keepdims=True)).astype(np.float32)

    def probs_one(self, x_raw):
        return self.posterior(x_raw)[0]

    def predict(self, X_raw):
        return self.posterior(X_raw).argmax(1)
