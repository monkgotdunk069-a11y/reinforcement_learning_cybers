"""Shared experiment plumbing: scalers, evaluation sets, and the seed layout.

Seed layout (kept disjoint on purpose - overlapping seeds between train/val/test
would silently leak identical draws):
    scaler fit      : 1_000
    detector train  : 0..   (agent/env seeds)
    detector val    : 2_000
    detector test   : 3_000
    defender val    : 10_000 .. 10_039   (episode scenario seeds)
    defender test   : 20_000 .. 20_199
"""
from __future__ import annotations

import numpy as np

from .traffic import TEST_PRIORS, Scaler, SyntheticSampler, TrafficConfig, class_probs

TRAIN_CLASS_POWER = 0.5     # oversample rare attacks while TRAINING only; eval uses true priors
SEED_SCALER, SEED_VAL, SEED_TEST = 1_000, 2_000, 3_000
DEFENDER_VAL_SEEDS = list(range(10_000, 10_040))
DEFENDER_TEST_SEEDS = list(range(20_000, 20_200))

# stress conditions that were NOT seen in training
STRESS = {
    "test": TrafficConfig(),
    "drift": TrafficConfig(drift=0.6),
    "stealth50": TrafficConfig(p_stealth=0.5),
    "noisy": TrafficConfig(noise_scale=1.4),
}


def train_priors() -> np.ndarray:
    return class_probs(TEST_PRIORS, TRAIN_CLASS_POWER)


def fit_scaler(cfg: TrafficConfig = TrafficConfig(), n: int = 30_000) -> Scaler:
    X, _ = SyntheticSampler(train_priors(), cfg).sample_raw(n, np.random.default_rng(SEED_SCALER))
    return Scaler().fit(X)


def make_eval_set(scaler: Scaler, cfg: TrafficConfig, n: int, seed: int):
    """Held-out set drawn at the TRUE (skewed) class priors."""
    return SyntheticSampler(TEST_PRIORS, cfg, scaler).sample(n, np.random.default_rng(seed))


def make_train_set(scaler: Scaler, n: int, seed: int):
    """Finite training set from the same stream distribution the DQN sees (for sklearn baselines)."""
    return SyntheticSampler(train_priors(), TrafficConfig(), scaler).sample(n, np.random.default_rng(seed))


def importance_weights(deploy_priors, train_mix) -> np.ndarray:
    """w_y = pi_deploy(y) / pi_train(y); 0 where the class never occurs in training."""
    d, t = np.asarray(deploy_priors, float), np.asarray(train_mix, float)
    return np.divide(d, t, out=np.zeros_like(d), where=t > 0)


def predict_cost_sensitive(model, X, R: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Strongest fair supervised baseline: same decision theory as the DQN.
    posterior_deploy ∝ posterior_train * w, then pick argmax_a E[R(y, a)]."""
    post = np.zeros((len(X), R.shape[0]))
    post[:, model.classes_] = model.predict_proba(X)
    post = post * weights
    post /= post.sum(1, keepdims=True)
    return (post @ R).argmax(1)


def fit_sklearn_baselines(X, y, seed: int = 0) -> dict:
    """Supervised baselines trained on the same data volume the DQN consumed."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    return {
        "logistic-regression": LogisticRegression(max_iter=2000).fit(X, y),
        "random-forest": RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=seed).fit(X, y),
        "random-forest (balanced)": RandomForestClassifier(
            n_estimators=200, n_jobs=-1, random_state=seed, class_weight="balanced_subsample").fit(X, y),
    }
