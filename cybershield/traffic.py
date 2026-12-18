"""Synthetic network-flow generator, feature scaler and data samplers.

IMPORTANT: this is a *simulator*, not real traffic. Class-conditional Gaussians
with deliberate overlap (stealthy attacks, benign flash-crowds) so that the task
is not trivially separable. Results on this data demonstrate the RL machinery,
not real-world detection performance. For real data see ``nslkdd.py``.

Classes follow the NSL-KDD / KDD'99 taxonomy so both data sources share labels:
    0 normal | 1 dos | 2 probe | 3 r2l (remote-to-local, e.g. credential attacks)
    4 u2r (user-to-root / privilege escalation and data theft)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CLASSES = ("normal", "dos", "probe", "r2l", "u2r")
N_CLASSES = len(CLASSES)

FEATURES = (
    "log_duration", "log_src_bytes", "log_dst_bytes", "log_pkt_rate",
    "syn_ratio", "log_failed_logins", "log_distinct_ports", "log_distinct_hosts",
    "error_rate", "log_conn_count", "payload_entropy", "log_priv_ops",
    "same_service_rate",
)
N_FEATURES = len(FEATURES)
_RATIO_IDX = np.array([4, 8, 10, 12])  # features bounded to [0, 1]

# Class means (rows: normal, dos, probe, r2l, u2r) in the feature order above.
_MU = np.array([
    [1.0, 6.5, 7.5, 2.0, 0.10, 0.05, 0.5, 0.4, 0.05, 1.5, 0.55, 0.02, 0.80],  # normal
    [0.1, 4.5, 2.0, 5.5, 0.85, 0.05, 0.4, 0.3, 0.60, 5.0, 0.40, 0.02, 0.95],  # dos
    [0.3, 3.5, 1.5, 3.0, 0.50, 0.10, 3.5, 2.5, 0.55, 3.0, 0.45, 0.02, 0.20],  # probe
    [1.5, 5.5, 5.0, 2.2, 0.15, 2.00, 0.6, 0.5, 0.30, 2.0, 0.60, 0.10, 0.85],  # r2l
    [2.5, 6.0, 8.5, 2.0, 0.10, 0.40, 0.5, 0.4, 0.08, 1.6, 0.85, 2.00, 0.80],  # u2r
])
_SD = np.array([0.8, 0.9, 0.9, 0.7, 0.12, 0.5, 0.6, 0.5, 0.15, 0.7, 0.12, 0.5, 0.12])
# Fixed direction used to emulate covariate drift (a different network / season).
_DRIFT = np.random.default_rng(12345).choice([-1.0, 1.0], size=N_FEATURES)

# Realistic-ish skew: most traffic is benign, privilege escalation is rare.
TEST_PRIORS = np.array([0.70, 0.14, 0.08, 0.06, 0.02])


@dataclass(frozen=True)
class TrafficConfig:
    p_stealth: float = 0.20        # share of attack flows that mimic normal traffic
    p_hard_negative: float = 0.05  # share of benign flows that look attack-like (flash crowds)
    noise_scale: float = 1.0       # multiplies within-class std (>1 = noisier network)
    drift: float = 0.0             # covariate shift magnitude in units of feature std


def _class_draw(labels: np.ndarray, rng: np.random.Generator, noise_scale: float) -> np.ndarray:
    mu = _MU[labels]
    return mu + rng.standard_normal(mu.shape) * _SD * noise_scale


def make_flows(labels, rng: np.random.Generator, cfg: TrafficConfig = TrafficConfig(),
               stealth: np.ndarray | None = None, anomaly: np.ndarray | None = None) -> np.ndarray:
    """Draw raw (unscaled) flow features for the given class labels.

    ``stealth[i]`` in [0,1] blends an attack flow toward benign statistics;
    ``anomaly[i]`` blends a benign flow toward a random attack class.
    Both default to i.i.d. draws governed by ``cfg``; pass arrays to make the
    behaviour persistent per source (see defense_env).
    """
    labels = np.asarray(labels, dtype=np.int64)
    n = len(labels)
    attack = labels != 0
    if stealth is None:
        stealth = np.where(attack & (rng.random(n) < cfg.p_stealth), rng.uniform(0.45, 0.85, n), 0.0)
    if anomaly is None:
        anomaly = np.where(~attack & (rng.random(n) < cfg.p_hard_negative), rng.uniform(0.3, 0.6, n), 0.0)
    stealth = np.asarray(stealth, dtype=np.float64)
    anomaly = np.asarray(anomaly, dtype=np.float64)

    x = _class_draw(labels, rng, cfg.noise_scale)
    if stealth.any():
        xn = _class_draw(np.zeros(n, dtype=np.int64), rng, cfg.noise_scale)
        x = (1 - stealth[:, None]) * x + stealth[:, None] * xn
    if anomaly.any():
        xa = _class_draw(rng.integers(1, N_CLASSES, n), rng, cfg.noise_scale)
        x = (1 - anomaly[:, None]) * x + anomaly[:, None] * xa
    if cfg.drift:
        x = x + cfg.drift * _DRIFT * _SD
    x = np.maximum(x, 0.0)
    x[:, _RATIO_IDX] = np.minimum(x[:, _RATIO_IDX], 1.0)
    return x.astype(np.float32)


class Scaler:
    """Z-score scaler. Fit on TRAINING data only (fitting on test data is leakage)."""

    def __init__(self, mean: np.ndarray | None = None, std: np.ndarray | None = None):
        self.mean, self.std = mean, std

    def fit(self, X: np.ndarray) -> "Scaler":
        self.mean = X.mean(0).astype(np.float32)
        self.std = (X.std(0) + 1e-6).astype(np.float32)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.mean) / self.std).astype(np.float32)

    def save(self, path: str) -> None:
        np.savez(path, mean=self.mean, std=self.std)

    @classmethod
    def load(cls, path: str) -> "Scaler":
        d = np.load(path)
        return cls(d["mean"], d["std"])


def class_probs(priors: np.ndarray, power: float) -> np.ndarray:
    """Re-weight class priors (power<1 flattens). Used to oversample rare attacks in TRAINING only."""
    p = np.asarray(priors, dtype=np.float64) ** power
    return p / p.sum()


class SyntheticSampler:
    """Draws (scaled features, labels) from the simulator."""

    n_classes = N_CLASSES
    obs_dim = N_FEATURES

    def __init__(self, priors: np.ndarray = TEST_PRIORS, cfg: TrafficConfig = TrafficConfig(),
                 scaler: Scaler | None = None):
        self.priors = np.asarray(priors, dtype=np.float64) / np.sum(priors)
        self.cfg, self.scaler = cfg, scaler

    def sample_raw(self, n: int, rng: np.random.Generator):
        y = rng.choice(N_CLASSES, size=n, p=self.priors)
        return make_flows(y, rng, self.cfg), y

    def sample(self, n: int, rng: np.random.Generator):
        X, y = self.sample_raw(n, rng)
        return (self.scaler.transform(X) if self.scaler is not None else X), y


class ArraySampler:
    """Samples from a fixed (already scaled) array, e.g. a real dataset such as NSL-KDD."""

    def __init__(self, X: np.ndarray, y: np.ndarray, n_classes: int = N_CLASSES, class_power: float = 1.0):
        self.X, self.y, self.n_classes = X.astype(np.float32), y.astype(np.int64), n_classes
        self.obs_dim = X.shape[1]
        counts = np.bincount(y, minlength=n_classes).astype(np.float64)
        self.p = class_probs(counts / counts.sum(), class_power)
        self.p[counts == 0] = 0.0
        self.p /= self.p.sum()
        self.by_class = [np.flatnonzero(y == c) for c in range(n_classes)]

    def sample(self, n: int, rng: np.random.Generator):
        cls = rng.choice(self.n_classes, size=n, p=self.p)
        idx = np.array([rng.choice(self.by_class[c]) for c in cls])
        return self.X[idx], self.y[idx]
