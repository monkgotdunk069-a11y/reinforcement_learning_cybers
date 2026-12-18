"""Inference wrapper around a trained DQN detector."""
from __future__ import annotations

import json
import os

import numpy as np

from .dqn import DQNAgent
from .traffic import Scaler


class DQNDetector:
    """Maps raw flow features -> Q-values, predicted class, and class posterior.

    Posterior recovery: with gamma = 0, Q(s,a) = sum_y p(y|s) R[y,a], i.e. q = R^T p.
    We solve for p, clip negatives (Q-estimation noise) and renormalise. This gives the
    defender interpretable probabilities instead of ad-hoc softmax scores. Calibration
    is *not* guaranteed; ``evaluate.py`` reports a reliability check.
    """

    def __init__(self, agent: DQNAgent, scaler: Scaler, reward_matrix: np.ndarray):
        self.agent, self.scaler = agent, scaler
        self.R = np.asarray(reward_matrix, dtype=np.float64)
        self._RinvT = np.linalg.inv(self.R.T)
        if agent.cfg.gamma != 0.0:
            raise ValueError("posterior recovery is only valid for a gamma=0 detector")

    def q_values(self, X_raw: np.ndarray) -> np.ndarray:
        return self.agent.q_values(self.scaler.transform(np.atleast_2d(X_raw)))

    def predict(self, X_raw: np.ndarray) -> np.ndarray:
        return self.q_values(X_raw).argmax(1)

    def posterior(self, X_raw: np.ndarray) -> np.ndarray:
        p = self.q_values(X_raw).astype(np.float64) @ self._RinvT.T
        p = np.clip(p, 1e-4, None)
        return (p / p.sum(1, keepdims=True)).astype(np.float32)

    def probs_one(self, x_raw: np.ndarray) -> np.ndarray:
        return self.posterior(x_raw)[0]

    # ----- persistence -----
    def save(self, directory: str, name: str = "detector") -> None:
        os.makedirs(directory, exist_ok=True)
        self.agent.save(os.path.join(directory, f"{name}.pt"))
        self.scaler.save(os.path.join(directory, f"{name}_scaler.npz"))
        with open(os.path.join(directory, f"{name}_reward.json"), "w") as f:
            json.dump(self.R.tolist(), f)

    @classmethod
    def load(cls, directory: str, name: str = "detector") -> "DQNDetector":
        agent = DQNAgent.load(os.path.join(directory, f"{name}.pt"))
        scaler = Scaler.load(os.path.join(directory, f"{name}_scaler.npz"))
        with open(os.path.join(directory, f"{name}_reward.json")) as f:
            R = np.array(json.load(f))
        return cls(agent, scaler, R)
