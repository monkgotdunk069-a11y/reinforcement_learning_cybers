"""Intrusion-detection environment: one network flow per step, action = predicted class.

Formulation note (a deliberate, checkable design choice)
--------------------------------------------------------
The next flow does not depend on the agent's action, so this is a *contextual
bandit*: the optimal discount is gamma = 0 and Q(s, a) = E[R(y, a) | s].
Using gamma > 0 would only add target noise. A consequence we exploit in
``detector.py``: because q = R^T p, the class posterior p can be recovered
from the Q-values by solving a 5x5 linear system.

The RL-specific value of the project is therefore in the *defender*
(defense_env.py), which is genuinely sequential.
"""
from __future__ import annotations

import numpy as np

from .traffic import N_CLASSES


def default_reward_matrix(n_classes: int = N_CLASSES) -> np.ndarray:
    """R[true, predicted]. Encodes asymmetric security costs.

    correct            +1
    attack -> normal   -2   (missed intrusion: the worst outcome)
    normal -> attack   -1   (false alarm: analyst time, blocked users)
    attack -> wrong attack type  -0.5 (flagged, so partially useful)
    """
    R = -np.ones((n_classes, n_classes))
    R[1:, 1:] = -0.5
    R[1:, 0] = -2.0
    R[0, 1:] = -1.0
    np.fill_diagonal(R, 1.0)
    return R


class IDSEnv:
    n_actions = N_CLASSES

    def __init__(self, sampler, episode_len: int = 256, reward_matrix: np.ndarray | None = None,
                 class_weights: np.ndarray | None = None):
        """``class_weights[y]`` = pi_deploy(y) / pi_train(y): importance weights that correct for
        training on re-balanced classes. Without them the agent optimises the reward under the
        TRAINING class mix and over-flags attacks at deployment priors. The weight is positive and
        depends only on the true class, so argmax_a Q is the deployment-optimal action and the
        posterior renormalisation in DQNDetector removes the leftover per-flow scale factor."""
        self.sampler = sampler
        self.obs_dim = sampler.obs_dim
        self.n_actions = sampler.n_classes
        self.episode_len = episode_len
        self.R = default_reward_matrix(self.n_actions) if reward_matrix is None else reward_matrix
        self.w = np.ones(self.n_actions) if class_weights is None else np.asarray(class_weights, dtype=np.float64)
        self.rng = np.random.default_rng()
        self._mask = np.ones(self.n_actions, bool)
        self._ret = 0.0

    def reset(self, seed: int | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        # one extra flow so a truncated step still has a valid "next observation"
        self.X, self.y = self.sampler.sample(self.episode_len + 1, self.rng)
        self.t, self._ret = 0, 0.0
        return self.X[0], {"mask": self._mask, "label": int(self.y[0])}

    def step(self, action: int):
        r = float(self.w[self.y[self.t]] * self.R[self.y[self.t], action])
        self._ret += r
        self.t += 1
        truncated = self.t >= self.episode_len
        info = {"mask": self._mask, "label": int(self.y[self.t]),
                "true_label_prev": int(self.y[self.t - 1])}
        if truncated:
            info["episode"] = {"return": self._ret}
        return self.X[self.t], r, False, truncated, info
