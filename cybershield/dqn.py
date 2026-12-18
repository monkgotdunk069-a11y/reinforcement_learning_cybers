"""A compact, dependency-light DQN (PyTorch) used by both the detector and the defender.

Features: Double DQN, dueling head, Huber loss, gradient clipping, hard or soft
target updates, linear epsilon decay, and *action masking* (invalid actions are
excluded both when acting and when computing the bootstrap target).
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_NEG = -1e9


@dataclass
class DQNConfig:
    obs_dim: int
    n_actions: int
    hidden: tuple = (128, 128)
    dueling: bool = True
    double: bool = True
    gamma: float = 0.99
    lr: float = 1e-3
    batch_size: int = 64
    buffer_size: int = 100_000
    learning_starts: int = 1_000
    train_freq: int = 1
    target_update: int = 500      # hard update every N gradient steps (ignored if tau > 0)
    tau: float = 0.0              # soft update coefficient
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 20_000
    grad_clip: float = 10.0
    seed: int = 0
    loss: str = "huber"           # "mse" is required when Q must equal the conditional MEAN reward (gamma=0)
    lr_final: float | None = None  # if set, lr decays linearly to this value over lr_decay_steps updates
    lr_decay_steps: int = 0


class QNetwork(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden=(128, 128), dueling: bool = True):
        super().__init__()
        layers, d = [], obs_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.body = nn.Sequential(*layers)
        self.dueling = dueling
        if dueling:
            self.value, self.adv = nn.Linear(d, 1), nn.Linear(d, n_actions)
        else:
            self.head = nn.Linear(d, n_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.body(x)
        if self.dueling:
            a = self.adv(z)
            return self.value(z) + a - a.mean(dim=1, keepdim=True)
        return self.head(z)


class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int, n_actions: int, rng: np.random.Generator):
        self.cap, self.rng, self.size, self.ptr = capacity, rng, 0, 0
        self.o = np.zeros((capacity, obs_dim), np.float32)
        self.o2 = np.zeros((capacity, obs_dim), np.float32)
        self.a = np.zeros(capacity, np.int64)
        self.r = np.zeros(capacity, np.float32)
        self.d = np.zeros(capacity, np.float32)
        self.m2 = np.ones((capacity, n_actions), bool)

    def add(self, o, a, r, o2, d, m2):
        i = self.ptr
        self.o[i], self.a[i], self.r[i], self.o2[i], self.d[i], self.m2[i] = o, a, r, o2, d, m2
        self.ptr = (self.ptr + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def sample(self, n: int):
        idx = self.rng.integers(0, self.size, n)
        return (self.o[idx], self.a[idx], self.r[idx], self.o2[idx], self.d[idx], self.m2[idx])


class DQNAgent:
    def __init__(self, cfg: DQNConfig):
        self.cfg = cfg
        torch.manual_seed(cfg.seed)
        self.rng = np.random.default_rng(cfg.seed)
        self.online = QNetwork(cfg.obs_dim, cfg.n_actions, cfg.hidden, cfg.dueling)
        self.target = copy.deepcopy(self.online).requires_grad_(False)
        self.opt = torch.optim.Adam(self.online.parameters(), lr=cfg.lr)
        self.buffer = ReplayBuffer(cfg.buffer_size, cfg.obs_dim, cfg.n_actions, self.rng)
        self.steps = 0
        self.updates = 0

    # ----- acting -----
    def epsilon(self) -> float:
        c = self.cfg
        frac = min(1.0, self.steps / max(1, c.eps_decay_steps))
        return c.eps_start + frac * (c.eps_end - c.eps_start)

    @torch.no_grad()
    def q_values(self, obs: np.ndarray) -> np.ndarray:
        x = torch.as_tensor(np.atleast_2d(obs), dtype=torch.float32)
        return self.online(x).numpy()

    def act(self, obs, mask=None, greedy: bool = False) -> int:
        mask = np.ones(self.cfg.n_actions, bool) if mask is None else np.asarray(mask, bool)
        if not greedy and self.rng.random() < self.epsilon():
            return int(self.rng.choice(np.flatnonzero(mask)))
        q = self.q_values(obs)[0]
        q[~mask] = _NEG
        return int(q.argmax())

    # ----- learning -----
    def observe(self, o, a, r, o2, done, mask2=None):
        m2 = np.ones(self.cfg.n_actions, bool) if mask2 is None else mask2
        self.buffer.add(o, a, r, o2, float(done), m2)
        self.steps += 1
        c = self.cfg
        if self.buffer.size >= max(c.learning_starts, c.batch_size) and self.steps % c.train_freq == 0:
            return self.learn()
        return None

    def learn(self) -> float:
        c = self.cfg
        o, a, r, o2, d, m2 = (torch.as_tensor(x) for x in self.buffer.sample(c.batch_size))
        q = self.online(o).gather(1, a[:, None]).squeeze(1)
        with torch.no_grad():
            if c.gamma == 0.0:           # contextual bandit: no bootstrapping needed
                y = r
            else:
                if c.double:
                    a2 = self.online(o2).masked_fill(~m2, _NEG).argmax(1, keepdim=True)
                    q2 = self.target(o2).gather(1, a2).squeeze(1)
                else:
                    q2 = self.target(o2).masked_fill(~m2, _NEG).max(1).values
                y = r + c.gamma * (1.0 - d) * q2
        loss = F.mse_loss(q, y) if c.loss == "mse" else F.smooth_l1_loss(q, y)
        if c.lr_final is not None and c.lr_decay_steps > 0:
            lr = c.lr + (c.lr_final - c.lr) * min(1.0, self.updates / c.lr_decay_steps)
            for g in self.opt.param_groups:
                g["lr"] = lr
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), c.grad_clip)
        self.opt.step()
        self.updates += 1
        if c.tau > 0:
            with torch.no_grad():
                for tp, p in zip(self.target.parameters(), self.online.parameters()):
                    tp.mul_(1 - c.tau).add_(p, alpha=c.tau)
        elif self.updates % c.target_update == 0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.item())

    # ----- persistence -----
    def save(self, path: str) -> None:
        cfg = asdict(self.cfg)
        cfg["hidden"] = list(cfg["hidden"])
        torch.save({"cfg": cfg, "online": self.online.state_dict()}, path)

    @classmethod
    def load(cls, path: str) -> "DQNAgent":
        blob = torch.load(path, map_location="cpu", weights_only=True)
        cfg = dict(blob["cfg"])
        cfg["hidden"] = tuple(cfg["hidden"])
        agent = cls(DQNConfig(**cfg))
        agent.online.load_state_dict(blob["online"])
        agent.target.load_state_dict(blob["online"])
        return agent


def train_agent(env, agent: DQNAgent, total_steps: int, reward_scale: float = 1.0,
                eval_fn=None, eval_every: int = 5_000, seed: int = 0, log_every: int = 5_000,
                verbose: bool = True) -> dict:
    """Generic online training loop. Keeps the best checkpoint according to ``eval_fn(agent) -> float``
    (higher is better; should use held-out seeds/data, NOT training experience)."""
    hist = {"eval": [], "episode_return": [], "episode_step": [], "loss": []}
    best_score, best_state = -np.inf, None
    obs, info = env.reset(seed=seed)
    mask = info["mask"]
    losses = []
    for t in range(1, total_steps + 1):
        a = agent.act(obs, mask)
        obs2, r, term, trunc, info2 = env.step(a)
        loss = agent.observe(obs, a, r * reward_scale, obs2, term, info2["mask"])
        if loss is not None:
            losses.append(loss)
        obs, mask = obs2, info2["mask"]
        if term or trunc:
            ep = info2.get("episode")
            if ep is not None:
                hist["episode_return"].append(ep["return"])
                hist["episode_step"].append(t)
            obs, info = env.reset()
            mask = info["mask"]
        if eval_fn is not None and t % eval_every == 0:
            score = float(eval_fn(agent))
            hist["eval"].append((t, score))
            if score > best_score:
                best_score, best_state = score, copy.deepcopy(agent.online.state_dict())
            if verbose:
                recent = np.mean(hist["episode_return"][-20:]) if hist["episode_return"] else float("nan")
                loss_txt = f"{np.mean(losses[-500:]):.4f}" if losses else "  n/a "
                print(f"  step {t:>7} | eps {agent.epsilon():.2f} | loss {loss_txt}"
                      f" | train-ret(20) {recent:8.2f} | val-score {score:8.4f} | best {best_score:8.4f}", flush=True)
        if losses and t % 500 == 0:
            hist["loss"].append((t, float(np.mean(losses[-500:]))))
    if best_state is not None:
        agent.online.load_state_dict(best_state)
        agent.target.load_state_dict(best_state)
    hist["best_score"] = best_score
    return hist
