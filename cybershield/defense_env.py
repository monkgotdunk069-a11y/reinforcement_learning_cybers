"""Automated-defence environment (a genuinely sequential decision problem).

Scenario
--------
A small network is probed/attacked by several sources at once; some sources are
benign (a few of which look anomalous, e.g. flash crowds). Each tick the agent is
shown ONE source (DoS sources are noisier so they are shown more often), sees the
detector's verdict on a freshly observed flow plus a running summary of that
source, and picks a mitigation. Meanwhile *every* unmitigated attacker keeps
hurting the network, so hesitating is costly, but so is blocking real users.

Actions
-------
ALLOW        pass traffic (also lifts an earlier rate limit)
RATE_LIMIT   throttle: cuts attack damage to 35 %, small cost for benign users; reversible
BLOCK        drop the source: stops the attack, heavy cost if the source was benign
HONEYPOT     divert to a sandbox: ~stops the attack, cheaper for benign users than BLOCK,
             but has an up-front cost and a hard capacity (action mask!)

Reward (all costs; return <= 0, higher is better)
-------------------------------------------------
-(attack damage this tick) - (benign collateral this tick) - (action cost)
-4 one-off when a credential attack (r2l) succeeds in compromising a host.
Blocking a benign source is NOT a one-off: it keeps costing every remaining tick.

Honest caveats: attacker behaviour is scripted (not adaptive), flows of one
source are conditionally independent given its type, and damage numbers are
illustrative. Treat conclusions as properties of this simulator.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .traffic import N_CLASSES, TrafficConfig, make_flows

ALLOW, RATE_LIMIT, BLOCK, HONEYPOT = range(4)
ACTIONS = ("ALLOW", "RATE_LIMIT", "BLOCK", "HONEYPOT")
ACTIVE, LIMITED, BLOCKED, HONEYED = range(4)       # per-source mitigation state
DOS, PROBE, R2L, U2R = 1, 2, 3, 4                   # attacker kinds (0 = benign)

OBS_DIM = 17


@dataclass(frozen=True)
class DefenseConfig:
    episode_len: int = 80
    min_sources: int = 6
    max_sources: int = 10
    p_attacker: float = 0.40
    attack_mix: tuple = (0.30, 0.25, 0.25, 0.20)       # dos, probe, r2l, u2r
    p_stealth_attacker: float = 0.25
    p_anomalous_benign: float = 0.12
    honeypot_slots: int = 2
    # damage per tick of an unmitigated attacker, indexed by kind (0 unused)
    damage: tuple = (0.0, 0.6, 0.1, 0.7, 0.8)
    r2l_progress_rate: float = 0.12                    # 1/0.12 ~ 8 unmitigated ticks to compromise
    compromise_penalty: float = 4.0
    # attack-damage multiplier by source state: ACTIVE, LIMITED, BLOCKED, HONEYED
    attack_factor: tuple = (1.0, 0.35, 0.0, 0.10)
    # per-tick cost when a BENIGN source is in each state
    collateral: tuple = (0.0, 0.02, 0.15, 0.05)
    action_cost: tuple = (0.0, 0.01, 0.03, 0.25)
    dos_visibility: float = 2.0                        # DoS sources appear this much more often
    ema: float = 0.5                                   # weight of newest evidence in per-source summary


class DefenseEnv:
    n_actions = 4
    obs_dim = OBS_DIM

    def __init__(self, detector, cfg: DefenseConfig = DefenseConfig(),
                 traffic: TrafficConfig = TrafficConfig()):
        self.detector, self.cfg, self.traffic = detector, cfg, traffic
        self.rng = np.random.default_rng()

    # ------------------------------------------------------------------ reset
    def reset(self, seed: int | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        c, rng = self.cfg, self.rng
        n = int(rng.integers(c.min_sources, c.max_sources + 1))
        is_att = rng.random(n) < c.p_attacker
        kind = np.zeros(n, dtype=np.int64)
        kind[is_att] = 1 + rng.choice(4, size=int(is_att.sum()), p=c.attack_mix)
        self.n, self.kind = n, kind
        self.stealth = np.where(is_att & (rng.random(n) < c.p_stealth_attacker), rng.uniform(0.45, 0.85, n), 0.0)
        self.anomaly = np.where(~is_att & (rng.random(n) < c.p_anomalous_benign), rng.uniform(0.3, 0.6, n), 0.0)
        self.weight = np.where(kind == DOS, c.dos_visibility, 1.0)
        self.state = np.full(n, ACTIVE, dtype=np.int64)
        self.progress = np.zeros(n)
        self.comp = np.zeros(n, dtype=bool)
        self.ema = np.tile(np.full(N_CLASSES, 1.0 / N_CLASSES, dtype=np.float32), (n, 1))
        self.seen = np.zeros(n, dtype=np.int64)
        self.mit_tick = np.full(n, -1)
        self.t, self.slots_used, self.n_comp, self.last_damage = 0, 0, 0, 0.0
        self.ret = 0.0
        self.tot = {"damage": 0.0, "collateral": 0.0, "action_cost": 0.0, "compromise_penalty": 0.0}
        self.action_matrix = np.zeros((N_CLASSES, self.n_actions), dtype=np.int64)
        obs = self._present()
        return obs, {"mask": self.mask()}

    # -------------------------------------------------------------- internals
    def mask(self) -> np.ndarray:
        m = np.ones(self.n_actions, bool)
        m[HONEYPOT] = self.slots_used < self.cfg.honeypot_slots
        return m

    def _pool(self) -> np.ndarray:
        return np.flatnonzero((self.state == ACTIVE) | (self.state == LIMITED))

    def _present(self) -> np.ndarray:
        pool = self._pool()
        w = self.weight[pool]
        i = int(self.rng.choice(pool, p=w / w.sum()))
        self.cur = i
        flow = make_flows(np.array([self.kind[i]]), self.rng, self.traffic,
                          stealth=np.array([self.stealth[i]]), anomaly=np.array([self.anomaly[i]]))[0]
        p = self.detector.probs_one(flow)
        self.ema[i] = p if self.seen[i] == 0 else self.cfg.ema * p + (1 - self.cfg.ema) * self.ema[i]
        self.seen[i] += 1
        c = self.cfg
        o = np.zeros(OBS_DIM, dtype=np.float32)
        o[0:5] = p
        o[5:10] = self.ema[i]
        o[10] = min(self.seen[i], 10) / 10.0
        o[11] = float(self.state[i] == LIMITED)
        o[12] = self.t / c.episode_len
        o[13] = min(self.n_comp, 3) / 3.0
        o[14] = (c.honeypot_slots - self.slots_used) / c.honeypot_slots
        o[15] = len(pool) / c.max_sources
        o[16] = min(self.last_damage, 3.0) / 3.0
        return o

    def _tick(self):
        c = self.cfg
        damage = coll = 0.0
        events = 0
        for i in range(self.n):
            st, k = self.state[i], self.kind[i]
            if k == 0:
                coll += c.collateral[st]
                continue
            f = c.attack_factor[st]
            if k == R2L:
                if not self.comp[i] and st in (ACTIVE, LIMITED):
                    self.progress[i] += c.r2l_progress_rate * f
                    if self.progress[i] >= 1.0:
                        self.comp[i] = True
                        events += 1
                if self.comp[i]:
                    damage += c.damage[R2L] * f
            else:
                damage += c.damage[k] * f
        return damage, coll, events

    def _apply_tick(self, cost: float) -> float:
        d, col, ev = self._tick()
        pen = ev * self.cfg.compromise_penalty
        self.n_comp += ev
        self.last_damage = d
        self.tot["damage"] += d
        self.tot["collateral"] += col
        self.tot["action_cost"] += cost
        self.tot["compromise_penalty"] += pen
        return -(d + col + cost) - pen

    # ------------------------------------------------------------------- step
    def step(self, action: int):
        a = int(action)
        if not self.mask()[a]:
            raise ValueError(f"action {ACTIONS[a]} is masked (no honeypot capacity)")
        i, c = self.cur, self.cfg
        self.action_matrix[self.kind[i], a] += 1
        if a == ALLOW:
            if self.state[i] == LIMITED:
                self.state[i] = ACTIVE
        elif a == RATE_LIMIT:
            self.state[i] = LIMITED
        elif a == BLOCK:
            self.state[i] = BLOCKED
            self.mit_tick[i] = self.t
        else:
            self.state[i] = HONEYED
            self.slots_used += 1
            self.mit_tick[i] = self.t

        reward = self._apply_tick(c.action_cost[a])
        self.t += 1
        terminated = self.t >= c.episode_len
        if not terminated and len(self._pool()) == 0:
            # nothing left to decide: play out the remaining ticks (benign collateral keeps accruing)
            while self.t < c.episode_len:
                reward += self._apply_tick(0.0)
                self.t += 1
            terminated = True
        self.ret += reward

        if terminated:
            obs = np.zeros(OBS_DIM, dtype=np.float32)
            info = {"mask": np.ones(self.n_actions, bool), "episode": self._episode_info()}
        else:
            obs = self._present()
            info = {"mask": self.mask()}
        return obs, float(reward), terminated, False, info

    # -------------------------------------------------------------- reporting
    @property
    def current_kind(self) -> int:
        return int(self.kind[self.cur])

    @property
    def current_is_attacker(self) -> bool:
        return self.current_kind != 0

    def _episode_info(self) -> dict:
        att, ben = self.kind != 0, self.kind == 0
        mitigated = (self.state == BLOCKED) | (self.state == HONEYED)
        ttm = (self.mit_tick[att & mitigated]).astype(float)
        return {
            "return": self.ret,
            "damage": self.tot["damage"],
            "collateral": self.tot["collateral"],
            "action_cost": self.tot["action_cost"],
            "compromises": int(self.n_comp),
            "n_attackers": int(att.sum()),
            "attackers_mitigated": int((att & mitigated).sum()),
            "n_benign": int(ben.sum()),
            "benign_mitigated": int((ben & mitigated).sum()),
            "benign_limited": int((ben & (self.state == LIMITED)).sum()),
            "mean_ticks_to_mitigate": float(ttm.mean()) if len(ttm) else float("nan"),
            "action_matrix": self.action_matrix.copy(),
        }
