import numpy as np
import pytest

from cybershield.baselines import (AlwaysAllow, ArgmaxBlock, GaussianBayesDetector, OraclePolicy,
                                   RandomPolicy, ThresholdPolicy, run_episodes)
from cybershield.defense_env import ALLOW, BLOCK, HONEYPOT, RATE_LIMIT, DefenseConfig, DefenseEnv
from cybershield.dqn import DQNAgent, DQNConfig, train_agent
from cybershield.experiment import SEED_SCALER, SEED_TEST, SEED_VAL, fit_scaler, make_eval_set, make_train_set
from cybershield.ids_env import IDSEnv, default_reward_matrix
from cybershield.traffic import (N_FEATURES, TEST_PRIORS, SyntheticSampler, TrafficConfig, make_flows)


# ------------------------------------------------------------------ traffic / data
def test_flows_shape_range_and_determinism():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 5, 2000)
    X = make_flows(y, np.random.default_rng(1))
    assert X.shape == (2000, N_FEATURES) and X.dtype == np.float32
    assert (X >= 0).all() and X[:, [4, 8, 10, 12]].max() <= 1.0
    assert np.array_equal(X, make_flows(y, np.random.default_rng(1)))


def test_sampler_matches_priors():
    _, y = SyntheticSampler(TEST_PRIORS).sample_raw(50_000, np.random.default_rng(0))
    freq = np.bincount(y, minlength=5) / len(y)
    assert np.allclose(freq, TEST_PRIORS, atol=0.01)


def test_no_train_test_leakage():
    sc = fit_scaler()
    Xtr, _ = make_train_set(sc, 5000, seed=1)
    Xte, _ = make_eval_set(sc, TrafficConfig(), 5000, SEED_TEST)
    Xva, _ = make_eval_set(sc, TrafficConfig(), 5000, SEED_VAL)
    assert len({SEED_SCALER, SEED_VAL, SEED_TEST}) == 3
    rows = lambda X: {r.tobytes() for r in X}
    assert not rows(Xtr) & rows(Xte) and not rows(Xva) & rows(Xte) and not rows(Xtr) & rows(Xva)


def test_scaler_fit_on_train_only_statistics():
    sc = fit_scaler()
    Xtr, _ = make_train_set(sc, 20_000, seed=3)
    assert np.abs(Xtr.mean(0)).max() < 0.1          # ~zero-mean on train distribution
    drifted, _ = make_eval_set(sc, TrafficConfig(drift=0.6), 5000, 5)
    assert np.abs(drifted.mean(0)).max() > np.abs(Xtr.mean(0)).max()   # drift is visible, not re-normalised away


# ------------------------------------------------------------------ rewards / posterior
def test_reward_matrix_structure_and_invertible():
    R = default_reward_matrix()
    assert np.all(np.diag(R) == 1.0)
    assert R[1, 0] < R[0, 1] < 0          # a missed attack is worse than a false alarm
    assert R[1, 2] > R[1, 0]              # mislabelled-but-flagged beats missed
    assert np.linalg.cond(R) < 100


def test_posterior_recovery_from_q_is_exact_for_gamma_zero():
    R = default_reward_matrix()
    p = np.array([0.1, 0.5, 0.2, 0.1, 0.1])
    q = R.T @ p                            # what an ideal gamma=0 DQN would output
    assert np.allclose(np.linalg.inv(R.T) @ q, p)


# ------------------------------------------------------------------ DQN
class _Bandit:
    """3 one-hot states; reward 1 iff action == state."""
    obs_dim, n_actions = 3, 3

    def reset(self, seed=None):
        self.rng = np.random.default_rng(seed) if seed is not None else getattr(self, "rng", np.random.default_rng(0))
        self.s = int(self.rng.integers(3))
        return np.eye(3, dtype=np.float32)[self.s], {"mask": np.ones(3, bool)}

    def step(self, a):
        r = 1.0 if a == self.s else 0.0
        self.s = int(self.rng.integers(3))
        return np.eye(3, dtype=np.float32)[self.s], r, False, False, {"mask": np.ones(3, bool)}


def test_dqn_learns_trivial_bandit():
    agent = DQNAgent(DQNConfig(obs_dim=3, n_actions=3, hidden=(32,), gamma=0.0, lr=5e-3, batch_size=32,
                               learning_starts=100, eps_decay_steps=500, seed=0))
    train_agent(_Bandit(), agent, 2500, verbose=False)
    for s in range(3):
        assert agent.act(np.eye(3, dtype=np.float32)[s], greedy=True) == s


def test_dqn_respects_mask_and_no_nan_with_masked_targets():
    agent = DQNAgent(DQNConfig(obs_dim=4, n_actions=3, hidden=(16,), gamma=0.9, batch_size=8,
                               learning_starts=8, seed=0))
    rng = np.random.default_rng(0)
    mask = np.array([True, False, True])
    for _ in range(200):
        o = rng.standard_normal(4).astype(np.float32)
        assert agent.act(o, mask) != 1
        loss = agent.observe(o, int(rng.choice([0, 2])), float(rng.standard_normal()), o, rng.random() < 0.1, mask)
        assert loss is None or np.isfinite(loss)
    agent.online.state_dict()  # still finite
    assert all(torch_finite for torch_finite in (bool(np.isfinite(p.detach().numpy()).all())
                                                  for p in agent.online.parameters()))


def test_dqn_save_load_roundtrip(tmp_path):
    agent = DQNAgent(DQNConfig(obs_dim=5, n_actions=2, hidden=(8, 8), seed=1))
    agent.save(str(tmp_path / "a.pt"))
    other = DQNAgent.load(str(tmp_path / "a.pt"))
    x = np.random.default_rng(0).standard_normal((4, 5)).astype(np.float32)
    assert np.allclose(agent.q_values(x), other.q_values(x))


def test_ids_env_rewards_follow_matrix():
    sc = fit_scaler()
    env = IDSEnv(SyntheticSampler(TEST_PRIORS, TrafficConfig(), sc), episode_len=10)
    env.reset(seed=0)
    R = default_reward_matrix()
    y0 = env.y[0]
    _, r, term, trunc, _ = env.step(0)
    assert r == R[y0, 0] and not term


def test_importance_weights_restore_deployment_expected_reward():
    """Training on re-balanced classes + weights w=pi_test/pi_train must give the same expected
    reward as sampling at the true priors (this was the root cause of detector over-flagging)."""
    from cybershield.experiment import importance_weights, train_priors
    R = default_reward_matrix()
    train = train_priors()
    w = importance_weights(TEST_PRIORS, train)
    assert np.allclose(w * train, TEST_PRIORS)
    action = 0                                   # any fixed action
    assert np.sum(train * w * R[:, action]) == pytest.approx(np.sum(TEST_PRIORS * R[:, action]))
    assert not np.isclose(np.sum(train * R[:, action]), np.sum(TEST_PRIORS * R[:, action]))  # unweighted is biased


def test_ids_env_applies_class_weights():
    sc = fit_scaler()
    W = np.array([2.0, 1.0, 1.0, 1.0, 1.0])
    env = IDSEnv(SyntheticSampler(TEST_PRIORS, TrafficConfig(), sc), episode_len=5, class_weights=W)
    env.reset(seed=0)
    y0 = env.y[0]
    _, r, *_ = env.step(0)
    assert r == pytest.approx(W[y0] * default_reward_matrix()[y0, 0])


# ------------------------------------------------------------------ defence env
@pytest.fixture(scope="module")
def env():
    return DefenseEnv(GaussianBayesDetector())


def test_episode_terminates_and_returns_nonpositive(env):
    for pol in (RandomPolicy(0), AlwaysAllow(), ArgmaxBlock()):
        for e in run_episodes(env, pol, range(5)):
            assert e["return"] <= 1e-9
            assert np.isfinite(e["return"])


def test_same_seed_same_scenario(env):
    env.reset(seed=42)
    k1 = env.kind.copy()
    env.reset(seed=42)
    assert np.array_equal(k1, env.kind)


def test_honeypot_capacity_enforced_by_mask(env):
    env.reset(seed=1)
    for _ in range(3):
        if env.mask()[HONEYPOT]:
            env.step(HONEYPOT)
        if env.t >= env.cfg.episode_len:
            break
    assert env.slots_used <= env.cfg.honeypot_slots
    if not env.mask()[HONEYPOT]:
        with pytest.raises(ValueError):
            env.step(HONEYPOT)


def test_blocking_benign_costs_every_remaining_tick():
    cfg = DefenseConfig(p_attacker=0.0, min_sources=2, max_sources=2)
    e = DefenseEnv(GaussianBayesDetector(), cfg)
    obs, info = e.reset(seed=0)
    _, r1, *_ = e.step(BLOCK)                 # block one benign of two
    expected = -(cfg.collateral[2] + cfg.action_cost[BLOCK])
    assert r1 == pytest.approx(expected)
    # the other source is still allowed; the blocked one keeps costing 0.15/tick
    _, r2, *_ = e.step(ALLOW)
    assert r2 == pytest.approx(-cfg.collateral[2])


def test_unmitigated_dos_hurts_and_block_stops_it():
    cfg = DefenseConfig(p_attacker=1.0, attack_mix=(1, 0, 0, 0), min_sources=1, max_sources=1)
    e = DefenseEnv(GaussianBayesDetector(), cfg)
    e.reset(seed=0)
    _, r_allow, *_ = e.step(ALLOW)
    assert r_allow == pytest.approx(-cfg.damage[1])
    e2 = DefenseEnv(GaussianBayesDetector(), cfg)
    e2.reset(seed=0)
    _, r_blk, term, _, info = e2.step(BLOCK)  # only source gone -> episode plays out with zero damage
    assert term and r_blk == pytest.approx(-cfg.action_cost[BLOCK])
    assert info["episode"]["attackers_mitigated"] == 1


def test_r2l_compromise_event_triggers():
    # unmitigated: 1/0.12 ~ 9 ticks to compromise; rate-limited: 0.12*0.35*20 = 0.84 < 1 -> delayed, not prevented
    cfg = DefenseConfig(p_attacker=1.0, attack_mix=(0, 0, 1, 0), min_sources=1, max_sources=1, episode_len=20)
    e = DefenseEnv(GaussianBayesDetector(), cfg)
    e.reset(seed=0)
    term, info = False, {}
    while not term:
        _, _, term, _, info = e.step(ALLOW)
    assert info["episode"]["compromises"] == 1
    # rate limiting slows the foothold enough to avoid it in the same horizon
    e.reset(seed=0)
    term = False
    while not term:
        _, _, term, _, info = e.step(RATE_LIMIT)
    assert info["episode"]["compromises"] == 0


def test_oracle_beats_no_defence_and_fixed_seeds_are_paired(env):
    seeds = range(30_000, 30_030)
    allow = np.mean([x["return"] for x in run_episodes(env, AlwaysAllow(), seeds)])
    oracle = np.mean([x["return"] for x in run_episodes(env, OraclePolicy(), seeds)])
    assert oracle > allow + 5
    thr = np.mean([x["return"] for x in run_episodes(env, ThresholdPolicy(), seeds)])
    assert thr > allow


def test_observation_is_finite_and_bounded(env):
    obs, info = env.reset(seed=3)
    for _ in range(20):
        assert obs.shape == (env.obs_dim,) and np.isfinite(obs).all()
        assert obs.min() >= 0 and obs.max() <= 1.0 + 1e-6
        obs, _, term, _, info = env.step(ALLOW)
        if term:
            break
