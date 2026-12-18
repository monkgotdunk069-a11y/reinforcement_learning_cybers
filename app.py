"""CyberShield-RL dashboard.   Run (from this folder):  python -m streamlit run app.py

Needs trained artifacts (train_detector.py, train_defender.py) and, for the comparison tabs,
results/summary.json (evaluate.py). All traffic shown here is SIMULATED.
"""
from __future__ import annotations

import json
import os
import re

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from cybershield.baselines import AlwaysAllow, ArgmaxBlock, DQNPolicy, OraclePolicy, ThresholdPolicy
from cybershield.defense_env import ACTIONS, ALLOW, BLOCK, HONEYPOT, DefenseConfig, DefenseEnv
from cybershield.detector import DQNDetector
from cybershield.dqn import DQNAgent
from cybershield.experiment import SEED_TEST, STRESS
from cybershield.metrics import confusion_matrix, reliability
from cybershield.traffic import (CLASSES, FEATURES, TEST_PRIORS, SyntheticSampler, TrafficConfig, make_flows)

ART, RES = "artifacts", "results"
REWARD_SCALE = 0.25                     # train_defender.py scales rewards by this; undo it to show real units
STATE_NAMES = {0: "allowed", 1: "rate-limited", 2: "blocked", 3: "in honeypot"}

INK, MUTED, GRID, ACCENT = "#1c2430", "#5b6675", "#e3e7ec", "#1f4e79"
ACTION_COLORS = {"ALLOW": "#8a96a3", "RATE_LIMIT": "#e0a526", "BLOCK": "#c0392b", "HONEYPOT": "#2a7f9e"}
CLASS_COLORS = {"normal": "#8a96a3", "dos": "#c0392b", "probe": "#e0a526", "r2l": "#2a7f9e", "u2r": "#6a4c93"}
COST_COLORS = {"Attack damage": "#c0392b", "Legit users disrupted": "#e0a526", "Action cost & compromises": "#9aa5b1"}
CLASS_LONG = {"normal": "normal traffic", "dos": "denial of service", "probe": "port/host scanning",
              "r2l": "credential attack (r2l)", "u2r": "privilege escalation / data theft (u2r)"}
ACTION_SCALE = alt.Scale(domain=list(ACTION_COLORS), range=list(ACTION_COLORS.values()))
CLASS_SCALE = alt.Scale(domain=list(CLASS_COLORS), range=list(CLASS_COLORS.values()))

POLICY_KEYS = ["CyberShield DQN", "Tuned threshold rule", "Block on detection", "No defence", "Oracle (true labels)"]

st.set_page_config(page_title="CyberShield-RL", layout="wide")
st.markdown(f"""
<style>
.block-container {{ padding-top: 2rem; max-width: 1180px; }}
h1 {{ font-weight: 650; letter-spacing: -0.01em; font-size: 2.1rem; margin-bottom: 0; }}
h2, h3 {{ letter-spacing: -0.005em; }}
[data-testid="stMetric"] {{ background: #f3f5f7; border: 1px solid {GRID}; padding: .65rem .9rem; border-radius: 6px; }}
[data-testid="stMetricLabel"] {{ color: {MUTED}; }}
.motto {{ color: {MUTED}; font-size: 1.05rem; margin: .1rem 0 1.1rem 0; }}
.note {{ border-left: 3px solid {ACCENT}; background: #f3f5f7; padding: .7rem 1rem; border-radius: 0 6px 6px 0; margin: .5rem 0 1rem 0; }}
.note.warn {{ border-left-color: #c0392b; }}
.small {{ color: {MUTED}; font-size: .86rem; }}
</style>""", unsafe_allow_html=True)


def note(text: str, warn: bool = False):
    st.markdown(f'<div class="note{" warn" if warn else ""}">{text}</div>', unsafe_allow_html=True)


def style(chart: alt.Chart, h: int | None = None) -> alt.Chart:
    if h:
        chart = chart.properties(height=h)
    return (chart.configure_axis(gridColor=GRID, domainColor="#b8c0c9", tickColor="#b8c0c9", labelColor=INK,
                                 titleColor=MUTED, labelFontSize=12, titleFontSize=12, labelLimit=280)
            .configure_legend(labelLimit=300,labelColor=INK, titleColor=MUTED, labelFontSize=12, titleFontSize=12)
            .configure_view(stroke=None).configure_title(color=INK, fontSize=14, anchor="start"))


def show(chart, h=None):
    st.altair_chart(style(chart, h), width="stretch")


# ------------------------------------------------------------------ cached resources
@st.cache_resource
def load_models():
    if not os.path.exists(os.path.join(ART, "detector.pt")):
        return None, None
    det = DQNDetector.load(ART)
    p = os.path.join(ART, "defender.pt")
    return det, (DQNAgent.load(p) if os.path.exists(p) else None)


@st.cache_data
def load_json(path):
    return json.load(open(path)) if os.path.exists(path) else None


def pretty(name: str) -> str:
    if name.startswith("always-allow"):
        return "No defence"
    if name.startswith("random"):
        return "Random actions"
    if name.startswith("detector-argmax"):
        return "Block on detection"
    if name.startswith("threshold"):
        return "Tuned threshold rule"
    if name.startswith("oracle"):
        return "Oracle (true labels)"
    if "Bayes detector" in name:
        return "DQN + different detector"
    return name


def threshold_from(summary):
    if summary and "defender" in summary:
        for k in summary["defender"]:
            m = re.match(r"threshold\(block>=([\d.]+), limit>=([\d.]+)\)", k)
            if m:
                return ThresholdPolicy(float(m.group(1)), float(m.group(2)))
    return ThresholdPolicy()


# ------------------------------------------------------------------ scenario tracing
def explain(key, row, obs, q, mask, thr):
    """Plain-English reason for one decision."""
    top, ptop = CLASSES[int(np.argmax(obs[:5]))], float(obs[:5].max())
    p_src, seen = 1 - float(obs[5]), int(round(obs[10] * 10))
    act = f"<b>{row['action']}</b>"
    ctx = (f"The detector reads this flow as <b>{top}</b> ({ptop:.0%} confidence). Over {seen} look(s) at source "
           f"{row['source']} its attack probability is <b>{p_src:.0%}</b>. ")
    if key == "CyberShield DQN":
        names = [f"{a} {v:+.1f}" if mask[i] else f"{a} n/a" for i, (a, v) in enumerate(zip(ACTIONS, q))]
        ctx += (f"Network state: {int(round(obs[13] * 3))} host(s) compromised, {int(round(obs[14] * 2))} honeypot slot(s) free. "
                f"The defender's estimate of expected future return per action: {', '.join(names)}. "
                f"It picks {act}, the best of the available options.")
    elif key == "Tuned threshold rule":
        ctx += (f"Rule: block if attack probability >= {thr.t_block:.2f}, rate-limit if >= {thr.t_limit:.2f}, else allow. "
                f"Here {p_src:.2f} gives {act}.")
    elif key == "Block on detection":
        ctx += f"Rule: block whenever the detector's top class is not normal. Top class is {top}, so {act}."
    elif key == "No defence":
        ctx += f"This policy never intervenes, so the action is always {act}."
    else:
        ctx += f"The oracle reads the true label ({row['true type']}) and chooses {act}. Not deployable."
    return ctx


@st.cache_data(show_spinner=False)
def trace(policy_key: str, seed: int, cond: str):
    det, agent = load_models()
    summary = load_json(os.path.join(RES, "summary.json"))
    thr = threshold_from(summary)
    pol = {"CyberShield DQN": lambda: DQNPolicy(agent), "Tuned threshold rule": lambda: thr,
           "Block on detection": ArgmaxBlock, "No defence": AlwaysAllow, "Oracle (true labels)": OraclePolicy}[policy_key]()
    env = DefenseEnv(det, traffic=STRESS["test" if cond == "normal" else cond])
    obs, info = env.reset(seed=seed)
    brief = {"kind": env.kind.copy(), "stealth": env.stealth.copy(), "anomaly": env.anomaly.copy()}
    mask, rows, obs_log, q_log, mask_log = info["mask"], [], [], [], []
    first_seen = {}
    while True:
        i, kind = env.cur, int(env.kind[env.cur])
        decided_at = env.t + 1
        first_seen.setdefault(i, decided_at)
        o = obs.copy()
        q = (agent.q_values(o)[0] / REWARD_SCALE) if policy_key == "CyberShield DQN" else None
        a = pol(obs, mask, env)
        before = dict(env.tot)
        obs, r, term, _, info = env.step(a)
        mask_log.append(mask.copy())
        mask = info["mask"]
        attack = kind != 0
        outcome = ("attacker stopped" if attack and a in (BLOCK, HONEYPOT) else
                   "attacker let through" if attack and a == ALLOW else
                   "false positive" if (not attack) and a in (BLOCK, HONEYPOT) else "no issue")
        d = lambda k: env.tot[k] - before[k]
        rows.append({"decision": len(rows) + 1, "tick": decided_at, "source": f"S{i}", "true type": CLASSES[kind],
                     "lane": f"S{i}  {CLASSES[kind]}", "detector top class": CLASSES[int(np.argmax(o[:5]))],
                     "P(attack) this flow": round(1 - float(o[0]), 3), "P(attack) source": round(1 - float(o[5]), 3),
                     "action": ACTIONS[a], "outcome": outcome, "reward": round(r, 3),
                     "cum_return": env.ret, "cum_damage": env.tot["damage"], "cum_collateral": env.tot["collateral"],
                     "cum_other": env.tot["action_cost"] + env.tot["compromise_penalty"]})
        obs_log.append(o)
        q_log.append(q)
        if term:
            break
    ep = info["episode"]
    res = []
    for i in range(env.n):
        k, st_ = int(env.kind[i]), int(env.state[i])
        if k:
            res.append("stopped" if st_ in (2, 3) else ("slowed, still active" if st_ == 1 else "still active at end"))
        else:
            res.append("wrongly cut off" if st_ in (2, 3) else ("throttled" if st_ == 1 else "unaffected"))
    src = pd.DataFrame({"source": [f"S{i}" for i in range(env.n)], "true type": [CLASSES[k] for k in env.kind],
                        "first seen (tick)": [first_seen.get(i) for i in range(env.n)],
                        "final state": [STATE_NAMES[s] for s in env.state],
                        "stopped at tick": [int(t) + 1 if t >= 0 else None for t in env.mit_tick],
                        "host compromised": env.comp, "result": res})
    return {"rows": pd.DataFrame(rows), "obs": obs_log, "q": q_log, "mask": mask_log, "sources": src, "ep": ep,
            "brief": brief, "thr": (thr.t_block, thr.t_limit)}


@st.cache_data(show_spinner=False)
def detector_live():
    det, _ = load_models()
    X, y = SyntheticSampler(TEST_PRIORS, TrafficConfig(), None).sample_raw(20_000, np.random.default_rng(SEED_TEST + 1))
    q = det.q_values(X)
    p = q.argmax(1)
    post = det.posterior(X)
    rel, ece = reliability(1 - post[:, 0], (y != 0).astype(float))
    return confusion_matrix(y, p), rel, ece


@st.cache_data(show_spinner=False)
def class_profiles():
    det, _ = load_models()
    rng = np.random.default_rng(5)
    rows = []
    for c, name in enumerate(CLASSES):
        X = det.scaler.transform(make_flows(np.full(3000, c), rng, TrafficConfig(p_stealth=0, p_hard_negative=0)))
        for f, v in zip(FEATURES, X.mean(0)):
            rows.append({"feature": f, "class": name, "z": float(v)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ page header
st.title("CyberShield-RL")
st.markdown('<div class="motto">Stop the attack, not the users. A reinforcement-learning detector and defender, '
            'tested on simulated network traffic.</div>', unsafe_allow_html=True)

det, agent = load_models()
if det is None:
    st.error("No trained detector in `artifacts/`. Run `python train_detector.py` first.")
    st.stop()
summary = load_json(os.path.join(RES, "summary.json"))
seed_study = load_json(os.path.join(RES, "seed_study.json"))
dsum = (summary or {}).get("defender", {})
cfg = DefenseConfig()

tab_over, tab_scn, tab_cmp, tab_det, tab_flow = st.tabs(
    ["Overview", "Scenario walkthrough", "Policy comparison", "Detector diagnostics", "Flow inspector"])

# ================================================================== Overview
with tab_over:
    c1, c2 = st.columns([1.15, 1])
    with c1:
        st.subheader("What this system does")
        st.markdown(
            "Networks are attacked by several sources at once, while legitimate users keep working. "
            "CyberShield-RL has two learned components:\n\n"
            "1. **Detector** (a DQN) looks at one network flow's 13 statistics and decides which of five "
            "classes it belongs to: normal, DoS, port-scan, credential attack, or privilege escalation.\n"
            "2. **Defender** (a second DQN) is shown one suspicious source at a time and chooses how to respond. "
            "It must act under uncertainty: every tick an unhandled attacker does more damage, but every "
            "legitimate user it blocks also costs money.\n\n"
            "The defender is where reinforcement learning is genuinely needed, because its choices change "
            "what happens next (a blocked source stays blocked, an attacker left alone escalates).")
    with c2:
        st.subheader("How the pieces connect")
        st.graphviz_chart("""
        digraph G { rankdir=TB; bgcolor="transparent"; nodesep=0.35; ranksep=0.3;
          node [shape=box, style="rounded,filled", fillcolor="#f3f5f7", color="#b8c0c9", fontname="Helvetica", fontsize=11, margin="0.15,0.08"];
          edge [color="#5b6675", fontname="Helvetica", fontsize=9];
          flow [label="Network flow\\n13 statistics"];
          det  [label="Detector DQN\\n5 classes", fillcolor="#dbe7f3"];
          post [label="Attack probability\\nper flow and per source"];
          def  [label="Defender DQN\\nchooses a response", fillcolor="#dbe7f3"];
          act  [label="ALLOW / RATE_LIMIT\\nBLOCK / HONEYPOT"];
          net  [label="Network\\n(attackers keep acting)"];
          flow -> det; det -> post [label="Q-values to\\nprobabilities"]; post -> def; def -> act; act -> net;
          net -> def [label="damage, compromises,\\nnext source", style=dashed];
        }""")
        st.markdown(f'<div class="small">Reward each tick = minus (attack damage + cost of disrupting benign users + '
                    f'action cost), with a one-off penalty of {cfg.compromise_penalty:g} when a credential attack succeeds. '
                    f'The scenario length is {cfg.episode_len} ticks with {cfg.min_sources} to {cfg.max_sources} sources, '
                    f'about {cfg.p_attacker:.0%} of them attackers.</div>', unsafe_allow_html=True)

    st.subheader("Responses available to the defender")
    st.dataframe(pd.DataFrame([
        {"action": "ALLOW", "effect": "Pass traffic (also lifts a rate limit)",
         "cost if source is benign": "none", "effect on an attacker": "full damage continues"},
        {"action": "RATE_LIMIT", "effect": "Throttle; reversible",
         "cost if source is benign": f"{cfg.collateral[1]} per tick",
         "effect on an attacker": f"damage cut to {cfg.attack_factor[1]:.0%}; slows but does not stop a break-in"},
        {"action": "BLOCK", "effect": "Drop the source",
         "cost if source is benign": f"{cfg.collateral[2]} per tick for the rest of the episode",
         "effect on an attacker": "damage stops"},
        {"action": "HONEYPOT", "effect": "Divert to a sandbox (2 slots only)",
         "cost if source is benign": f"{cfg.collateral[3]} per tick",
         "effect on an attacker": f"damage cut to {cfg.attack_factor[3]:.0%}; costs {cfg.action_cost[3]} to set up"}]),
        hide_index=True, width="stretch")

    st.subheader("Headline result (200 held-out scenarios)")
    if dsum:
        order = ["always-allow", "detector-argmax", "threshold", "CyberShield DQN", "oracle"]
        pick = {k: next((n for n in dsum if n.startswith(k)), None) for k in order}
        cols = st.columns(4)
        for col, k, label in zip(cols, ["always-allow", "threshold", "CyberShield DQN", "oracle"],
                                 ["No defence", "Tuned threshold rule", "CyberShield DQN", "Oracle (upper bound)"]):
            v = dsum[pick[k]]
            col.metric(label, f"{v['return']:.1f}", f"± {v['ci95']:.1f} (95% CI)", delta_color="off")
        st.caption("Mean episode return; closer to 0 is better. The oracle sees true labels and cannot be deployed.")
        pr = dsum.get("paired_dqn_minus_threshold")
        if pr:
            sig = abs(pr["mean"]) > pr["ci95"]
            note(f"<b>Honest reading.</b> The DQN removes most of the damage compared with no defence. Against a threshold "
                 f"rule that was tuned on validation scenarios, the paired difference is <b>{pr['mean']:+.1f} ± {pr['ci95']:.1f}</b> "
                 f"(DQN better in {pr['dqn_better_frac']:.0%} of scenarios). "
                 + ("That gap is larger than its confidence interval."
                    if sig else "The interval includes zero, so this simulator does not show the DQN beating a well-tuned rule. "
                                "The large gap to the oracle comes mostly from detector uncertainty.")
                 + (f" Across {len(seed_study['agents'])} independently trained DQNs the mean return is "
                    f"<b>{np.mean([v['return'] for v in seed_study['agents'].values()]):.1f}</b> "
                    f"(range {min(v['return'] for v in seed_study['agents'].values()):.1f} to "
                    f"{max(v['return'] for v in seed_study['agents'].values()):.1f}), "
                    f"versus {seed_study['threshold']['return']:.1f} for the rule." if seed_study and seed_study.get("agents") else ""),
                 warn=not sig)
    else:
        st.info("Run `python evaluate.py` to produce the headline numbers.")

# ================================================================== Scenario walkthrough
with tab_scn:
    if agent is None:
        st.warning("No trained defender (`artifacts/defender.pt`). Run `python train_defender.py`.")
    c1, c2, c3 = st.columns(3)
    seed = int(c1.number_input("Scenario seed", min_value=0, value=20_000, step=1,
                               help="Seeds 20000-20199 are the held-out evaluation scenarios."))
    cond = c2.selectbox("Network conditions", ["normal", "drift", "stealth50", "noisy"],
                        format_func=lambda c: {"normal": "Normal (as trained)", "drift": "Traffic drift (new network)",
                                               "stealth50": "Half of attacks are stealthy",
                                               "noisy": "Noisier measurements"}[c])
    keys = [k for k in POLICY_KEYS if agent is not None or k != "CyberShield DQN"]
    chosen = c3.selectbox("Policy to inspect", keys)
    T = {k: trace(k, seed, cond) for k in keys}
    cur = T[chosen]
    rows, ep, brief = cur["rows"], cur["ep"], cur["brief"]
    nd = T["No defence"]["ep"]

    # ---- briefing
    kinds = brief["kind"]
    n_att = int((kinds != 0).sum())
    att_txt = ", ".join(f"{CLASS_LONG[CLASSES[k]]}" + (" (stealthy)" if brief["stealth"][i] > 0 else "")
                        for i, k in enumerate(kinds) if k != 0) or "none"
    n_anom = int((brief["anomaly"] > 0).sum())
    st.subheader("1. The situation")
    note(f"<b>{len(kinds)} sources</b> are active: <b>{len(kinds) - n_att} legitimate</b>"
         + (f" ({n_anom} of them look suspicious, like a flash crowd)" if n_anom else "")
         + f" and <b>{n_att} attacker(s)</b>: {att_txt}. "
         f"With no defence this scenario costs <b>{-nd['return']:.1f}</b> reward units "
         f"({nd['damage']:.1f} damage, {nd['compromises']} host(s) compromised). "
         f"<span class='small'>The agent does not see these labels; it sees only detector output.</span>")

    m = st.columns(5)
    m[0].metric("Episode return", f"{ep['return']:.1f}", f"{ep['return'] - nd['return']:+.1f} vs no defence", help="Closer to 0 is better.")
    m[1].metric("Attack damage", f"{ep['damage']:.1f}")
    m[2].metric("Legit users disrupted", f"{ep['collateral']:.1f}", help="Cost of throttling or blocking legitimate sources.")
    m[3].metric("Hosts compromised", ep["compromises"])
    m[4].metric("Attackers stopped", f"{ep['attackers_mitigated']} of {ep['n_attackers']}")

    def with_end(df):
        """Append a closing row at the last tick so cumulative charts include the end-of-episode remainder."""
        last = df.iloc[[-1]].copy()
        last["tick"] = cfg.episode_len
        return pd.concat([df, last], ignore_index=True)

    # ---- decisions swimlane
    st.subheader("2. What the policy did, source by source")
    lanes = sorted(rows["lane"].unique(), key=lambda s: int(s.split()[0][1:]))
    base = alt.Chart(rows).encode(y=alt.Y("lane:N", sort=lanes, title=None),
                                  x=alt.X("tick:Q", title="tick (time)", scale=alt.Scale(domain=[0, cfg.episode_len])))
    pts = base.mark_circle(size=130, opacity=0.95).encode(
        color=alt.Color("action:N", scale=ACTION_SCALE, title="Action"),
        tooltip=["decision", "tick", "source", "true type", "detector top class", "P(attack) source", "action", "outcome"])
    bad = base.transform_filter(alt.FieldOneOfPredicate(field="outcome", oneOf=["false positive", "attacker let through"])).mark_point(
        shape="cross", size=420, strokeWidth=3, filled=False, color=INK).encode(
        tooltip=["decision", "tick", "source", "true type", "action", "outcome"])
    show(pts + bad, h=34 * len(lanes) + 40)
    st.markdown('<div class="small">Each coloured dot is one decision about one source; the lane label gives its true type. '
                'A <b>black cross</b> marks a mistake: blocking a legitimate source, or allowing an attacker through. '
                'Hover a dot for details.</div>', unsafe_allow_html=True)

    cL, cR = st.columns(2)
    with cL:
        st.subheader("3. Where the cost came from")
        long = with_end(rows).melt(id_vars=["tick"], value_vars=["cum_damage", "cum_collateral", "cum_other"], var_name="k", value_name="v")
        long["Cost"] = long["k"].map({"cum_damage": "Attack damage", "cum_collateral": "Legit users disrupted",
                                      "cum_other": "Action cost & compromises"})
        area = alt.Chart(long).mark_area(interpolate="step-after", opacity=0.9).encode(
            x=alt.X("tick:Q", title="tick", scale=alt.Scale(domain=[0, cfg.episode_len])), y=alt.Y("v:Q", title="cumulative cost"),
            color=alt.Color("Cost:N", scale=alt.Scale(domain=list(COST_COLORS), range=list(COST_COLORS.values()))),
            order=alt.Order("Cost:N"))
        show(area, h=260)
    with cR:
        st.subheader("4. The same scenario under every policy")
        line = pd.concat([with_end(t["rows"])[["tick", "cum_return"]].assign(Policy=k) for k, t in T.items()])
        ln = alt.Chart(line).mark_line(interpolate="step-after", strokeWidth=2.2).encode(
            x=alt.X("tick:Q", title="tick", scale=alt.Scale(domain=[0, cfg.episode_len])), y=alt.Y("cum_return:Q", title="cumulative return"),
            color=alt.Color("Policy:N", scale=alt.Scale(domain=keys, range=[ACCENT, "#e0a526", "#2a7f9e", "#c0392b", "#8a96a3"][:len(keys)] if agent is not None else None)),
            strokeDash=alt.condition(alt.datum.Policy == "Oracle (true labels)", alt.value([5, 4]), alt.value([1, 0])))
        show(ln, h=260)

    cost = pd.DataFrame([{"Policy": k, "Cost": "Attack damage", "v": t["ep"]["damage"]} for k, t in T.items()]
                        + [{"Policy": k, "Cost": "Legit users disrupted", "v": t["ep"]["collateral"]} for k, t in T.items()]
                        + [{"Policy": k, "Cost": "Action cost & compromises",
                            "v": -t["ep"]["return"] - t["ep"]["damage"] - t["ep"]["collateral"]} for k, t in T.items()])
    bars = alt.Chart(cost).mark_bar().encode(
        y=alt.Y("Policy:N", sort=keys, title=None), x=alt.X("v:Q", title="total cost (lower is better)"),
        color=alt.Color("Cost:N", scale=alt.Scale(domain=list(COST_COLORS), range=list(COST_COLORS.values()))),
        tooltip=["Policy", "Cost", alt.Tooltip("v:Q", format=".1f")])
    show(bars, h=190)

    # ---- sources table + decision inspector
    st.subheader("5. Outcome per source")
    st.dataframe(cur["sources"], hide_index=True, width="stretch")

    st.subheader("6. Why did it choose that? (decision inspector)")
    k = st.slider("Decision number", 1, len(rows), 1, help="Step through the policy's decisions in order.")
    r, o, q, mk = rows.iloc[k - 1], cur["obs"][k - 1], cur["q"][k - 1], cur["mask"][k - 1]
    note(explain(chosen, r, o, q, mk, ThresholdPolicy(*cur["thr"])) +
         f"<br><span class='small'>Ground truth (hidden from the agent): this source is <b>{r['true type']}</b>. "
         f"Result: <b>{r['outcome']}</b>. Reward for this step: {r['reward']:+.2f}.</span>", warn=r["outcome"] in ("false positive", "attacker let through"))
    i1, i2 = st.columns(2)
    with i1:
        pdf = pd.DataFrame({"class": CLASSES, "probability": o[:5], "kind": ["flow"] * 5})
        pe = pd.DataFrame({"class": CLASSES, "probability": o[5:10], "kind": ["source summary"] * 5})
        ch = alt.Chart(pd.concat([pdf, pe])).mark_bar().encode(
            x=alt.X("class:N", sort=CLASSES, title=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("probability:Q", scale=alt.Scale(domain=[0, 1])),
            xOffset="kind:N", color=alt.Color("kind:N", scale=alt.Scale(range=["#9fb6cd", ACCENT]), title=None)).properties(title="What the detector believes")
        show(ch, h=240)
    with i2:
        if q is not None:
            qd = pd.DataFrame({"action": ACTIONS, "value": q, "available": mk})
            qd = qd[qd["available"]].copy()
            qd["extra cost"] = qd["value"].max() - qd["value"]       # 0 for the best available action
            qd["chosen"] = qd["action"] == r["action"]
            b = alt.Chart(qd).encode(x=alt.X("action:N", sort=list(ACTIONS), title=None, axis=alt.Axis(labelAngle=0)),
                                     y=alt.Y("extra cost:Q", title="extra expected cost vs. best option"))
            qc = (b.mark_bar().encode(color=alt.Color("action:N", scale=ACTION_SCALE, legend=None),
                                      opacity=alt.condition(alt.datum.chosen, alt.value(1.0), alt.value(0.4)),
                                      tooltip=["action", alt.Tooltip("value:Q", title="expected return", format=".2f")])
                  + b.mark_text(dy=-8, fontSize=12, color=INK).encode(text=alt.Text("extra cost:Q", format=".2f"))
                  ).properties(title="What the defender expects from each action")
            show(qc, h=240)
            st.markdown('<div class="small">Bars show how much <b>worse</b> each option is expected to be than the best one '
                        '(zero = best). The chosen action is solid. Close bars mean the defender is genuinely unsure.</div>', unsafe_allow_html=True)
        else:
            st.markdown("This policy is a fixed rule, so there are no learned action values to show. The reasoning above is the whole rule.")
    st.dataframe(rows.drop(columns=["lane", "cum_damage", "cum_collateral", "cum_other"]), hide_index=True, width="stretch", height=260)

# ================================================================== Policy comparison
with tab_cmp:
    if not dsum:
        st.info("Run `python evaluate.py` to populate this tab.")
    else:
        recs = [{"Policy": pretty(k), "return": v["return"], "ci": v["ci95"], "damage": v["damage"], "collateral": v["collateral"],
                 "compromises": v["compromises"], "attackers_stopped": v["attackers_mitigated"], "benign_cut_off": v["benign_mitigated"]}
                for k, v in dsum.items() if isinstance(v, dict) and "damage" in v]
        df = pd.DataFrame(recs)
        df["other"] = -df["return"] - df["damage"] - df["collateral"]
        order = df.sort_values("return", ascending=False)["Policy"].tolist()
        st.subheader("Average return on 200 held-out scenarios")
        df["lo"], df["hi"] = df["return"] - df["ci"], df["return"] + df["ci"]
        show(alt.Chart(df).encode(y=alt.Y("Policy:N", sort=order, title=None)).mark_rule(strokeWidth=2, color=MUTED).encode(
            x=alt.X("lo:Q", title="mean episode return (closer to 0 is better), 95% CI"), x2="hi:Q")
            + alt.Chart(df).mark_circle(size=170).encode(y=alt.Y("Policy:N", sort=order), x="return:Q",
                                                         color=alt.condition(alt.datum.Policy == "CyberShield DQN", alt.value("#c0392b"), alt.value(ACCENT)),
                                                         tooltip=["Policy", alt.Tooltip("return:Q", format=".1f")]), h=240)
        pr = dsum.get("paired_dqn_minus_threshold")
        if pr:
            note(f"Paired over the same scenarios, DQN minus tuned threshold = <b>{pr['mean']:+.2f} ± {pr['ci95']:.2f}</b>; "
                 f"DQN wins in {pr['dqn_better_frac']:.0%} of scenarios. Overlapping intervals mean the evidence is not strong enough to rank them.")

        cA, cB = st.columns(2)
        with cA:
            st.subheader("Where each policy loses reward")
            cost = df.melt(id_vars=["Policy"], value_vars=["damage", "collateral", "other"], var_name="k", value_name="v")
            cost["Cost"] = cost["k"].map({"damage": "Attack damage", "collateral": "Legit users disrupted", "other": "Action cost & compromises"})
            show(alt.Chart(cost).mark_bar().encode(
                y=alt.Y("Policy:N", sort=order, title=None), x=alt.X("v:Q", title="average cost per scenario"),
                color=alt.Color("Cost:N", scale=alt.Scale(domain=list(COST_COLORS), range=list(COST_COLORS.values()))),
                tooltip=["Policy", "Cost", alt.Tooltip("v:Q", format=".1f")]), h=290)
        with cB:
            st.subheader("The trade-off: damage vs disruption")
            sc = df[df["Policy"] != "No defence"]
            base = alt.Chart(sc).encode(x=alt.X("collateral:Q", title="harm to legitimate users"), y=alt.Y("damage:Q", title="attack damage"))
            show(base.mark_circle(size=150).encode(color=alt.Color("Policy:N", legend=None), tooltip=["Policy", "damage", "collateral"])
                 + base.mark_text(dy=-12, align="left", dx=6, fontSize=11, color=INK).encode(text="Policy:N"), h=290)
            st.markdown('<div class="small">Lower-left is better. Excludes "No defence" (damage far off the scale).</div>', unsafe_allow_html=True)

        cC, cD = st.columns(2)
        with cC:
            st.subheader("What the DQN does for each kind of source")
            sh = dsum.get("dqn_action_share_by_true_type")
            if sh:
                hm = pd.DataFrame([{"true type": c, "action": a, "share": v} for c, d in sh.items() for a, v in d.items()])
                base = alt.Chart(hm).encode(x=alt.X("action:N", sort=list(ACTIONS), title=None, axis=alt.Axis(labelAngle=0)),
                                            y=alt.Y("true type:N", sort=list(CLASSES), title=None))
                show(base.mark_rect().encode(color=alt.Color("share:Q", scale=alt.Scale(scheme="blues", domain=[0, 1]), legend=None))
                     + base.mark_text(fontSize=12).encode(text=alt.Text("share:Q", format=".0%"),
                                                          color=alt.condition(alt.datum.share > 0.5, alt.value("white"), alt.value(INK))), h=230)
                st.markdown('<div class="small">Rows sum to 100%. Credential and privilege attacks get mostly RATE_LIMIT, '
                            'which slows them but does not stop a break-in: a symptom of detector uncertainty on stealthy attacks.</div>', unsafe_allow_html=True)
        with cD:
            st.subheader("Robustness to conditions not seen in training")
            stress = dsum.get("stress", {})
            if stress:
                sd = pd.DataFrame([{"condition": {"drift": "traffic drift", "stealth50": "50% stealthy attacks", "noisy": "noisier"}[c],
                                    "Policy": pretty(p), "return": v["return"], "ci": v["ci95"]}
                                   for c, d in stress.items() for p, v in d.items() if "allow" not in p])
                show(alt.Chart(sd).mark_bar().encode(
                    x=alt.X("condition:N", title=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("return:Q", title="mean return (closer to 0 is better)"),
                    xOffset="Policy:N", color=alt.Color("Policy:N", scale=alt.Scale(range=[ACCENT, "#e0a526"]), title=None),
                    tooltip=["condition", "Policy", alt.Tooltip("return:Q", format=".1f")]), h=230)

        if seed_study and seed_study.get("agents"):
            st.subheader("Does it depend on the training seed?")
            sd = pd.DataFrame([{"run": k, "return": v["return"], "ci": v["ci95"]} for k, v in seed_study["agents"].items()])
            sd["lo"], sd["hi"] = sd["return"] - sd["ci"], sd["return"] + sd["ci"]
            thr_ret = seed_study["threshold"]["return"]
            show(alt.Chart(sd).mark_rule(color=MUTED, strokeWidth=2).encode(x=alt.X("run:N", title="independently trained DQN defender", axis=alt.Axis(labelAngle=0)),
                                                                         y=alt.Y("lo:Q", title="mean return"), y2="hi:Q")
                 + alt.Chart(sd).mark_circle(size=170, color="#c0392b").encode(x="run:N", y="return:Q")
                 + alt.Chart(pd.DataFrame({"y": [thr_ret]})).mark_rule(strokeDash=[6, 4], color=ACCENT).encode(y="y:Q"), h=240)
            st.markdown('<div class="small">Dashed line: tuned threshold rule on the same scenarios.</div>', unsafe_allow_html=True)

        with st.expander("Full numbers"):
            st.dataframe(df[["Policy", "return", "ci", "damage", "collateral", "compromises", "attackers_stopped", "benign_cut_off"]].round(3),
                         hide_index=True, width="stretch")
            st.caption("'Random actions' stops every source by chance, which is why its stopped and cut-off rates are both 100%.")

# ================================================================== Detector diagnostics
with tab_det:
    cm, rel, ece = detector_live()
    st.subheader("What each kind of traffic looks like")
    prof = class_profiles()
    base = alt.Chart(prof).encode(x=alt.X("class:N", sort=list(CLASSES), title=None, axis=alt.Axis(labelAngle=0, orient="top")),
                                  y=alt.Y("feature:N", sort=list(FEATURES), title=None))
    show(base.mark_rect().encode(color=alt.Color("z:Q", scale=alt.Scale(scheme="blueorange", domainMid=0, domain=[-3, 3]), title="vs. average traffic"),
                                 tooltip=["feature", "class", alt.Tooltip("z:Q", format="+.2f")]), h=330)
    st.markdown('<div class="small">Average feature value per class, in standard deviations from the training mix. DoS is high packet rate and SYN ratio; '
                'probes touch many ports and hosts; credential attacks show failed logins; privilege attacks show root-level operations '
                'and large outbound transfers. Stealthy attacks blend toward normal, which is why they are hard.</div>', unsafe_allow_html=True)

    cA, cB = st.columns(2)
    with cA:
        st.subheader("Where the detector is right and wrong")
        rn = cm / cm.sum(1, keepdims=True)
        cmd = pd.DataFrame([{"true": CLASSES[i], "predicted": CLASSES[j], "share": rn[i, j], "n": int(cm[i, j])} for i in range(5) for j in range(5)])
        b = alt.Chart(cmd).encode(x=alt.X("predicted:N", sort=list(CLASSES), axis=alt.Axis(labelAngle=0)), y=alt.Y("true:N", sort=list(CLASSES)))
        show(b.mark_rect().encode(color=alt.Color("share:Q", scale=alt.Scale(scheme="blues", domain=[0, 1]), legend=None), tooltip=["true", "predicted", "n"])
             + b.mark_text(fontSize=12).encode(text=alt.Text("share:Q", format=".0%"),
                                               color=alt.condition(alt.datum.share > 0.5, alt.value("white"), alt.value(INK))), h=300)
        st.markdown(f'<div class="small">Row-normalised, 20,000 test flows at realistic class frequencies. '
                    f'{rn[4, 0]:.0%} of privilege-escalation flows are called normal: the costliest error.</div>', unsafe_allow_html=True)
    with cB:
        st.subheader("Can the attack probabilities be trusted?")
        rd = pd.DataFrame(rel, columns=["bin", "predicted", "observed", "n"])
        diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(strokeDash=[5, 4], color=MUTED).encode(x="x:Q", y="y:Q")
        line = alt.Chart(rd).mark_line(point=alt.OverlayMarkDef(size=70, color=ACCENT), color=ACCENT).encode(
            x=alt.X("predicted:Q", title="predicted P(attack)", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("observed:Q", title="observed attack frequency", scale=alt.Scale(domain=[0, 1])), tooltip=["predicted", "observed", "n"])
        show(diag + line, h=300)
        st.markdown(f'<div class="small">Calibration error {ece:.3f}. Below the dashed line means the detector over-states attack '
                    f'risk in the middle range, so it errs toward caution.</div>', unsafe_allow_html=True)

    if summary:
        dd = summary["detector"]
        models = list(dd["test"].keys())
        cC, cD = st.columns(2)
        with cC:
            st.subheader("Recall per class, by model")
            rec = pd.DataFrame([{"model": m, "class": c, "recall": dd["test"][m]["per_class_recall"][c]} for m in models for c in CLASSES if "Gaussian" not in m])
            show(alt.Chart(rec).mark_bar().encode(
                x=alt.X("class:N", sort=list(CLASSES), title=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("recall:Q", scale=alt.Scale(domain=[0, 1])),
                xOffset="model:N", color=alt.Color("model:N", title=None, scale=alt.Scale(scheme="tableau10")), tooltip=["model", "class", alt.Tooltip("recall:Q", format=".2f")]), h=300)
        with cD:
            st.subheader("Reward under stress, by model")
            sr = pd.DataFrame([{"condition": c, "model": m, "reward": dd[c][m]["mean_reward"]} for c in STRESS for m in models if "Gaussian" not in m])
            show(alt.Chart(sr).mark_bar().encode(
                x=alt.X("condition:N", sort=list(STRESS), title=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("reward:Q", title="mean reward per flow (higher is better)"),
                xOffset="model:N", color=alt.Color("model:N", title=None, scale=alt.Scale(scheme="tableau10")), tooltip=["model", "condition", alt.Tooltip("reward:Q", format=".3f")]), h=300)
        note("The DQN detector matches logistic regression and trails Random Forest slightly. That is expected: detecting one flow at a time "
             "is a <b>contextual bandit</b> (the next flow does not depend on the answer), so RL has no sequential advantage here and is effectively "
             "supervised learning with a cost matrix. The value of RL is in the defender.")

# ================================================================== Flow inspector
with tab_flow:
    st.write("Generate one synthetic flow, then see how the detector scores it and which of its statistics look unusual.")
    a1, a2, a3 = st.columns(3)
    true_cls = a1.selectbox("True class", CLASSES, index=4, format_func=lambda c: f"{c} ({CLASS_LONG[c]})")
    stealth = a2.slider("Stealth (how much it mimics normal traffic)", 0.0, 0.85, 0.0, 0.05)
    fseed = int(a3.number_input("Random seed", 0, 10_000, 0))
    y = CLASSES.index(true_cls)
    flow = make_flows(np.array([y]), np.random.default_rng(fseed), TrafficConfig(p_stealth=0, p_hard_negative=0),
                      stealth=np.array([stealth if y else 0.0]), anomaly=np.zeros(1))
    q, post = det.q_values(flow)[0], det.posterior(flow)[0]
    pred = CLASSES[int(q.argmax())]
    ok = pred == true_cls
    note(f"The detector calls this flow <b>{pred}</b> with {post.max():.0%} probability. The truth is <b>{true_cls}</b>: "
         + ("<b>correct</b>." if ok else "<b>a mistake</b>."), warn=not ok)
    f1, f2 = st.columns(2)
    with f1:
        pdf = pd.DataFrame({"class": CLASSES, "probability": post})
        show(alt.Chart(pdf).mark_bar().encode(x=alt.X("class:N", sort=list(CLASSES), title=None, axis=alt.Axis(labelAngle=0)),
                                              y=alt.Y("probability:Q", scale=alt.Scale(domain=[0, 1])),
                                              color=alt.Color("class:N", scale=CLASS_SCALE, legend=None)).properties(title="Class probabilities"), h=280)
    with f2:
        z = det.scaler.transform(flow)[0]
        zd = pd.DataFrame({"feature": FEATURES, "z": z})
        show(alt.Chart(zd).mark_bar().encode(
            y=alt.Y("feature:N", sort=list(FEATURES), title=None), x=alt.X("z:Q", title="standard deviations from average traffic"),
            color=alt.condition(alt.datum.z > 0, alt.value("#c0392b"), alt.value("#2a7f9e"))).properties(title="Which statistics look unusual"), h=280)
    st.markdown('<div class="small">Try stealth 0 versus 0.8 for a privilege-escalation flow: the unusual statistics shrink toward zero and the '
                'detector\'s answer flips to normal. That is the failure the defender has to live with.</div>', unsafe_allow_html=True)
