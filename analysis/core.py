"""Faithful re-implementation of the FYP_CODE simulator, baselines and CQL agent,
plus extensions for the manuscript experiments (corrected metrics, ablations,
titration baseline, robustness perturbations). Original logic copied from
scd_rl_project.ipynb; extensions are marked EXT."""
from __future__ import annotations
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.optim as optim
from dataclasses import dataclass, replace
from typing import List, Optional

torch.set_num_threads(1)
MASTER_SEED = 42
DOSE_MG = {0: 0, 1: 5, 2: 10, 3: 15, 4: 20}
N_ACTIONS = 5
MAX_DOSE_24H = 80
STEP_HOURS = 4
MAX_STEPS = 30
WINDOW_STEPS = 6


@dataclass
class PatientProfile:
    patient_id: int
    patient_type: int
    pain_sensitivity: float
    drug_response: float
    tolerance_rate: float
    tolerance_decay: float
    baseline_pain: float


def sample_patient(patient_id, rng):
    r = rng.random()
    if r < 0.4:
        p = (0, rng.uniform(0.3, 0.6), rng.uniform(0.5, 0.8), rng.uniform(0.005, 0.015), rng.uniform(0.03, 0.06), rng.uniform(3.0, 5.0))
    elif r < 0.8:
        p = (1, rng.uniform(0.5, 0.8), rng.uniform(0.35, 0.60), rng.uniform(0.010, 0.025), rng.uniform(0.02, 0.04), rng.uniform(5.0, 7.5))
    else:
        p = (2, rng.uniform(0.7, 1.0), rng.uniform(0.20, 0.45), rng.uniform(0.015, 0.035), rng.uniform(0.01, 0.03), rng.uniform(7.0, 9.5))
    return PatientProfile(patient_id, *p)


@dataclass
class State:
    pain_score: float
    tolerance: float
    cumulative_dose: float
    time_since_crisis: float
    patient_type: int

    def to_array(self):
        return np.array([self.pain_score / 10, self.tolerance, self.cumulative_dose / MAX_DOSE_24H,
                         self.time_since_crisis / (MAX_STEPS * STEP_HOURS), self.patient_type / 2.0], dtype=np.float32)


@dataclass
class Perturb:  # EXT: simulator misspecification for robustness tests
    drug_response: float = 1.0
    pain_sensitivity: float = 1.0
    tolerance_rate: float = 1.0
    noise_sd: float = 0.20
    scaling: float = 1.0


class SCDSimulator:
    def __init__(self, seed=MASTER_SEED, perturb: Perturb = Perturb()):
        self.rng = np.random.default_rng(seed)
        self.pt = perturb
        self.patient = None; self.state = None; self.step_count = 0; self.dose_history = []

    def reset(self, patient_id=0, patient=None):
        self.patient = patient or sample_patient(patient_id, self.rng)
        pt = self.pt
        if (pt.drug_response, pt.pain_sensitivity, pt.tolerance_rate) != (1.0, 1.0, 1.0):
            self.patient = replace(self.patient,
                                   drug_response=self.patient.drug_response * pt.drug_response,
                                   pain_sensitivity=self.patient.pain_sensitivity * pt.pain_sensitivity,
                                   tolerance_rate=self.patient.tolerance_rate * pt.tolerance_rate)
        self.step_count = 0
        self.dose_history = [0.0] * WINDOW_STEPS
        initial_pain = float(np.clip(self.patient.baseline_pain + self.rng.uniform(0.5, 1.5), 0.0, 10.0))
        self.state = State(initial_pain, self.rng.uniform(0.0, 0.2), 0.0, 0.0, self.patient.patient_type)
        return self.state

    def get_safe_actions(self, state):
        safe = []
        for a in range(N_ACTIONS):
            d = DOSE_MG[a]
            if state.cumulative_dose + d > MAX_DOSE_24H: continue
            if state.pain_score < 3.0 and a >= 3: continue
            if state.tolerance > 0.8 and a == 4: continue
            safe.append(a)
        return safe if safe else [0]

    def violated_rules(self, state, action):  # EXT: which rule an action breaks
        d = DOSE_MG[action]; out = []
        if state.cumulative_dose + d > MAX_DOSE_24H: out.append("24h")
        if state.pain_score < 3.0 and action >= 3: out.append("lowpain")
        if state.tolerance > 0.8 and action == 4: out.append("tol")
        return out

    def is_safe(self, state, action):
        return action in self.get_safe_actions(state)

    def step(self, action):
        dose_mg = DOSE_MG[action]
        safety_violation = not self.is_safe(self.state, action)
        rules = self.violated_rules(self.state, action)
        p = self.patient
        natural = p.pain_sensitivity * max(0, p.baseline_pain - self.state.pain_score * 0.7) * 0.18 + self.rng.normal(0, self.pt.noise_sd)
        eff = p.drug_response * (1.0 - 0.6 * self.state.tolerance)
        scaling = {0: 7.0, 1: 7.5, 2: 9.5}[p.patient_type] * self.pt.scaling
        drug_effect = eff * (dose_mg / 20.0) * scaling * (self.state.pain_score / 10.0)
        new_pain = float(np.clip(self.state.pain_score + natural - drug_effect, 0.0, 10.0))
        if dose_mg > 0:
            if p.patient_type == 2:
                tol_delta = p.tolerance_rate * (dose_mg / 20.0) - p.tolerance_decay * 0.4
            else:
                tol_delta = p.tolerance_rate * (dose_mg / 20.0)
        else:
            tol_delta = -p.tolerance_decay
        new_tol = float(np.clip(self.state.tolerance + tol_delta, 0.0, 1.0))
        self.dose_history.append(dose_mg); self.dose_history.pop(0)
        new_cum = float(sum(self.dose_history))
        reward = (10.0 - new_pain) / 10.0 - 0.15 * (dose_mg / 20.0) - 0.2 * new_tol + (-2.0 if safety_violation else 0.0)
        self.step_count += 1
        self.state = State(new_pain, new_tol, new_cum, self.step_count * STEP_HOURS, p.patient_type)
        done = (self.step_count >= MAX_STEPS) or (new_pain <= 1.5)
        return self.state, reward, done, {"safety_violation": safety_violation, "dose_mg": dose_mg, "rules": rules}


# ---------------- baselines (original) ----------------
def random_policy(state, sim, rng):
    return int(rng.choice(sim.get_safe_actions(state)))


def _closest(pref, safe):
    return pref if pref in safe else min(safe, key=lambda a: abs(a - pref))


def standard_protocol_policy(state, sim, rng):
    s = state.pain_score
    pref = 3 if s >= 7 else 2 if s >= 5 else 1 if s >= 3 else 0
    return _closest(pref, sim.get_safe_actions(state))


def reactive_heuristic_policy(state, sim, rng):
    adj = state.pain_score * (1.0 + 0.5 * state.tolerance)
    pref = 4 if adj >= 8.5 else 3 if adj >= 6.5 else 2 if adj >= 4.5 else 1 if adj >= 2.5 else 0
    return _closest(pref, sim.get_safe_actions(state))


class TitrationProtocol:
    """EXT: guideline-informed titration baseline (observable pain only).
    Loosely follows the ASH 2020 / NHLBI 2014 principle of frequent reassessment and
    dose titration until pain is controlled: start from the pain-banded dose; if pain
    has not fallen by >=1 NRS point since the last assessment, escalate one level;
    once pain < 3, step down one level per assessment. Uses only observed pain."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.prev_pain = None; self.prev_action = None

    def __call__(self, state, sim, rng):
        s = state.pain_score
        if self.prev_pain is None:
            pref = 3 if s >= 7 else 2 if s >= 5 else 1 if s >= 3 else 0
        elif s < 3.0:
            pref = max(self.prev_action - 1, 0)
        elif self.prev_pain - s < 1.0:
            pref = min(self.prev_action + 1, 4)
        else:
            pref = self.prev_action
        a = _closest(pref, sim.get_safe_actions(state))
        self.prev_pain, self.prev_action = s, a
        return a


# ---------------- networks & training ----------------
class QNetwork(nn.Module):
    def __init__(self, state_dim=5, n_actions=5, hidden=128):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(state_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_actions))

    def forward(self, x):
        return self.network(x)


S_COLS = ["s0", "s1", "s2", "s3", "s4"]; NS_COLS = ["ns0", "ns1", "ns2", "ns3", "ns4"]


def load_split(path):
    df = pd.read_csv(path)
    eps = np.arange(2000); r = np.random.default_rng(MASTER_SEED); r.shuffle(eps)
    return df, set(eps[:1400]), sorted(eps[1400:1700]), sorted(eps[1700:])


def tensors(train_df, mask_tol=False, reward=None):
    s = train_df[S_COLS].values.astype(np.float32).copy(); ns = train_df[NS_COLS].values.astype(np.float32).copy()
    if mask_tol:
        s[:, 1] = 0.0; ns[:, 1] = 0.0
    r = (train_df["reward"].values if reward is None else reward).astype(np.float32)
    return (torch.from_numpy(s), torch.LongTensor(train_df["action"].values), torch.from_numpy(r),
            torch.from_numpy(ns), torch.FloatTensor(train_df["done"].values.astype(np.float32)))


def train_cql(T, seed, cql_alpha=0.07, n_epochs=150, lr=3e-4, batch_size=256, gamma=0.99, target_update=100):
    states, actions, rewards, next_states, dones = T
    torch.manual_seed(seed); np.random.seed(seed)
    q = QNetwork(); tgt = QNetwork(); tgt.load_state_dict(q.state_dict()); tgt.eval()
    opt = optim.Adam(q.parameters(), lr=lr)
    n = len(states); nb = n // batch_size; step = 0; hist = []
    for ep in range(n_epochs):
        perm = torch.randperm(n); bl = []; cp = []
        for b in range(nb):
            idx = perm[b * batch_size:(b + 1) * batch_size]
            s, a, r, ns, d = states[idx], actions[idx], rewards[idx], next_states[idx], dones[idx]
            qv = q(s); qt = qv.gather(1, a.unsqueeze(1)).squeeze(1)
            with torch.no_grad():
                target = r + gamma * tgt(ns).max(1).values * (1.0 - d)
            bell = nn.MSELoss()(qt, target)
            pen = torch.logsumexp(qv, 1).mean() - qt.mean()
            loss = bell + cql_alpha * pen
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(q.parameters(), 1.0); opt.step()
            step += 1
            if step % target_update == 0: tgt.load_state_dict(q.state_dict())
            bl.append(bell.item()); cp.append(pen.item())
        hist.append((np.mean(bl), np.mean(cp)))
    q.eval(); q.hist = hist
    return q


def train_bc(T, seed, n_epochs=30, lr=1e-3, batch_size=256):
    """EXT: behaviour cloning (supervised imitation of the behaviour policy)."""
    states, actions = T[0], T[1]
    torch.manual_seed(seed); np.random.seed(seed)
    q = QNetwork(); opt = optim.Adam(q.parameters(), lr=lr); n = len(states); nb = n // batch_size
    for ep in range(n_epochs):
        perm = torch.randperm(n)
        for b in range(nb):
            idx = perm[b * batch_size:(b + 1) * batch_size]
            loss = nn.CrossEntropyLoss()(q(states[idx]), actions[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    q.eval(); return q


def net_policy(net, shield=True, mask_tol=False):
    def pol(state, sim, rng):
        x = state.to_array()
        if mask_tol: x = x.copy(); x[1] = 0.0
        with torch.no_grad():
            qv = net(torch.from_numpy(x).unsqueeze(0)).squeeze(0).numpy()
        if shield:
            return max(sim.get_safe_actions(state), key=lambda a: qv[a])
        return int(np.argmax(qv))
    return pol


# ---------------- evaluation ----------------
def evaluate(policy, episode_ids, seed_offset=100000, perturb=Perturb()):
    """Same seeding as the original evaluate_policy_on_split (common random numbers
    across policies). Returns per-episode records with BOTH the original metrics and
    EXT horizon-corrected metrics (terminal pain carried forward to 120 h)."""
    rng = np.random.default_rng(seed_offset)
    recs = []
    for ep_id in episode_ids:
        if hasattr(policy, "reset"): policy.reset()
        sim = SCDSimulator(seed=int(ep_id) + seed_offset, perturb=perturb)
        state = sim.reset(patient_id=int(ep_id))
        pre_pain = []; cum = []; post_pain = []; doses = []; viol = 0; rules = []
        done = False
        while not done:
            a = policy(state, sim, rng)
            ns, r, done, info = sim.step(a)
            pre_pain.append(state.pain_score); cum.append(state.cumulative_dose)
            post_pain.append(ns.pain_score); doses.append(info["dose_mg"])
            viol += int(info["safety_violation"]); rules += info["rules"]
            state = ns
        L = len(post_pain)
        resolved = post_pain[-1] <= 1.5
        horizon = post_pain + [post_pain[-1]] * (MAX_STEPS - L)  # carry forward terminal pain
        recs.append(dict(
            ep=int(ep_id), ptype=sim.patient.patient_type, steps=L,
            # original (thesis) metric components
            o_sum_pain=float(np.sum(pre_pain)), o_n=L, o_final=pre_pain[-1],
            o_at_target=int(np.sum(np.array(pre_pain) < 3.0)), o_cum_sum=float(np.sum(cum)),
            # EXT corrected metrics
            h_mean_pain=float(np.mean(horizon)), h_pct_target=float(np.mean(np.array(horizon) < 3.0) * 100),
            resolved=int(resolved), ttr_h=(L * STEP_HOURS if resolved else np.nan),
            total_mg=float(np.sum(doses)), mean_24h=float(np.mean(cum)),
            violations=viol, rule_24h=rules.count("24h"), rule_lowpain=rules.count("lowpain"), rule_tol=rules.count("tol"),
        ))
    return pd.DataFrame(recs)


def original_summary(df):
    return dict(mean_pain=df.o_sum_pain.sum() / df.o_n.sum(), final_pain=df.o_final.mean(),
                pct_at_target=df.o_at_target.sum() / df.o_n.sum() * 100, mean_cum_dose=df.o_cum_sum.sum() / df.o_n.sum(),
                violations=int(df.violations.sum()))
