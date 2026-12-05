import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); os.chdir(HERE)
DATA = os.path.join(HERE, "..", "scd_offline_dataset.csv")
import json, glob
from core import *
from scipy.stats import wilcoxon
from multiprocessing import Pool

df, tr, VAL, TEST = load_split(DATA)
SEEDS = [42, 123, 456, 789, 2024]


def load(fn):
    q = QNetwork(); d = torch.load(fn, weights_only=False); q.load_state_dict(d["sd"]); q.eval(); q.hist = d["hist"]; return q


def nets(kind, a=0.07, wd=0.15, wt=0.2, seeds=SEEDS):
    out = []
    for s in seeds:
        fn = f"results/nets/{kind}_a{a}_s{s}_wd{wd}_wt{wt}.pth"
        if os.path.exists(fn): out.append((s, load(fn)))
    return out


def summ(d):
    return dict(h_mean_pain=d.h_mean_pain.mean(), h_pct_target=d.h_pct_target.mean(), resolved=d.resolved.mean() * 100,
                ttr_h=d.ttr_h.mean(), total_mg=d.total_mg.mean(), mean_24h=d.mean_24h.mean(), violations=int(d.violations.sum()),
                rule_24h=int(d.rule_24h.sum()), rule_lowpain=int(d.rule_lowpain.sum()), rule_tol=int(d.rule_tol.sum()),
                **{f"orig_{k}": v for k, v in original_summary(d).items()})


def eval_job(args):
    name, kind, a, wd, wt, seed, shield, mask, pert, split = args
    torch.set_num_threads(1)
    eps = TEST if split == "test" else VAL
    P = Perturb(**pert)
    if kind == "baseline":
        pol = {"Random": random_policy, "Standard protocol": standard_protocol_policy,
               "Oracle heuristic": reactive_heuristic_policy, "Titration protocol": TitrationProtocol()}[name]
    else:
        q = load(f"results/nets/{kind}_a{a}_s{seed}_wd{wd}_wt{wt}.pth")
        pol = net_policy(q, shield=shield, mask_tol=mask)
    d = evaluate(pol, eps, perturb=P)
    d["policy"] = name; d["seed"] = seed; d["pert"] = json.dumps(pert); d["split"] = split
    return d


BASE = ["Random", "Standard protocol", "Oracle heuristic", "Titration protocol"]
AGENTS = {  # name: (kind, alpha, wd, wt, shield, mask, seeds)
    "CQL + shield (proposed)": ("cql", 0.07, 0.15, 0.2, True, False, SEEDS),
    "CQL, no shield": ("cql", 0.07, 0.15, 0.2, False, False, SEEDS),
    "Offline DQN (alpha=0) + shield": ("cql", 0.0, 0.15, 0.2, True, False, SEEDS),
    "Offline DQN (alpha=0), no shield": ("cql", 0.0, 0.15, 0.2, False, False, SEEDS),
    "CQL alpha=0.3 + shield": ("cql", 0.3, 0.15, 0.2, True, False, SEEDS),
    "CQL alpha=1.0 + shield": ("cql", 1.0, 0.15, 0.2, True, False, SEEDS),
    "CQL alpha=3.0 + shield": ("cql", 3.0, 0.15, 0.2, True, False, SEEDS),
    "Behaviour cloning + shield": ("bc", 0, 0.15, 0.2, True, False, SEEDS),
    "CQL, tolerance hidden + shield": ("cqlobs", 0.07, 0.15, 0.2, True, True, SEEDS),
    "Reward: dose wt 0.05": ("cqlrw", 0.07, 0.05, 0.2, True, False, SEEDS[:3]),
    "Reward: dose wt 0.30": ("cqlrw", 0.07, 0.30, 0.2, True, False, SEEDS[:3]),
    "Reward: tolerance wt 0.1": ("cqlrw", 0.07, 0.15, 0.1, True, False, SEEDS[:3]),
    "Reward: tolerance wt 0.4": ("cqlrw", 0.07, 0.15, 0.4, True, False, SEEDS[:3]),
}
PERTS = {"Nominal": {}, "Drug response -20%": {"drug_response": 0.8}, "Drug response +20%": {"drug_response": 1.2},
         "Tolerance rate x2": {"tolerance_rate": 2.0}, "Noise SD x2": {"noise_sd": 0.4},
         "Pain sensitivity +20%": {"pain_sensitivity": 1.2}}

if __name__ == "__main__":
    jobs = []
    for split in ["test", "val"]:
        for b in BASE: jobs.append((b, "baseline", 0, 0, 0, 0, True, False, {}, split))
        for n, (k, a, wd, wt, sh, m, ss) in AGENTS.items():
            for s in ss: jobs.append((n, k, a, wd, wt, s, sh, m, {}, split))
    for pn, p in PERTS.items():
        if not p: continue
        for b in BASE: jobs.append((b, "baseline", 0, 0, 0, 0, True, False, p, "test"))
        for n in ["CQL + shield (proposed)", "CQL, tolerance hidden + shield"]:
            k, a, wd, wt, sh, m, ss = AGENTS[n]
            for s in ss: jobs.append((n, k, a, wd, wt, s, sh, m, p, "test"))
    with Pool(2) as pool:
        res = pool.map(eval_job, jobs, chunksize=4)
    R = pd.concat(res, ignore_index=True)
    inv = {json.dumps(v): k for k, v in PERTS.items()}
    R["scenario"] = R.pert.map(inv)
    R.to_pickle("results/episodes.pkl")
    print("rows", len(R))
