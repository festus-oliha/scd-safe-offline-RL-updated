import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); os.chdir(HERE)
DATA = os.path.join(HERE, "..", "scd_offline_dataset.csv")
from core import *
from multiprocessing import Pool
df, tr, val, test = load_split(DATA)
TD = df[df.episode.isin(tr)].reset_index(drop=True)
def rew(wd=0.15, wt=0.2):
    return ((10 - TD.ns0 * 10) / 10 - wd * (TD.dose_mg / 20) - wt * TD.ns1).values
assert np.allclose(rew(), TD.reward.values, atol=1e-4), "reward recomputation mismatch"
SEEDS = [42, 123, 456, 789, 2024]
jobs = []
for a in [0.07, 0.0, 0.3, 1.0, 3.0]:
    for s in SEEDS: jobs.append(("cql", a, s, False, 0.15, 0.2))
for s in SEEDS: jobs.append(("cqlobs", 0.07, s, True, 0.15, 0.2))
for wd, wt in [(0.05, 0.2), (0.30, 0.2), (0.15, 0.1), (0.15, 0.4)]:
    for s in SEEDS[:3]: jobs.append(("cqlrw", 0.07, s, False, wd, wt))
for s in SEEDS: jobs.append(("bc", 0, s, False, 0.15, 0.2))
def run(job):
    kind, a, s, mask, wd, wt = job
    fn = f"results/nets/{kind}_a{a}_s{s}_wd{wd}_wt{wt}.pth"
    if os.path.exists(fn): return fn
    T = tensors(TD, mask_tol=mask, reward=rew(wd, wt))
    q = train_bc(T, s) if kind == "bc" else train_cql(T, s, cql_alpha=a)
    torch.save({"sd": q.state_dict(), "hist": getattr(q, "hist", None)}, fn)
    return fn
if __name__ == "__main__":
    os.makedirs("results/nets", exist_ok=True)
    with Pool(2) as p:
        for i, fn in enumerate(p.imap_unordered(run, jobs)):
            print(i + 1, len(jobs), fn, flush=True)
