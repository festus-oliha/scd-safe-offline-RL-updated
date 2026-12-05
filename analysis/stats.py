import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); os.chdir(HERE)
DATA = os.path.join(HERE, "..", "scd_offline_dataset.csv")
import pandas as pd, numpy as np, json
from scipy.stats import wilcoxon
R = pd.read_pickle("results/episodes.pkl")
R["o_mean_pain_ep"] = R.o_sum_pain / R.o_n
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
def summ(g):
    return pd.Series(dict(
        o_mean_pain=g.o_sum_pain.sum()/g.o_n.sum(), o_final=g.o_final.mean(), o_pct=g.o_at_target.sum()/g.o_n.sum()*100,
        o_cum=g.o_cum_sum.sum()/g.o_n.sum(),
        h_pain=g.h_mean_pain.mean(), h_pct=g.h_pct_target.mean(), resolved=g.resolved.mean()*100, ttr=g.ttr_h.mean(),
        total_mg=g.total_mg.mean(), viol=g.violations.sum(), r24=g.rule_24h.sum(), rlow=g.rule_lowpain.sum(), rtol=g.rule_tol.sum()))
def table(sub):
    per_seed = sub.groupby(["policy","seed"]).apply(summ)
    m = per_seed.groupby("policy").mean(); s = per_seed.groupby("policy").std(ddof=1)
    viol = sub.groupby("policy").violations.sum()
    m["viol_total"] = viol
    return m, s
out = {}
nom = R[(R.scenario=="Nominal")]
for split in ["test","val"]:
    m, s = table(nom[nom.split==split])
    out[split] = (m, s)
    print(f"\n==== {split.upper()} nominal: seed-mean ====\n", m.round(3))
    print(f"---- {split} seed-SD ----\n", s.round(3).dropna(how="all"))
# per-phenotype (test)
t = nom[nom.split=="test"]
ph = t.groupby(["policy","ptype"]).apply(lambda g: pd.Series(dict(h_pain=g.h_mean_pain.mean(), resolved=g.resolved.mean()*100, total_mg=g.total_mg.mean()))).unstack()
print("\n==== phenotype (test) ====\n", ph.round(2))
# paired tests
def perpat(pol, col):
    return t[t.policy==pol].groupby("ep")[col].mean().sort_index()
def rb(d):  # matched-pairs rank-biserial
    d = d[d != 0]; r = pd.Series(np.abs(d)).rank().values
    return (r[d>0].sum() - r[d<0].sum()) / r.sum()
rng = np.random.default_rng(0)
rows = []
ref = "CQL + shield (proposed)"
for col in ["o_mean_pain_ep", "h_mean_pain", "total_mg"]:
    a = perpat(ref, col)
    for b in ["Random","Standard protocol","Oracle heuristic","Titration protocol","Behaviour cloning + shield","CQL, tolerance hidden + shield","Offline DQN (alpha=0) + shield"]:
        bb = perpat(b, col); d = (a - bb).values
        p = wilcoxon(a.values, bb.values).pvalue
        boots = [rng.choice(d, len(d)).mean() for _ in range(5000)]
        rows.append(dict(metric=col, comparator=b, mean_diff=d.mean(), ci_lo=np.percentile(boots,2.5), ci_hi=np.percentile(boots,97.5), p=p, r_rb=rb(d)))
S = pd.DataFrame(rows)
# Holm within each metric
def holm(ps):
    o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for i, idx in enumerate(o):
        run = max(run, min(1, (m-i)*ps[idx])); adj[idx] = run
    return adj
S["p_holm"] = S.groupby("metric").p.transform(lambda x: holm(x.values))
print("\n==== paired tests (agent seed-averaged per patient) ====\n", S.round(4).to_string())
# thesis-style per-seed Wilcoxon on original metric
print("\n==== per-seed Wilcoxon, original per-patient mean pain ====")
for b in ["Random","Standard protocol","Oracle heuristic"]:
    bb = perpat(b, "o_mean_pain_ep")
    ps = [wilcoxon(t[(t.policy==ref)&(t.seed==s)].sort_values("ep").o_mean_pain_ep.values, bb.values).pvalue for s in [42,123,456,789,2024]]
    print(b, np.round(ps,4))
# robustness
rob = R[(R.split=="test")&(R.policy.isin(["Random","Standard protocol","Oracle heuristic","Titration protocol",ref,"CQL, tolerance hidden + shield"]))]
rt = rob.groupby(["scenario","policy","seed"]).apply(lambda g: pd.Series(dict(h_pain=g.h_mean_pain.mean(), resolved=g.resolved.mean()*100, total_mg=g.total_mg.mean(), viol=g.violations.sum()))).groupby(["scenario","policy"]).mean()
print("\n==== robustness ====\n", rt.round(3).to_string())
pd.to_pickle(dict(out=out, ph=ph, S=S, rt=rt), "results/stats.pkl")
# CSV exports (human-readable)
os.makedirs("results/tables", exist_ok=True)
out["test"][0].round(4).to_csv("results/tables/test_summary_seed_mean.csv")
out["test"][1].round(4).to_csv("results/tables/test_summary_seed_sd.csv")
out["val"][0].round(4).to_csv("results/tables/val_summary_seed_mean.csv")
ph.round(4).to_csv("results/tables/test_by_phenotype.csv")
S.round(6).to_csv("results/tables/paired_tests.csv", index=False)
rt.round(4).to_csv("results/tables/robustness.csv")
print("tables written to results/tables/")
