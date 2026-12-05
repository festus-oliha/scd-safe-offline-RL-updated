import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); os.chdir(HERE)
DATA = os.path.join(HERE, "..", "scd_offline_dataset.csv")
import pandas as pd, numpy as np, matplotlib, sys
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = pd.read_pickle("results/episodes.pkl"); T = R[(R.split=="test")&(R.scenario=="Nominal")]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False,
  "axes.edgecolor":"#888","axes.labelcolor":"#222","xtick.color":"#444","ytick.color":"#444","axes.grid":True,"grid.color":"#e6e6e6","grid.linewidth":0.6,"axes.axisbelow":True})
C = {"Standard protocol":"#257de0","Titration protocol":"#f47230","Oracle heuristic":"#00b894","Random":"#f2a600",
     "CQL + shield (proposed)":"#ee7fac","CQL, tolerance hidden + shield":"#008a17"}
M = {"Standard protocol":"s","Titration protocol":"D","Oracle heuristic":"^","Random":"v","CQL + shield (proposed)":"o","CQL, tolerance hidden + shield":"P"}
LBL = {"Standard protocol":"Fixed protocol","CQL + shield (proposed)":"CQL + shield","CQL, tolerance hidden + shield":"CQL (tolerance hidden)"}
ps = T.groupby(["policy","seed"]).agg(p=("h_mean_pain","mean"), mg=("total_mg","mean")).reset_index()
# Fig 2 trade-off
fig, ax = plt.subplots(figsize=(6.3,4.2))
extra = {"Behaviour cloning + shield":"BC + shield","Offline DQN (alpha=0) + shield":"Offline DQN + shield","CQL alpha=1.0 + shield":"CQL α=1.0 + shield"}
first=True
for pol, lab in extra.items():
    g = ps[ps.policy==pol]; ax.scatter(g.mg, g.p, s=14, color="#bbbbbb", zorder=2, label="Ablations (seeds)" if first else None); first=False
for pol in C:
    g = ps[ps.policy==pol]
    if len(g)>1: ax.scatter(g.mg, g.p, s=12, color=C[pol], alpha=0.45, zorder=3, edgecolor="none")
    ax.scatter(g.mg.mean(), g.p.mean(), s=70, color=C[pol], marker=M[pol], edgecolor="white", linewidth=2, zorder=4, label=LBL.get(pol,pol))
ax.set_xlabel("Total opioid per admission (mg oral morphine equivalent)"); ax.set_ylabel("Mean pain over 120 h (NRS, lower is better)")
ax.legend(fontsize=7.5, frameon=False, loc="upper right")
fig.tight_layout(); fig.savefig("figures/fig2_tradeoff.png", dpi=300); plt.close()
# Fig 3 alpha sweep (two panels)
al = [0.0,0.07,0.3,1.0,3.0]; names = ["Offline DQN (alpha=0) + shield","CQL + shield (proposed)","CQL alpha=0.3 + shield","CQL alpha=1.0 + shield","CQL alpha=3.0 + shield"]
fig, axs = plt.subplots(1,2,figsize=(6.6,2.8))
for ax, col, yl in [(axs[0],"p","Mean pain (NRS)"),(axs[1],"mg","Opioid per admission (mg)")]:
    mu = [ps[ps.policy==n][col].mean() for n in names]; sd = [ps[ps.policy==n][col].std() for n in names]
    x = np.arange(5); ax.errorbar(x, mu, yerr=sd, color="#257de0", marker="o", ms=5, lw=2, capsize=3)
    bc = ps[ps.policy=="Behaviour cloning + shield"][col].mean(); ax.axhline(bc, color="#888", ls="--", lw=1)
    ax.text(2.0, bc, "behaviour cloning", fontsize=7, color="#666", ha="center", va="bottom" if col=="p" else "top")
    ax.set_xticks(x); ax.set_xticklabels(["0\n(DQN)","0.07","0.3","1.0","3.0"]); ax.set_xlabel("CQL penalty weight α"); ax.set_ylabel(yl)
fig.tight_layout(); fig.savefig("figures/fig3_alpha.png", dpi=300); plt.close()
# Fig 4 phenotype
pols = list(C); ph = T.groupby(["policy","ptype"]).h_mean_pain.mean().unstack()
fig, ax = plt.subplots(figsize=(6.6,3.0)); w=0.13; x=np.arange(3)
for i,p in enumerate(pols):
    ax.bar(x+(i-2.5)*w, ph.loc[p], width=w-0.02, color=C[p], label=LBL.get(p,p))
ax.set_xticks(x); ax.set_xticklabels(["Mild","Moderate","Severe"]); ax.set_ylabel("Mean pain over 120 h (NRS)")
ax.axhline(3, color="#888", ls=":", lw=1); ax.text(-0.48,3.08,"target < 3",fontsize=7,color="#666",ha="left")
ax.legend(fontsize=7, frameon=False, ncol=3, loc="upper left"); ax.set_ylim(0,7.2)
fig.tight_layout(); fig.savefig("figures/fig4_phenotype.png", dpi=300); plt.close()
# Fig 5 robustness dot plot
Rb = R[(R.split=="test")&(R.policy.isin(pols))]
rt = Rb.groupby(["scenario","policy","seed"]).h_mean_pain.mean().groupby(["scenario","policy"]).mean().unstack()
order = ["Nominal","Drug response -20%","Drug response +20%","Pain sensitivity +20%","Tolerance rate x2","Noise SD x2"]
rt = rt.loc[order]
fig, ax = plt.subplots(figsize=(6.6,3.4)); y = np.arange(len(order))[::-1]
for p in pols:
    ax.scatter(rt[p], y, color=C[p], marker=M[p], s=40, edgecolor="white", linewidth=1, label=LBL.get(p,p), zorder=3)
ax.set_yticks(y); ax.set_yticklabels(order); ax.set_xlabel("Mean pain over 120 h (NRS)")
ax.legend(fontsize=7, frameon=False, bbox_to_anchor=(1.0,1.0), loc="upper left")
fig.tight_layout(); fig.savefig("figures/fig5_robustness.png", dpi=300); plt.close()
print("ok")
