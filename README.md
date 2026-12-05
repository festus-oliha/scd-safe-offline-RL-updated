# Safety-Shielded Offline RL for Opioid Dosing in Sickle Cell Vaso-Occlusive Crises

Code, data and analysis accompanying the manuscript:

> Olotu, R. O., & Oliha, F. *Safety-shielded conservative offline reinforcement learning for opioid dosing in sickle cell vaso-occlusive crises: an in-silico benchmark with ablation and robustness analyses.* (under review)

This repository extends the original final-year project repository by Ruth Osayomore Olotu ([os4yomore/FYP_CODE](https://github.com/os4yomore/FYP_CODE), BSc Computer Science, Pan-Atlantic University, 2026). The simulator, offline dataset, CQL agent and Streamlit interface come from that project. The `analysis/` folder adds the extended experiments, corrected outcome metrics and statistics reported in the manuscript.

---

## Overview

The project studies offline reinforcement learning for opioid dosing during vaso-occlusive crises (VOC) in sickle cell disease (SCD). A Conservative Q-Learning (CQL) agent is trained on simulated admissions and combined at decision time with a **safety shield** that removes any dose breaking three hard rules (an 80 mg OME rolling 24-hour cap, no doses of 15 mg or more when pain is below 3, no 20 mg dose when tolerance exceeds 0.8).

All evaluation is in silico. No patient data were used.

---

## Repository contents

| File / folder | Description |
|---|---|
| `scd_rl_project.ipynb` | Original notebook: simulator, dataset generation, baselines, CQL training and evaluation |
| `scd_offline_dataset.csv` | Offline dataset: 2,000 simulated admissions (59,462 transitions) |
| `cql_agent.pth` | Original trained CQL weights (seed 42) |
| `app.py` | Streamlit clinician-facing demonstration interface |
| `analysis/` | **Extended analysis for the manuscript** (see below) |
| `requirements.txt` | Python dependencies |

### `analysis/`

| File | Purpose |
|---|---|
| `core.py` | Re-implementation of the simulator, baselines and CQL agent, plus a guideline-informed titration baseline, behaviour cloning, simulator perturbations and corrected metrics |
| `train_all.py` | Trains all agents: CQL α ∈ {0, 0.07, 0.3, 1.0, 3.0}, behaviour cloning, tolerance-hidden CQL and reward-weight variants (5 seeds; 3 for reward variants). Skips models that already exist in `results/nets/` |
| `analyse.py` | Evaluates every policy on the validation and test cohorts and under five simulator misspecifications |
| `stats.py` | Summary tables, paired Wilcoxon tests (Holm-adjusted), bootstrap 95% CIs, rank-biserial effect sizes; writes CSVs to `results/tables/` |
| `figs.py` | Manuscript Figures 2–5, written to `figures/` |
| `results/nets/` | All 47 trained models used in the manuscript |
| `results/tables/` | Result tables reported in the manuscript |

---

## Quick start

Python 3.10+.

```bash
pip install -r requirements.txt
```

**Reproduce the manuscript results** (uses the saved models; about 2 minutes on a laptop):

```bash
cd analysis
python train_all.py   # skips training because the models are already in results/nets/
python analyse.py
python stats.py
python figs.py
```

To retrain from scratch, delete `analysis/results/nets/` first; training takes about 30 minutes on two CPU cores.

**Run the demonstration interface:**

```bash
streamlit run app.py
```

---

## Main results (held-out test cohort, 300 patients)

Horizon mean pain is the mean pain over the full 120-hour horizon, carrying the final value forward after early resolution. Learned agents: mean ± SD over five training seeds.

| Policy | Horizon mean pain (NRS) | Opioid per admission (mg OME) | Rule violations |
|---|---|---|---|
| Fixed protocol | 4.20 | 164.6 | 0 |
| Titration protocol | 3.53 | 223.1 | 0 |
| Oracle heuristic | 3.82 | 199.8 | 0 |
| Random | 3.50 | 200.1 | 0 |
| CQL + shield | 3.85 ± 0.16 | 183.5 ± 10.1 | 0 |
| CQL + shield, tolerance hidden | 3.84 ± 0.13 | 190.7 ± 9.5 | 0 |

Key findings:

- **The shield, not conservative learning, provides the safety guarantee.** Without it, the CQL agent made unsafe choices in 11.5% of admissions and an offline DQN agent in 96.1%.
- **The learned policies form a pain–opioid trade-off.** The CQL agent lowers pain relative to the fixed protocol and uses less opioid than the oracle heuristic, but a simple titration rule achieves lower pain at higher opioid use. Raising the CQL weight α moves the agent towards behaviour cloning.
- **Tolerance input is not needed.** Hiding tolerance from the agent did not worsen outcomes.
- **Policy rankings hold under all five simulator misspecifications.**

See the manuscript for full methods, statistics and limitations.

---

## Important note

This is a **proof-of-concept research benchmark**, not a clinically validated system. The simulator is phenomenological and was not fitted to patient data, and the dose scale is stylised. Nothing here should be used for clinical decisions.

---

## Authors and licence

- **Ruth Osayomore Olotu**: simulator, dataset, CQL agent, notebook, Streamlit interface (original project).
- **Festus Oliha**: extended analysis (`analysis/`), supervision.

Original code © 2026 Ruth Olotu; extended analysis © 2026 Festus Oliha. Both are released under the MIT License (see `LICENSE`).
