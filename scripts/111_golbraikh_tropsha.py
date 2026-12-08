"""Golbraikh-Tropsha external-validation criteria for the consensus predictor (test sets: 5 random + 5 scaffold splits; external BindingDB set), plus Q2_F1/F2/F3-type R2 checks.  Criteria: r2 > 0.6; 0.85 <= k <= 1.15 (or k'); (r2-r0^2)/r2 < 0.1 (or r0'); |r0^2 - r0'^2| < 0.3."""
import os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); W = os.environ.get("CHP_RUNS", "")  # set to the chemprop run directory
d = pd.read_csv(f"{P}/data/processed/HDAC6_clean_with_splits82.csv"); e = pd.read_csv(f"{P}/data/processed/HDAC6_external_with_scaffold.csv"); y = d.pIC50.values; ye = e.pIC50.values
Pr = pd.read_csv(f"{P}/results/predictions_tuned_v2_ecfp6_cnt.csv.gz"); Pr = Pr[(~Pr.y_shuffled) & (Pr.model == "Ens5")]
def load(var, sp):
    od = f"{W}/{var}_{sp}/out"; T = np.mean([pd.read_csv(f"{od}/replicate_{k}/model_0/test_predictions.csv").pIC50.values for k in range(5)], 0); E = np.mean([pd.read_csv(f"{W}/{var}_{sp}/ext_pred_{k}.csv").iloc[:, -1].values for k in range(5)], 0); return T, E
def ef(yt, pp, thr, frac=.1):
    act = yt >= thr; n = max(1, int(round(frac * len(yt)))); top = np.argsort(-pp)[:n]; return act[top].mean() / act.mean() if act.mean() > 0 else np.nan
def gt(yt, yp):
    r2 = np.corrcoef(yt, yp)[0, 1] ** 2; k = (yt * yp).sum() / (yp ** 2).sum(); kp = (yt * yp).sum() / (yt ** 2).sum()
    r0 = 1 - ((yt - k * yp) ** 2).sum() / ((yt - yt.mean()) ** 2).sum(); r0p = 1 - ((yp - kp * yt) ** 2).sum() / ((yp - yp.mean()) ** 2).sum()
    c = dict(r2=r2, k=k, kprime=kp, r0sq=r0, r0psq=r0p, c1=r2 > 0.6, c2=(0.85 <= k <= 1.15) or (0.85 <= kp <= 1.15), c3=((r2 - r0) / r2 < 0.1) or ((r2 - r0p) / r2 < 0.1), c4=abs(r0 - r0p) < 0.3)
    c["all_pass"] = bool(c["c1"] and c["c2"] and c["c3"] and c["c4"]); return c
rows = []
for sp in [f"{k}82_s{s}" for k in ("random", "scaffold") for s in range(5)]:
    te = np.where(d[sp] == "test")[0]; cmT, cmE = load("chemeleon", sp); dmT, dmE = load("dmpnn", sp)
    q = Pr[(Pr.split == sp) & (Pr.subset == "test")].set_index("idx").loc[te].y_pred.values; qe = Pr[(Pr.split == sp) & (Pr.subset == "ext")].sort_values("idx").y_pred.values
    for sub, yt, pp in (("test", y[te], (cmT + dmT + q) / 3), ("ext", ye, (cmE + dmE + qe) / 3)): rows.append(dict(split=sp.split("82")[0], subset=sub, **gt(yt, pp)))
R = pd.DataFrame(rows); S = R.groupby(["split", "subset"]).agg(r2=("r2", "mean"), k=("k", "mean"), kprime=("kprime", "mean"), r0sq=("r0sq", "mean"), r0psq=("r0psq", "mean"), n_splits_all_criteria_passed=("all_pass", "sum"), n_splits=("all_pass", "size")).round(3)
print(S.to_string()); S.reset_index().to_csv(f"{P}/response/golbraikh_tropsha_consensus.csv", index=False)
