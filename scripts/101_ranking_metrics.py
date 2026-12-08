"""Practical-utility metrics of the consensus predictor: ROC-AUC for pIC50 >= 7 / >= 8, enrichment of true actives in the top 10 % of predictions, Spearman; test (random, scaffold) and external."""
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
rows = []
for sp in [f"{k}82_s{s}" for k in ("random", "scaffold") for s in range(5)]:
    te = np.where(d[sp] == "test")[0]; cmT, cmE = load("chemeleon", sp); dmT, dmE = load("dmpnn", sp)
    q = Pr[(Pr.split == sp) & (Pr.subset == "test")].set_index("idx").loc[te].y_pred.values; qe = Pr[(Pr.split == sp) & (Pr.subset == "ext")].sort_values("idx").y_pred.values
    for sub, yt, pp in (("test", y[te], (cmT + dmT + q) / 3), ("ext", ye, (cmE + dmE + qe) / 3)):
        r = dict(split=sp.split("82")[0], subset=sub, spearman=spearmanr(yt, pp)[0])
        for thr in (7, 8): r[f"AUC_pIC50>={thr}"] = roc_auc_score(yt >= thr, pp); r[f"EF10%_pIC50>={thr}"] = ef(yt, pp, thr); r[f"frac_active>={thr}"] = (yt >= thr).mean()
        rows.append(r)
R = pd.DataFrame(rows); S = R.groupby(["split", "subset"]).mean().round(3); print(S.to_string()); S.to_csv(f"{P}/response/ranking_metrics_consensus.csv")
