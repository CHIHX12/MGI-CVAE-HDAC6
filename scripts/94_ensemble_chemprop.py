"""Average of CheMeleon-FT Ens5 and D-MPNN Ens5 (fixed 50/50 weights, no tuning on test/external), optionally + ECFP6-MLP Ens5 (equal thirds).  Uses the saved per-model predictions."""
import numpy as np, pandas as pd, os
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from scipy.stats import pearsonr, ttest_rel
P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); W = os.environ.get("CHP_RUNS", "")  # set to the chemprop run directory
d = pd.read_csv(f"{P}/data/processed/HDAC6_clean_with_splits82.csv"); e = pd.read_csv(f"{P}/data/processed/HDAC6_external_with_scaffold.csv"); y = d.pIC50.values; ye = e.pIC50.values
Pr = pd.read_csv(f"{P}/results/predictions_tuned_v2_ecfp6_cnt.csv.gz"); Pr = Pr[(~Pr.y_shuffled) & (Pr.model == "Ens5")]
def load(var, sp):
    od = f"{W}/{var}_{sp}/out"; T = np.mean([pd.read_csv(f"{od}/replicate_{k}/model_0/test_predictions.csv").pIC50.values for k in range(5)], 0); E = np.mean([pd.read_csv(f"{W}/{var}_{sp}/ext_pred_{k}.csv").iloc[:, -1].values for k in range(5)], 0); return T, E
rows = []
for sp in [f"{k}82_s{s}" for k in ("random", "scaffold") for s in range(5)]:
    te = np.where(d[sp] == "test")[0]; cmT, cmE = load("chemeleon", sp); dmT, dmE = load("dmpnn", sp)
    q = Pr[(Pr.split == sp) & (Pr.subset == "test")].set_index("idx").loc[te]; qe = Pr[(Pr.split == sp) & (Pr.subset == "ext")].sort_values("idx"); mlT, mlE = q.y_pred.values, qe.y_pred.values
    combos = {"CheMeleon": (cmT, cmE), "D-MPNN": (dmT, dmE), "ECFP6-MLP": (mlT, mlE), "CheMeleon+D-MPNN": ((cmT + dmT) / 2, (cmE + dmE) / 2), "CheMeleon+D-MPNN+MLP": ((cmT + dmT + mlT) / 3, (cmE + dmE + mlE) / 3)}
    for name, (pt, pe) in combos.items():
        for sub, yt, pp in (("test", y[te], pt), ("ext", ye, pe)): rows.append(dict(model=name, split=sp, subset=sub, R2=r2_score(yt, pp), MAE=mean_absolute_error(yt, pp), RMSE=mean_squared_error(yt, pp) ** .5, Pearson=pearsonr(yt, pp)[0]))
R = pd.DataFrame(rows); R.to_csv(f"{P}/results/metrics_ensemble_chemprop.csv", index=False); R["kind"] = R.split.str[:3]
base = R[R.model == "ECFP6-MLP"].set_index(["split", "subset"])
out = []
for (m, k, s), g in R.groupby(["model", "kind", "subset"], sort=False):
    b = base.loc[[(sp, s) for sp in g.split]]; dd = g.R2.values - b.R2.values
    out.append((m, k, s, round(g.R2.mean(), 3), round(g.MAE.mean(), 3), round(g.RMSE.mean(), 3), round(g.Pearson.mean(), 3), f"{dd.mean():+.3f}", f"{(dd > 0).sum()}/5", round(ttest_rel(g.R2.values, b.R2.values).pvalue, 3) if m != "ECFP6-MLP" else ""))
O = pd.DataFrame(out, columns=["model", "split", "subset", "R2", "MAE", "RMSE", "Pearson", "dR2 vs MLP", "wins", "p"]); print(O.to_string(index=False)); O.to_csv(f"{P}/results/summary_ensemble_chemprop.csv", index=False)
