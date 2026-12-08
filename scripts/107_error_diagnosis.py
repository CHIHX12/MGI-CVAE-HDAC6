"""Where does the consensus predictor's error come from?  (label reliability, pIC50 range, ZBG class, similarity) + a replicate-based noise ceiling."""
import os
import numpy as np, pandas as pd
from sklearn.metrics import r2_score
P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); W = os.environ.get("CHP_RUNS", "")  # set to the chemprop run directory
d = pd.read_csv(f"{P}/data/processed/HDAC6_zbg_class.csv"); Pr = pd.read_csv(f"{P}/results/predictions_tuned_v2_ecfp6_cnt.csv.gz"); Pr = Pr[(~Pr.y_shuffled) & (Pr.model == "Ens5")]
def load(var, sp):
    od = f"{W}/{var}_{sp}/out"; return np.mean([pd.read_csv(f"{od}/replicate_{k}/model_0/test_predictions.csv").pIC50.values for k in range(5)], 0)
rec = []
for sp in [f"{k}82_s{s}" for k in ("random", "scaffold") for s in range(5)]:
    te = np.where(d[sp] == "test")[0]; q = Pr[(Pr.split == sp) & (Pr.subset == "test")].set_index("idx").loc[te].y_pred.values; p = (load("chemeleon", sp) + load("dmpnn", sp) + q) / 3
    r = d.iloc[te][["pIC50", "n_meas", "spread", "zbg"]].copy(); r["pred"] = p; r["split"] = sp; r["kind"] = sp[:3]; rec.append(r)
R = pd.concat(rec); R["err"] = R.pred - R.pIC50
print("overall R2 by kind:", {k: round(np.mean([r2_score(g.pIC50, g.pred) for _, g in R[R.kind == k].groupby("split")]), 3) for k in ("ran", "sca")})
def by(col, bins=None, labels=None):
    x = R.copy(); x["g"] = pd.cut(x[col], bins, labels=labels, include_lowest=True) if bins is not None else x[col]
    return x.groupby(["kind", "g"], observed=True).apply(lambda g: pd.Series(dict(n=len(g) / 5, R2=np.mean([r2_score(h.pIC50, h.pred) for _, h in g.groupby("split") if len(h) > 20]) if len(g) > 100 else np.nan, RMSE=np.sqrt((g.err ** 2).mean()), bias=g.err.mean()))).round(3)
print("\n--- by number of measurements (label reliability)"); print(by("n_meas", [0, 1, 2, 100], ["1", "2", ">=3"]).to_string())
print("\n--- by replicate spread (only n_meas>=2)"); R2_ = R.copy(); R2_ = R2_[R2_.n_meas >= 2]; R2_["g"] = pd.cut(R2_.spread, [-0.01, 0.2, 0.5, 1.01], labels=["<=0.2", "0.2-0.5", "0.5-1"]); print(R2_.groupby(["kind", "g"], observed=True).apply(lambda g: pd.Series(dict(n=len(g) / 5, RMSE=np.sqrt((g.err ** 2).mean())))).round(3).to_string())
print("\n--- by true pIC50 range"); print(by("pIC50", [0, 5, 6, 7, 8, 9, 12], ["<5", "5-6", "6-7", "7-8", "8-9", ">9"]).to_string())
# noise ceiling from replicates in the WHOLE curated set (compounds with n_meas>=2 AFTER aggregation use the median; spread = max-min)
m = d[d.n_meas >= 2]; sd_rep = (m.spread / np.sqrt(2) / 1.0)           # crude: for 2 replicates, range = |x1-x2| -> sd = range/sqrt(2)
var_noise_single = float((sd_rep ** 2).mean()); var_tot = float(d.pIC50.var()); print(f"\nreplicate-based noise: SD of a single measurement ~ {np.sqrt(var_noise_single):.2f} pIC50; total SD {np.sqrt(var_tot):.2f}")
n_mean = d.n_meas.clip(upper=5).mean(); print(f"mean n_meas (capped 5) = {n_mean:.2f};  share of single-measurement compounds = {(d.n_meas==1).mean():.2f}")
single = (d.n_meas == 1).mean(); var_label = single * var_noise_single + (1 - single) * var_noise_single / 3
print(f"expected label-noise variance of the test labels ~ {var_label:.3f}  ->  ceiling R2 for a perfect model ~ {1 - var_label/var_tot:.2f} (rough; only same-lab replicate noise, cross-assay offsets would lower it)")
