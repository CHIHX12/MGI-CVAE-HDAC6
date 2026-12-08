"""Summaries: multi-task all-features, masked MSE vs V3 (Huber + OOF label cleaning); paired differences; isoform tasks; selectivity (held-out test compounds with both measurements)."""
import os
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import ttest_rel, pearsonr, spearmanr
from sklearn.metrics import roc_auc_score, mean_absolute_error
P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); R = f"{P}/results"; SPEC = "ecfp6c_fcfp4c_ap_tt_maccs_avalon_erg_desc"
M = pd.read_csv(f"{R}/metrics_mtclean.csv"); M["kind"] = M.split.str.split("_s").str[0].str.replace("82", "")
ms = lambda x: f"{x.mean():.3f}±{x.std():.3f}" if len(x) > 1 else f"{x.mean():.3f}"; pd.set_option("display.width", 230)
ST = pd.read_csv(f"{R}/metrics_feat_{SPEC}.csv"); ST = ST[ST.model == "Ens5"].assign(variant="ST_MSE", task="HDAC6"); ST["kind"] = ST.split.str.split("_s").str[0].str.replace("82", "")
ST3 = pd.read_csv(f"{R}/metrics_noise.csv"); ST3 = ST3[ST3.variant == "V3_huber_clean"].assign(variant="ST_V3", task="HDAC6"); ST3["kind"] = ST3.split.str.split("_s").str[0].str.replace("82", "")
cols = ["split", "kind", "variant", "subset", "task", "R2", "MAE", "RMSE"]; H = pd.concat([M[M.task == "HDAC6"][cols], ST[cols], ST3[cols]])
print("===== HDAC6 task, all-features: single-task vs multi-task, MSE vs V3 cleaning (mean±SD over split seeds) =====")
for sub in ("test", "ext"):
    print(f"\n-- {sub} --"); print(H[H.subset == sub].groupby(["variant", "kind"])[["R2", "MAE"]].agg(ms).unstack("kind").to_string())
print("\n===== PAIRED differences on HDAC6 (variant - reference) =====")
rows = []
for sub in ("test", "ext"):
    for kind in ("random", "scaffold"):
        for v, ref in (("MT_V3", "MT_MSE"), ("MT_MSE", "ST_MSE"), ("MT_V3", "ST_V3"), ("MT_V3", "ST_MSE")):
            a = H[(H.variant == v) & (H.kind == kind) & (H.subset == sub)].set_index("split"); b = H[(H.variant == ref) & (H.kind == kind) & (H.subset == sub)].set_index("split"); j = a.index.intersection(b.index)
            if len(j) < 2: continue
            d = (a.loc[j, "R2"] - b.loc[j, "R2"]).values; dm = (a.loc[j, "MAE"] - b.loc[j, "MAE"]).values
            rows.append(dict(subset=sub, kind=kind, comparison=f"{v} - {ref}", dR2=f"{d.mean():+.3f}±{d.std():.3f}", dMAE=f"{dm.mean():+.3f}", wins=f"{(d > 0).sum()}/{len(j)}", p=round(ttest_rel(a.loc[j, 'R2'], b.loc[j, 'R2']).pvalue, 3)))
print(pd.DataFrame(rows).to_string(index=False))
print("\n===== Isoform tasks on held-out test compounds: R2 / MAE  (MSE vs V3) =====")
I = M[(M.subset == "test") & (M.task != "HDAC6")].groupby(["kind", "task", "variant"])[["R2", "MAE"]].agg(ms).unstack("variant"); print(I.to_string())
print("\nTemporal split (single):"); print(M[(M.kind == "temporal") & (M.subset == "test")][["task", "variant", "R2", "MAE"]].round(3).to_string(index=False))
# ---- selectivity
Pr = pd.read_csv(f"{R}/predictions_mtclean.csv.gz"); Pr = Pr[Pr.subset == "test"]; sel = []
for (sp, v), d in Pr.groupby(["split", "variant"]):
    w = d.pivot_table(index="idx", columns="task", values=["y_true", "y_pred"])
    for iso in ["HDAC1", "HDAC2", "HDAC3", "HDAC8", "HDAC10"]:
        ok = w[("y_true", "HDAC6")].notna() & w[("y_true", iso)].notna()
        if ok.sum() < 20: continue
        dt = (w[("y_true", "HDAC6")] - w[("y_true", iso)])[ok].values; dp = (w[("y_pred", "HDAC6")] - w[("y_pred", iso)])[ok].values; lab = (dt >= 1).astype(int)
        sel.append(dict(split=sp, kind=sp.split("_s")[0].replace("82", ""), variant=v, isoform=iso, n=int(ok.sum()), pearson=pearsonr(dt, dp)[0], MAE_delta=mean_absolute_error(dt, dp), auc=roc_auc_score(lab, dp) if 0 < lab.sum() < len(lab) else np.nan))
S = pd.DataFrame(sel); S.to_csv(f"{R}/selectivity_mtclean.csv", index=False)
print("\n===== Selectivity (delta pIC50 = HDAC6 - isoform): Pearson / AUC(>=10-fold) =====")
print(S.groupby(["kind", "isoform", "variant"]).agg(pearson=("pearson", ms), MAE_delta=("MAE_delta", ms), AUC=("auc", ms)).unstack("variant").to_string())
