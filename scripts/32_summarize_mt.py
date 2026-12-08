"""Summaries for the multi-task (HDAC6 + HDAC1/2/3/8/10) model, compared with the single-task CV-tuned ECFP6 MLP, plus selectivity analysis.
Selectivity: on HDAC6 TEST compounds that carry BOTH a measured HDAC6 and a measured isoform value (isoform labels were held out of training),
compare measured vs predicted delta = pIC50(HDAC6) - pIC50(isoform); report Pearson/Spearman, MAE and ROC-AUC for '>=10-fold HDAC6-selective' (delta >= 1)."""
import os
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, mean_absolute_error
from scipy.stats import pearsonr, spearmanr
P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); R = f"{P}/results"
M = pd.read_csv(f"{R}/metrics_mt_ecfp6_cnt.csv"); M["kind"] = M.split.str.split("_s").str[0].str.replace("82", "")
ms = lambda x: f"{x.mean():.3f}±{x.std():.3f}" if len(x) > 1 else f"{x.mean():.3f}"
cols = ["R2", "MAE", "RMSE", "Pearson", "Spearman"]
S = pd.read_csv(f"{R}/metrics_tuned_v2_ecfp6_cnt.csv"); S = S[(S.model == "Ens5") & (~S.y_shuffled)].copy(); S["kind"] = S.split.str.split("_s").str[0].str.replace("82", "")
pd.set_option("display.width", 220)
print("===== HDAC6 task: multi-task vs single-task (CV-tuned ECFP6-MLP, Ens5), mean±SD over 5 split seeds =====")
rows = []
for kind in ["random", "scaffold", "temporal"]:
    for sub in ["test", "ext"]:
        a = M[(M.kind == kind) & (M.subset == sub) & (M.task == "HDAC6")]; b = S[(S.kind == kind) & (S.subset == sub)]
        if len(a) and len(b): rows.append(dict(split=kind, subset=sub, **{f"MT_{c}": ms(a[c]) for c in ("R2", "MAE", "RMSE")}, **{f"ST_{c}": ms(b[c]) for c in ("R2", "MAE", "RMSE")}))
print(pd.DataFrame(rows).to_string(index=False))
print("\n===== Isoform tasks on held-out test compounds (multi-task, Ens5) =====")
print(M[(M.subset == "test") & (M.task != "HDAC6")].groupby(["kind", "task"])[["n"] + cols].agg({"n": "mean", **{c: ms for c in cols}}).round(3).to_string())
print("\n===== Training-row accounting (leakage controls) =====")
print(M[(M.task == "HDAC6") & (M.subset == "test")][["split", "n_train_rows", "n_HDAC6_train", "n_iso_only_used", "n_iso_only_removed", "epochs", "chosen"]].to_string(index=False))

# ---- selectivity
Pr = pd.read_csv(f"{R}/predictions_mt_ecfp6_cnt.csv.gz"); Pr = Pr[Pr.subset == "test"]; sel = []
for sp, d in Pr.groupby("split"):
    w = d.pivot_table(index="idx", columns="task", values=["y_true", "y_pred"])
    for iso in ["HDAC1", "HDAC2", "HDAC3", "HDAC8", "HDAC10"]:
        ok = w[("y_true", "HDAC6")].notna() & w[("y_true", iso)].notna()
        if ok.sum() < 20: continue
        dt = (w[("y_true", "HDAC6")] - w[("y_true", iso)])[ok].values; dp = (w[("y_pred", "HDAC6")] - w[("y_pred", iso)])[ok].values; lab = (dt >= 1).astype(int)
        sel.append(dict(split=sp, kind=sp.split("_s")[0].replace("82", ""), isoform=iso, n=int(ok.sum()), frac_selective=lab.mean(), pearson=pearsonr(dt, dp)[0], spearman=spearmanr(dt, dp)[0],
                        MAE_delta=mean_absolute_error(dt, dp), auc=roc_auc_score(lab, dp) if 0 < lab.sum() < len(lab) else np.nan))
Sel = pd.DataFrame(sel); Sel.to_csv(f"{R}/selectivity_mt.csv", index=False)
print("\n===== Selectivity (delta pIC50 = HDAC6 - isoform) on held-out test compounds with both measurements =====")
print(Sel.groupby(["kind", "isoform"]).agg(n=("n", "mean"), frac_selective=("frac_selective", "mean"), pearson=("pearson", ms), spearman=("spearman", ms), MAE_delta=("MAE_delta", ms), AUC_10fold=("auc", ms)).round(3).to_string())

# ---- plot: predicted vs measured selectivity (random82_s0 / scaffold82_s0)
fig, ax = plt.subplots(1, 5, figsize=(20, 4))
for a, iso in zip(ax, ["HDAC1", "HDAC2", "HDAC3", "HDAC8", "HDAC10"]):
    d = Pr[Pr.split == "scaffold82_s0"]; w = d.pivot_table(index="idx", columns="task", values=["y_true", "y_pred"]); ok = w[("y_true", "HDAC6")].notna() & w[("y_true", iso)].notna()
    dt = (w[("y_true", "HDAC6")] - w[("y_true", iso)])[ok]; dp = (w[("y_pred", "HDAC6")] - w[("y_pred", iso)])[ok]
    a.scatter(dt, dp, s=8, alpha=.5, c="#1f6feb"); a.plot([-4, 5], [-4, 5], "k--", lw=1); a.axvline(1, c="gray", lw=.8); a.axhline(1, c="gray", lw=.8)
    a.set_title(f"HDAC6–{iso} (scaffold split, n={ok.sum()})\nr={pearsonr(dt, dp)[0]:.2f}", fontsize=9); a.set_xlabel("measured Δ pIC50"); a.set_ylabel("predicted Δ pIC50")
plt.tight_layout(); plt.savefig(f"{R}/selectivity_mt.png", dpi=1200); plt.savefig(f"{R}/selectivity_mt.pdf")
