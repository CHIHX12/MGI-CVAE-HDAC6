"""Feature bake-off summary: CV-tuned MLP (same 4-config grid, 3-fold inner CV, Ens5) with different input representations."""
import os
import glob, numpy as np, pandas as pd
P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); R = f"{P}/results"; rows = []
for f in sorted(glob.glob(f"{R}/metrics_feat_*.csv")):
    d = pd.read_csv(f); spec = f.split("metrics_feat_")[1].replace(".csv", ""); d["spec"] = spec; rows.append(d)
M = pd.concat(rows); M = M[M.model == "Ens5"].copy(); M["kind"] = M.split.str.split("_s").str[0].str.replace("82", "")
M["nsplits"] = M.groupby(["spec", "kind"]).split.transform("nunique")
ms = lambda x: f"{x.mean():.3f}±{x.std():.3f}" if len(x) > 1 else f"{x.mean():.3f}"
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
def tbl(sub):
    t = M[M.subset == sub].groupby(["spec", "kind"]).agg(n=("split", "nunique"), R2=("R2", ms), MAE=("MAE", ms), RMSE=("RMSE", ms), Pearson=("Pearson", ms)).reset_index()
    return t.pivot(index="spec", columns="kind", values=["R2", "MAE"]) 
for sub, title in (("test", "TEST (HDAC6)"), ("ext", "EXTERNAL BindingDB set (models trained on each split's training portion)")):
    print(f"\n===== {title}: mean±SD over split seeds (temporal = single split) ====="); print(tbl(sub).to_string())
t = M[M.subset == "train"].groupby(["spec", "kind"]).R2.mean().unstack().round(3); print("\n===== TRAIN R2 (gap to test shows the remaining over-fitting) =====\n", t.to_string())
best = M[M.subset == "test"].groupby(["spec", "kind"]).R2.mean().unstack(); print("\nmean test R2 (random, scaffold, temporal):\n", best.round(3).to_string())
M.to_csv(f"{R}/summary_features_per_split.csv", index=False)
