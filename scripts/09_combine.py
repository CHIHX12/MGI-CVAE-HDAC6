"""Combine tree/SVR (05), GCN/MLP (07) and ECFP-variant MLP (08) results; build ensembles from saved predictions.
Ensembles (mean of member predictions, per split seed, same test compounds):
   Ens(RF+XGB+SVR)     = 'Ensemble' from 05
   Ens(GCN+MLP)        = neural-network ensemble
   Ens(all5)           = RF, XGB, SVR, GCN, MLP
Reported as mean ± SD over the 5 split seeds (random, scaffold); temporal is a single split."""
import os
import glob, numpy as np, pandas as pd
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from scipy.stats import pearsonr, spearmanr
P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); R = f"{P}/results"
pr = pd.concat([pd.read_csv(f"{R}/predictions_test_ext.csv.gz")] + [pd.read_csv(f) for f in sorted(glob.glob(f"{R}/predictions_nn_*.csv.gz"))])
pr = pr[~pr.y_shuffled]
wide = pr.pivot_table(index=["split", "subset", "idx", "y_true"], columns="model", values="y_pred").reset_index()
wide["Ens(GCN+MLP)"] = wide[["GCN", "MLP"]].mean(axis=1)
wide["Ens(all5)"] = wide[["RF", "XGB", "SVR", "GCN", "MLP"]].mean(axis=1)
wide["Ens(RF+XGB+SVR)"] = wide[["RF", "XGB", "SVR"]].mean(axis=1)
models = ["RF", "XGB", "SVR", "Ens(RF+XGB+SVR)", "GCN", "MLP", "Ens(GCN+MLP)", "Ens(all5)", "1-NN"] + sorted(c for c in wide.columns if c.startswith("MLP-ecfp"))
rows = []
for (sp, sub), d in wide.groupby(["split", "subset"]):
    for m in models:
        if m not in d or d[m].isna().any(): continue
        a, b = d.y_true.values, d[m].values
        rows.append(dict(split=sp, kind=sp.split("_s")[0], subset=sub, model=m, n=len(d), R2=r2_score(a, b), MAE=mean_absolute_error(a, b),
                         RMSE=mean_squared_error(a, b) ** .5, Pearson=pearsonr(a, b)[0], Spearman=spearmanr(a, b)[0]))
M = pd.DataFrame(rows); M.to_csv(f"{R}/combined_metrics_per_split.csv", index=False)
def ms(x): return f"{x.mean():.3f}±{x.std():.3f}" if len(x) > 1 else f"{x.mean():.3f}"
cols = ["R2", "MAE", "RMSE", "Pearson", "Spearman"]
T = M.groupby(["kind", "subset", "model"])[cols].agg(ms).reset_index(); T["mo"] = T.model.map({m: i for i, m in enumerate(models)})
T = T.sort_values(["kind", "subset", "mo"]).drop(columns="mo"); T.to_csv(f"{R}/combined_summary.csv", index=False)
pd.set_option("display.width", 200)
for kind in ["random", "scaffold", "temporal"]:
    print(f"\n===== {kind.upper()} split, TEST ====="); print(T[(T.kind == kind) & (T.subset == "test")].drop(columns=["kind", "subset"]).to_string(index=False))
print("\n===== EXTERNAL (BindingDB patents; models trained on each scaffold split) ====="); print(T[(T.kind == "scaffold") & (T.subset == "ext")].drop(columns=["kind", "subset"]).to_string(index=False))
# train / val / test gap for the NN models (train-only fits; metrics_nn_*.csv has train & val)
nn = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{R}/metrics_nn_*.csv"))]); nn["kind"] = nn.split.str.replace(r"_s\d+", "", regex=True)
G = nn.groupby(["kind", "model", "subset"])[["R2", "MAE", "RMSE"]].agg(ms).reset_index(); G.to_csv(f"{R}/nn_train_val_test.csv", index=False)
print("\n===== NN train/val/test/ext ====="); print(G[G.subset != "ext"].to_string(index=False))
