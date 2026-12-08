"""Neural-network-only 8:2 results: GCN, MLP(ECFP4 count), Ens(GCN+MLP) [= mean of the two predictions], ECFP variants.
Mean ± SD over the 5 split seeds for random / scaffold; temporal is one split.  Also: similarity-stratified test error,
y-scrambled control, external-set results and parity plots."""
import os
import glob, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from scipy.stats import pearsonr, spearmanr
P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); R = f"{P}/results"
pr = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{R}/predictions82_nn_*.csv.gz"))])
wide = pr.pivot_table(index=["split", "subset", "idx", "y_true", "y_shuffled"], columns="model", values="y_pred").reset_index()
wide["Ens(GCN+MLP)"] = wide[["GCN", "MLP"]].mean(axis=1)                       # as specified: GCN lr 1e-5 + MLP lr 1e-5
HAS3 = "GCN-lr0.001" in wide.columns
if HAS3: wide["Ens(GCN-lr1e-3+MLP)"] = wide[["GCN-lr0.001", "MLP"]].mean(axis=1)   # labelled comparison (GCN lr 1e-3)
models = ["GCN", "MLP", "Ens(GCN+MLP)"] + (["GCN-lr0.001", "Ens(GCN-lr1e-3+MLP)"] if HAS3 else []) + sorted(c for c in wide.columns if c.startswith("MLP-ecfp"))
rows = []
for (sp, sub, sh), d in wide.groupby(["split", "subset", "y_shuffled"]):
    for m in models:
        if m in d and d[m].notna().all():
            a, b = d.y_true.values, d[m].values
            rows.append(dict(split=sp, kind=sp.split("_s")[0].replace("82", ""), subset=sub, y_shuffled=sh, model=m, n=len(d), R2=r2_score(a, b), MAE=mean_absolute_error(a, b),
                             RMSE=mean_squared_error(a, b) ** .5, Pearson=pearsonr(a, b)[0], Spearman=spearmanr(a, b)[0]))
# train metrics come from the per-model metric files (train predictions are not stored)
tr = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{R}/metrics82_nn_*.csv"))]); tr = tr[tr.subset == "train"].copy()
tr["kind"] = tr.split.str.split("_s").str[0].str.replace("82", "")
M = pd.concat([pd.DataFrame(rows), tr[["split", "kind", "subset", "y_shuffled", "model", "n", "R2", "MAE", "RMSE", "Pearson", "Spearman"]]], ignore_index=True)
M.to_csv(f"{R}/combined82_per_split.csv", index=False)
cols = ["R2", "MAE", "RMSE", "Pearson", "Spearman"]; ms = lambda x: f"{x.mean():.3f}±{x.std():.3f}" if len(x) > 1 else f"{x.mean():.3f}"
real = M[~M.y_shuffled]; T = real.groupby(["kind", "subset", "model"])[cols].agg(ms).reset_index()
T["mo"] = T.model.map({m: i for i, m in enumerate(models)}); T["so"] = T.subset.map({"train": 0, "test": 1, "ext": 2})
T = T.sort_values(["kind", "so", "mo"]).drop(columns=["mo", "so"]); T.to_csv(f"{R}/combined82_summary.csv", index=False)
pd.set_option("display.width", 220)
main = ["GCN", "MLP", "Ens(GCN+MLP)"] + (["GCN-lr0.001", "Ens(GCN-lr1e-3+MLP)"] if HAS3 else [])
for kind in ["random", "scaffold", "temporal"]:
    print(f"\n===== {kind.upper()} 8:2 ====="); print(T[(T.kind == kind) & T.model.isin(main)].drop(columns="kind").to_string(index=False))
print("\n===== ECFP variants (MLP), TEST, mean±SD over 5 seeds ====="); print(T[(T.subset == "test") & T.model.str.startswith("MLP")].pivot(index="model", columns="kind", values="R2").to_string())
print("\n===== y-scrambled controls (test) ====="); print(M[M.y_shuffled & (M.subset == "test") & M.model.isin(main)][["split", "model", "R2", "MAE", "RMSE"]].round(3).to_string(index=False))

# ---- test error stratified by MinMax similarity to the training set
K = np.load(os.environ.get("HDAC6_CACHE", "/tmp/hdac6_cache") + "/minmax_kernel.npy"); df = pd.read_csv(f"{P}/data/processed/HDAC6_clean_with_splits82.csv"); N = len(df)
rows = []
for sp in sorted(wide.split.unique()):
    trn = np.where(df[sp].values == "train")[0]
    for sub in ("test", "ext"):
        d = wide[(wide.split == sp) & (wide.subset == sub) & (~wide.y_shuffled)]
        if d.empty: continue
        rr = d.idx.values.astype(int) + (0 if sub == "test" else N); sim = K[np.ix_(rr, trn)].max(1)
        bins = pd.cut(sim, [0, .4, .5, .6, .7, 1.0], labels=["<0.4", "0.4-0.5", "0.5-0.6", "0.6-0.7", ">=0.7"])
        for b in bins.categories:
            mk = bins == b
            if mk.sum() >= 10:
                a, p = d.y_true.values[mk], d["Ens(GCN+MLP)"].values[mk]
                rows.append(dict(split=sp, kind=sp.split("_s")[0].replace("82", ""), subset=sub, sim_bin=b, n=int(mk.sum()), MAE=mean_absolute_error(a, p), RMSE=mean_squared_error(a, p) ** .5))
S = pd.DataFrame(rows).groupby(["kind", "subset", "sim_bin"], observed=True).agg(n=("n", "sum"), MAE=("MAE", "mean"), RMSE=("RMSE", "mean")).reset_index()
S.to_csv(f"{R}/combined82_by_similarity.csv", index=False); print("\n===== Ens(GCN+MLP) error vs similarity to training set =====\n", S.round(3).to_string(index=False))

# ---- parity plots
fig, ax = plt.subplots(1, 4, figsize=(18, 4.6))
for a, (sp, sub, t) in zip(ax, [("random82_s0", "test", "Random 8:2 – test"), ("scaffold82_s0", "test", "Scaffold 8:2 – test"), ("temporal82", "test", "Temporal 8:2 – test"), ("scaffold82_s0", "ext", "External (BindingDB patents)")]):
    d = wide[(wide.split == sp) & (wide.subset == sub) & (~wide.y_shuffled)]; p = d["Ens(GCN+MLP)"]
    a.scatter(d.y_true, p, s=7, alpha=.45, c="#1f6feb"); a.plot([3.5, 10.5], [3.5, 10.5], "k--", lw=1); a.set_xlim(3.5, 10.5); a.set_ylim(3.5, 10.5)
    a.set_xlabel("experimental pIC50"); a.set_ylabel("predicted pIC50")
    a.set_title(f"{t}  [Ens(GCN+MLP)]\nR²={r2_score(d.y_true,p):.2f}  MAE={mean_absolute_error(d.y_true,p):.2f}  RMSE={mean_squared_error(d.y_true,p)**.5:.2f}", fontsize=10)
plt.tight_layout(); plt.savefig(f"{R}/parity_plots_82.png", dpi=150)
