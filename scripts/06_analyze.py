"""Summaries, similarity-stratified performance, parity plots."""
import os
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); R = f"{P}/results"
M = pd.read_csv(f"{R}/metrics_all.csv"); M["kind"] = M.split.str.replace(r"_s\d+", "", regex=True)
real = M[~M.y_shuffled]
cols = ["R2", "MAE", "RMSE", "Pearson", "Spearman"]
g = real.groupby(["kind", "model", "subset"])[cols].agg(["mean", "std"])
g.columns = [f"{a}_{b}" for a, b in g.columns]; g = g.reset_index()
order = {"train": 0, "val": 1, "test": 2, "ext": 3}; g["o"] = g.subset.map(order)
g = g.sort_values(["kind", "model", "o"]).drop(columns="o"); g.to_csv(f"{R}/summary_metrics.csv", index=False)
fmt = real.copy()
def ms(x): return f"{x.mean():.3f}±{x.std():.3f}" if len(x) > 1 else f"{x.mean():.3f}"
tab = real.groupby(["kind", "model", "subset"])[cols].agg(ms).reset_index(); tab["o"] = tab.subset.map(order)
tab = tab.sort_values(["kind", "subset", "model"], key=lambda s: s.map(order) if s.name == "subset" else s).drop(columns="o")
tab.to_csv(f"{R}/summary_metrics_pretty.csv", index=False)
print(tab[tab.subset.isin(["test", "ext"]) & tab.model.isin(["Ensemble", "RF", "XGB", "SVR", "1-NN", "TrainMean"])].to_string(index=False))
print("\nTRAIN vs TEST R2 (Ensemble):")
print(tab[(tab.model == "Ensemble") & tab.subset.isin(["train", "val", "test"])][["kind", "subset", "R2", "MAE", "RMSE"]].to_string(index=False))
print("\nY-SCRAMBLED controls (test):")
print(M[M.y_shuffled & (M.subset == "test")][["split", "model", "R2", "RMSE"]].round(3).to_string(index=False))

# ---- performance stratified by similarity to training set (MinMax similarity from cached kernel)
K = np.load(os.environ.get("HDAC6_CACHE", "/tmp/hdac6_cache") + "/minmax_kernel.npy")
df = pd.read_csv(f"{P}/data/processed/HDAC6_clean_with_splits.csv"); N = len(df)
pr = pd.read_csv(f"{R}/predictions_test_ext.csv.gz"); pr = pr[~pr.y_shuffled]
rows = []
for sp in sorted(pr.split.unique()):
    lab = df[sp].values; tr = np.where(lab == "train")[0]
    for sub in ("test", "ext"):
        d = pr[(pr.split == sp) & (pr.subset == sub) & (pr.model == "Ensemble")]
        rr = d.idx.values if sub == "test" else N + d.idx.values
        sim = K[np.ix_(rr, tr)].max(1)
        bins = pd.cut(sim, [0, .4, .5, .6, .7, 1.0], labels=["<0.4", "0.4-0.5", "0.5-0.6", "0.6-0.7", ">=0.7"])
        for b in bins.categories:
            m = (bins == b)
            if m.sum() >= 10:
                yt, yp = d.y_true.values[m], d.y_pred.values[m]
                rows.append(dict(split=sp, subset=sub, sim_bin=b, n=int(m.sum()), MAE=mean_absolute_error(yt, yp),
                                 RMSE=mean_squared_error(yt, yp) ** .5, R2=r2_score(yt, yp)))
S = pd.DataFrame(rows); S["kind"] = S.split.str.replace(r"_s\d+", "", regex=True)
S2 = S.groupby(["kind", "subset", "sim_bin"], observed=True).agg(n=("n", "sum"), MAE=("MAE", "mean"), RMSE=("RMSE", "mean")).reset_index()
S2.to_csv(f"{R}/performance_by_similarity.csv", index=False); print("\nBy similarity to training (Ensemble):\n", S2.round(3).to_string(index=False))

# ---- parity plots (seed 0 random / scaffold + temporal + external)
fig, ax = plt.subplots(1, 4, figsize=(18, 4.6))
for a, (sp, sub, ttl) in zip(ax, [("random_s0", "test", "Random split – test"), ("scaffold_s0", "test", "Scaffold split – test"),
                                  ("temporal", "test", "Temporal split – test"), ("scaffold_s0", "ext", "External (BindingDB patents)")]):
    d = pr[(pr.split == sp) & (pr.subset == sub) & (pr.model == "Ensemble")]
    a.scatter(d.y_true, d.y_pred, s=7, alpha=.45, c="#1f6feb"); lo, hi = 3.5, 10.5; a.plot([lo, hi], [lo, hi], "k--", lw=1)
    a.set_xlim(lo, hi); a.set_ylim(lo, hi); a.set_xlabel("experimental pIC50"); a.set_ylabel("predicted pIC50")
    a.set_title(f"{ttl}\nR²={r2_score(d.y_true,d.y_pred):.2f}  MAE={mean_absolute_error(d.y_true,d.y_pred):.2f}  RMSE={mean_squared_error(d.y_true,d.y_pred)**.5:.2f}", fontsize=10)
plt.tight_layout(); plt.savefig(f"{R}/parity_plots.png", dpi=150)
