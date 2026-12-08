"""Summaries for the AdamW-MLP(ECFP) 8:2 runs.
Tables: per split-type mean±SD over the 5 split seeds for (a) single members (mean over the 5 members), (b) Ens5.
Also: ECFP representation comparison, y-scrambled control, train-vs-test gap, similarity-stratified error, parity plots."""
import os
import glob, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); R = f"{P}/results"
M = []
for f in sorted(glob.glob(f"{R}/metrics_tuned_v2_*.csv")):
    d = pd.read_csv(f); d["repr"] = f.split("metrics_tuned_v2_")[1].replace(".csv", ""); M.append(d)
M = pd.concat(M); M["kind"] = M.split.str.split("_s").str[0].str.replace("82", "")
M["who"] = np.where(M.model == "Ens5", "Ens5", "single")
cols = ["R2", "MAE", "RMSE", "Pearson", "Spearman"]; ms = lambda x: f"{x.mean():.3f}±{x.std():.3f}" if len(x) > 1 else f"{x.mean():.3f}"
real = M[~M.y_shuffled]
# per split first average the 5 single members, then summarise over splits
single = real[real.who == "single"].groupby(["repr", "kind", "split", "subset"])[cols].mean().reset_index(); single["who"] = "single(mean of 5)"
ens = real[real.who == "Ens5"][["repr", "kind", "split", "subset"] + cols].assign(who="Ens5")
A = pd.concat([single, ens]); T = A.groupby(["repr", "kind", "who", "subset"])[cols].agg(ms).reset_index()
T["so"] = T.subset.map({"train": 0, "test": 1, "ext": 2}); T = T.sort_values(["repr", "kind", "so", "who"]).drop(columns="so"); T.to_csv(f"{R}/summary_tuned_v2.csv", index=False)
pd.set_option("display.width", 220)
print("===== MAIN: ECFP4-count MLP, CV-tuned (8:2) =====")
for kind in ["random", "scaffold", "temporal"]:
    print(f"\n-- {kind} --"); print(T[(T["repr"] == "ecfp4_cnt") & (T.kind == kind)].drop(columns=["repr", "kind"]).to_string(index=False))
print("\n===== ECFP representation comparison: TEST R2 (Ens5) / MAE / RMSE =====")
c = A[(A.who == "Ens5") & (A.subset == "test")].groupby(["repr", "kind"])[["R2", "MAE", "RMSE"]].mean().round(3).unstack("kind"); print(c.to_string())
print("\n===== External set (BindingDB patents; trained on each scaffold split), Ens5 =====")
print(T[(T.who == "Ens5") & (T.subset == "ext") & (T.kind == "scaffold")][["repr", "R2", "MAE", "RMSE", "Pearson", "Spearman"]].to_string(index=False))
print("\n===== y-scrambled controls (test, Ens5) =====")
print(M[M.y_shuffled & (M.subset == "test") & (M.who == "Ens5")][["repr", "split", "R2", "MAE", "RMSE"]].round(3).to_string(index=False))

# ---- similarity-stratified error (main representation)
K = np.load(os.environ.get("HDAC6_CACHE", "/tmp/hdac6_cache") + "/minmax_kernel.npy"); df = pd.read_csv(f"{P}/data/processed/HDAC6_clean_with_splits82.csv"); N = len(df)
pr = pd.read_csv(f"{R}/predictions_tuned_v2_ecfp4_cnt.csv.gz"); pr = pr[~pr.y_shuffled]; rows = []
for sp in sorted(pr.split.unique()):
    trn = np.where(df[sp].values == "train")[0]
    for sub in ("test", "ext"):
        d = pr[(pr.split == sp) & (pr.subset == sub)]; rr = d.idx.values.astype(int) + (0 if sub == "test" else N); sim = K[np.ix_(rr, trn)].max(1)
        bins = pd.cut(sim, [0, .4, .5, .6, .7, 1.0], labels=["<0.4", "0.4-0.5", "0.5-0.6", "0.6-0.7", ">=0.7"])
        for b in bins.categories:
            mk = bins == b
            if mk.sum() >= 10:
                rows.append(dict(kind=sp.split("_s")[0].replace("82", ""), subset=sub, sim_bin=b, n=int(mk.sum()), MAE=mean_absolute_error(d.y_true[mk], d.y_pred[mk]), RMSE=mean_squared_error(d.y_true[mk], d.y_pred[mk]) ** .5))
S = pd.DataFrame(rows).groupby(["kind", "subset", "sim_bin"], observed=True).agg(n=("n", "sum"), MAE=("MAE", "mean"), RMSE=("RMSE", "mean")).reset_index()
S.to_csv(f"{R}/by_similarity_tuned_v2.csv", index=False); print("\n===== Error vs max similarity to training set (ECFP4-cnt Ens5) =====\n", S.round(3).to_string(index=False))

# ---- parity plots
fig, ax = plt.subplots(1, 4, figsize=(18, 4.6))
for a, (sp, sub, t) in zip(ax, [("random82_s0", "test", "Random 8:2 – test"), ("scaffold82_s0", "test", "Scaffold 8:2 – test"), ("temporal82", "test", "Temporal 8:2 – test"), ("scaffold82_s0", "ext", "External (BindingDB patents)")]):
    d = pr[(pr.split == sp) & (pr.subset == sub)]
    a.scatter(d.y_true, d.y_pred, s=7, alpha=.45, c="#1f6feb"); a.plot([3.5, 10.5], [3.5, 10.5], "k--", lw=1); a.set_xlim(3.5, 10.5); a.set_ylim(3.5, 10.5)
    a.set_xlabel("experimental pIC50"); a.set_ylabel("predicted pIC50")
    a.set_title(f"{t} [MLP-ECFP4 tuned, Ens5]\nR²={r2_score(d.y_true,d.y_pred):.2f}  MAE={mean_absolute_error(d.y_true,d.y_pred):.2f}  RMSE={mean_squared_error(d.y_true,d.y_pred)**.5:.2f}", fontsize=9)
plt.tight_layout(); plt.savefig(f"{R}/parity_plots_tuned_v2.png", dpi=150)
