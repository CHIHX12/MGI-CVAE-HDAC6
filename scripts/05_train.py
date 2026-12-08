"""Train/evaluate HDAC6 pIC50 QSAR models on random(x5), scaffold(x5) and temporal 7:2:1 splits.

Protocol (no leakage):
  * hyper-parameters chosen on VAL only; TEST (and the external set) are scored exactly once with the chosen model
  * models are fitted on TRAIN only (val is NOT merged back) so train/val/test numbers are directly comparable
  * features use fixed 2D fingerprints/descriptors (no fitting on test); descriptor clipping/imputation limits were
    computed on the full curated table purely from unlabeled structures (no label information involved)
Models: RF, XGBoost (ECFP4-count + RDKit descriptors); SVR with MinMax(Tanimoto) kernel (ECFP4 counts);
        Ensemble = mean(RF, XGB, SVR); baselines: train-mean and 1-NN (MinMax similarity).
"""
import os, sys, time, itertools, numpy as np, pandas as pd, json
from joblib import Parallel, delayed
from scipy.spatial.distance import cdist
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from scipy.stats import pearsonr, spearmanr
import xgboost as xgb
P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); CACHE = os.environ.get("HDAC6_CACHE", "/tmp/hdac6_cache"); os.makedirs(CACHE, exist_ok=True)
df = pd.read_csv(f"{P}/data/processed/HDAC6_clean_with_splits.csv")
ext = pd.read_csv(f"{P}/data/processed/HDAC6_external_with_scaffold.csv")
F = np.load(f"{P}/data/processed/HDAC6_features.npz")
y = df.pIC50.values; ye = ext.pIC50.values; N = len(df)
Xtree = np.hstack([F["Xc"], F["D"]]).astype(np.float32); Xtree_e = np.hstack([F["Xce"], F["De"]]).astype(np.float32)
Xall_c = np.vstack([F["Xc"], F["Xce"]]).astype(np.float32)

kfile = f"{CACHE}/minmax_kernel.npy"
if os.path.exists(kfile): K = np.load(kfile)
else:
    t = time.time(); s = Xall_c.sum(1)
    def blk(a, b): return cdist(Xall_c[a:b], Xall_c, "cityblock")
    step = 200; L1 = np.vstack(Parallel(n_jobs=32)(delayed(blk)(a, min(a + step, len(Xall_c))) for a in range(0, len(Xall_c), step)))
    S = s[:, None] + s[None, :]; K = ((S - L1) / (S + L1)).astype(np.float32)   # sum(min)/sum(max)
    np.save(kfile, K); print("kernel", K.shape, time.time() - t, flush=True)


def metrics(yt, yp):
    return dict(R2=r2_score(yt, yp), MAE=mean_absolute_error(yt, yp), RMSE=mean_squared_error(yt, yp) ** .5,
                Pearson=pearsonr(yt, yp)[0], Spearman=spearmanr(yt, yp)[0])


def fit_rf(Xtr, ytr, p): return RandomForestRegressor(n_estimators=500, n_jobs=32, random_state=0, **p).fit(Xtr, ytr)
RF_GRID = [dict(max_features=a, min_samples_leaf=b) for a, b in itertools.product([0.1, 0.33], [1, 2])]
XGB_GRID = [dict(max_depth=a, colsample_bytree=b) for a, b in itertools.product([4, 6], [0.2, 0.5])]
SVR_GRID = [dict(C=a, epsilon=b) for a, b in itertools.product([1, 3, 10, 30], [0.05, 0.1])]


def fit_xgb(Xtr, ytr, p, Xva=None, yva=None):
    m = xgb.XGBRegressor(n_estimators=1500, learning_rate=0.03, subsample=0.8, min_child_weight=2, n_jobs=32,
                         tree_method="hist", early_stopping_rounds=50 if Xva is not None else None, random_state=0, **p)
    if Xva is not None: m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    else: m.fit(Xtr, ytr)
    return m


def run(split_col, shuffle_labels=False):
    lab = df[split_col].values
    tr, va, te = [np.where(lab == k)[0] for k in ("train", "val", "test")]
    ytr = y[tr].copy()
    if shuffle_labels: ytr = np.random.RandomState(1).permutation(ytr)
    out = {}   # model -> dict(subset -> pred)
    eidx = N + np.arange(len(ext))
    # ---- RF
    best = min(((np.sqrt(np.mean((fit_rf(Xtree[tr], ytr, p).predict(Xtree[va]) - y[va]) ** 2)), i) for i, p in enumerate(RF_GRID)))
    m = fit_rf(Xtree[tr], ytr, RF_GRID[best[1]]); hp = {"RF": RF_GRID[best[1]]}
    out["RF"] = {k: m.predict(X) for k, X in zip(("train", "val", "test", "ext"), (Xtree[tr], Xtree[va], Xtree[te], Xtree_e))}
    # ---- XGB
    best = min(((np.sqrt(np.mean((fit_xgb(Xtree[tr], ytr, p, Xtree[va], y[va]).predict(Xtree[va]) - y[va]) ** 2)), i) for i, p in enumerate(XGB_GRID)))
    m = fit_xgb(Xtree[tr], ytr, XGB_GRID[best[1]], Xtree[va], y[va]); hp["XGB"] = XGB_GRID[best[1]]
    out["XGB"] = {k: m.predict(X) for k, X in zip(("train", "val", "test", "ext"), (Xtree[tr], Xtree[va], Xtree[te], Xtree_e))}
    # ---- SVR (MinMax kernel, precomputed)
    Ktr = K[np.ix_(tr, tr)]; res = []
    for i, p in enumerate(SVR_GRID):
        s = SVR(kernel="precomputed", **p).fit(Ktr, ytr); res.append((np.sqrt(np.mean((s.predict(K[np.ix_(va, tr)]) - y[va]) ** 2)), i))
    bi = min(res)[1]; s = SVR(kernel="precomputed", **SVR_GRID[bi]).fit(Ktr, ytr); hp["SVR"] = SVR_GRID[bi]
    out["SVR"] = {"train": s.predict(Ktr), "val": s.predict(K[np.ix_(va, tr)]), "test": s.predict(K[np.ix_(te, tr)]), "ext": s.predict(K[np.ix_(eidx, tr)])}
    # ---- ensemble & baselines
    out["Ensemble"] = {k: (out["RF"][k] + out["XGB"][k] + out["SVR"][k]) / 3 for k in out["RF"]}
    out["TrainMean"] = {k: np.full(n, ytr.mean()) for k, n in zip(("train", "val", "test", "ext"), (len(tr), len(va), len(te), len(ext)))}
    nn = lambda rows: ytr[np.argmax(K[np.ix_(rows, tr)], axis=1)]
    out["1-NN"] = {"train": ytr, "val": nn(va), "test": nn(te), "ext": nn(eidx)}   # train: trivially itself (not reported)
    truth = {"train": ytr if shuffle_labels else y[tr], "val": y[va], "test": y[te], "ext": ye}
    rows, preds = [], []
    for mname, d in out.items():
        for sub, p in d.items():
            if mname == "1-NN" and sub == "train": continue
            r = metrics(truth[sub], p); r.update(split=split_col, model=mname, subset=sub, n=len(p),
                                                 hp=json.dumps(hp.get(mname, {})), y_shuffled=shuffle_labels); rows.append(r)
    for sub, idx in (("test", te), ("ext", eidx)):
        for mname in ("RF", "XGB", "SVR", "Ensemble", "1-NN"):
            preds.append(pd.DataFrame(dict(split=split_col, model=mname, subset=sub, idx=idx if sub == "test" else np.arange(len(ext)),
                                           y_true=truth[sub], y_pred=out[mname][sub], y_shuffled=shuffle_labels)))
    return rows, preds


if __name__ == "__main__":
    splits = [f"random_s{s}" for s in range(5)] + [f"scaffold_s{s}" for s in range(5)] + ["temporal"]
    jobs = [(s, False) for s in splits] + [("random_s0", True), ("scaffold_s0", True)]
    R, PR = [], []
    for s, sh in jobs:
        t = time.time(); r, p = run(s, sh); R += r; PR += p
        tt = [x for x in r if x["subset"] == "test" and x["model"] in ("Ensemble", "RF", "XGB", "SVR")]
        print(s, "shuffled" if sh else "", f"{time.time()-t:.0f}s", {x["model"]: round(x["R2"], 3) for x in tt}, flush=True)
        pd.DataFrame(R).to_csv(f"{P}/results/metrics_all.csv", index=False)
    pd.concat(PR).to_csv(f"{P}/results/predictions_test_ext.csv.gz", index=False)
    print("done")
