"""TabPFN (transformer pre-trained on synthetic tabular tasks; in-context regression, no gradient training on HDAC6) on molecular feature sets, same 8:2 splits.
Feature sets: desc (190 RDKit descriptors), minimol (512 MiniMol embedding), desc+minimol.  Weights: TabPFN-v2 (Prior Labs License) and TabPFN-2.5 (research / non-commercial licence).
No validation set; no hyper-parameter selection on test/external (library defaults).  Run with python.  Output: results/metrics_tabpfn.csv"""
import os, sys, time, numpy as np, pandas as pd
from tabpfn import TabPFNRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from scipy.stats import pearsonr
P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); W = os.environ.get("TABPFN_WEIGHTS", "")  # set to the TabPFN weight cache
d = pd.read_csv(f"{P}/data/processed/HDAC6_clean_with_splits82.csv"); e = pd.read_csv(f"{P}/data/processed/HDAC6_external_with_scaffold.csv"); y = d.pIC50.values.astype(np.float32); ye = e.pIC50.values.astype(np.float32)
FX = np.load(f"{P}/data/processed/HDAC6_features_extra.npz"); FM = np.load(f"{P}/data/processed/HDAC6_features_minimol.npz")
def clean(a): return np.clip(np.nan_to_num(a.astype(np.float64), nan=0.0, posinf=0, neginf=0), -1e6, 1e6).astype(np.float32)
SETS = {"desc": (clean(FX["desc"]), clean(FX["desc_ext"])), "minimol": (FM["minimol"], FM["minimol_ext"]), "desc+minimol": (np.hstack([clean(FX["desc"]), FM["minimol"]]), np.hstack([clean(FX["desc_ext"]), FM["minimol_ext"]]))}
CK = {"v2": f"{W}/tabpfn-v2-regressor.ckpt", "v2.5": f"{W}/tabpfn-v2.5-regressor-v2.5_default.ckpt"}
SPL = os.environ.get("SPLITS", ",".join([f"{k}82_s{s}" for k in ("random", "scaffold") for s in range(5)])).split(","); rows = []; t0 = time.time()
for sp in SPL:
    tr = np.where(d[sp] == "train")[0]; te = np.where(d[sp] == "test")[0]
    for fs, (X, XE) in SETS.items():
        for ver, ck in CK.items():
            m = TabPFNRegressor(device="cuda", model_path=ck, ignore_pretraining_limits=True); m.fit(X[tr], y[tr]); pt, pe = m.predict(X[te]), m.predict(XE)
            for sub, yt, pp in (("test", y[te], pt), ("ext", ye, pe)): rows.append(dict(model=f"TabPFN_{ver}", features=fs, split=sp, subset=sub, R2=r2_score(yt, pp), MAE=mean_absolute_error(yt, pp), RMSE=mean_squared_error(yt, pp) ** .5, Pearson=pearsonr(yt, pp)[0]))
    pd.DataFrame(rows).to_csv(f"{P}/results/metrics_tabpfn.csv", index=False); print(sp, f"{time.time()-t0:.0f}s", {f"{r['features']}|{r['model']}|{r['subset']}": round(r["R2"], 3) for r in rows[-12:] if r["subset"] == "test"}, flush=True)
