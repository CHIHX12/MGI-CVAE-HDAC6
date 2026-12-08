"""Chemprop v2 (D-MPNN) from scratch and CheMeleon (foundation model) fine-tuning on the SAME 8:2 splits.  Run with python.
Protocol: the TEST set is never used for any choice.  For each split, 5 models are trained, each with a different inner 10 % validation set carved out of the TRAINING part
(random for random splits, scaffold-grouped for scaffold splits); the checkpoint with the best validation loss is kept; Ens5 = mean of the 5 models.  External set scored once.
Usage: SPLITS=random82_s0,... VARIANT=dmpnn|chemeleon python 78_chemprop_runs.py"""
import os, sys, json, subprocess, numpy as np, pandas as pd, time
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupShuffleSplit
from scipy.stats import pearsonr
P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); W = os.environ.get("CHP_WORK", "")  # set to the chemprop working directory; CP = os.environ.get("CHEMPROP_BIN", "chemprop")
d = pd.read_csv(f"{P}/data/processed/HDAC6_clean_with_splits82.csv"); e = pd.read_csv(f"{P}/data/processed/HDAC6_external_with_scaffold.csv"); y = d.pIC50.values; ye = e.pIC50.values; scaf = d.scaffold.fillna("").values
VAR = os.environ.get("VARIANT", "dmpnn"); SPL = os.environ.get("SPLITS", ",".join([f"{k}82_s{s}" for k in ("random", "scaffold") for s in range(5)])).split(",")
BASEV = VAR.replace("_desc", ""); EXTRA = " --molecule-featurizers v1_rdkit_2d_normalized" if VAR.endswith("_desc") else ""
ARGS = {"dmpnn": "--epochs 60 --warmup-epochs 3 --dropout 0.2 --ffn-num-layers 2 --message-hidden-dim 300 --ffn-hidden-dim 300", "chemeleon": "--epochs 30 --warmup-epochs 2 --from-foundation CheMeleon"}[BASEV] + EXTRA
rows = []; out_csv = f"{P}/results/metrics_chemprop_{VAR}.csv"
for sp in SPL:
    t0 = time.time(); tr = np.where(d[sp] == "train")[0]; te = np.where(d[sp] == "test")[0]; kind = sp.split("82")[0]; s0 = int(sp[-1]); splits = []
    for k in range(5):
        if kind == "scaffold": a, b = next(GroupShuffleSplit(1, test_size=0.1, random_state=100 * s0 + k).split(tr, groups=scaf[tr]))
        else: p = np.random.RandomState(100 * s0 + k).permutation(len(tr)); nv = len(tr) // 10; a, b = p[nv:], p[:nv]
        splits.append(dict(train=tr[a].tolist(), val=tr[b].tolist(), test=te.tolist()))
    od = f"{W}/runs/{VAR}_{sp}"; os.makedirs(od, exist_ok=True); json.dump(splits, open(f"{od}/splits_in.json", "w"))
    cmd = f"{CP} train --data-path {W}/all.csv --task-type regression --smiles-columns smiles --target-columns pIC50 --splits-file {od}/splits_in.json --num-replicates 5 {ARGS} --output-dir {od}/out --accelerator gpu --devices 1 --num-workers 0"
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if r.returncode != 0: print("FAILED", sp, r.stderr[-800:], flush=True); continue
    PT, PE = [], []
    for k in range(5):
        mdir = f"{od}/out/replicate_{k}" if os.path.isdir(f"{od}/out/replicate_{k}") else f"{od}/out"
        cand = [x for x in [f"{mdir}/model_0/test_predictions.csv", f"{od}/out/model_{k}/test_predictions.csv"] if os.path.exists(x)]
        PT.append(pd.read_csv(cand[0]).pIC50.values); mp = cand[0].replace("test_predictions.csv", "best.pt")
        subprocess.run(f"{CP} predict -i {W}/ext.csv --smiles-columns smiles --model-paths {mp} --preds-path {od}/ext_pred_{k}.csv {EXTRA} --accelerator gpu --devices 1 --num-workers 0", shell=True, capture_output=True, text=True)
        PE.append(pd.read_csv(f"{od}/ext_pred_{k}.csv").iloc[:, -1].values)
    for sub, yt, pp in (("test", y[te], np.mean(PT, 0)), ("ext", ye, np.mean(PE, 0))):
        rows.append(dict(model=f"Chemprop_{VAR}_Ens5", split=sp, subset=sub, R2=r2_score(yt, pp), MAE=mean_absolute_error(yt, pp), RMSE=mean_squared_error(yt, pp) ** .5, Pearson=pearsonr(yt, pp)[0]))
    pd.DataFrame(rows).to_csv(out_csv, index=False); print(sp, f"{time.time()-t0:.0f}s", {x["subset"]: round(x["R2"], 3) for x in rows[-2:]}, flush=True)
