"""Train the FINAL predictors on ALL 5,810 curated HDAC6 compounds (for scoring new candidate molecules; not for evaluation):
  (1) ECFP6-count MLP, 5 seeds    (2) Chemprop D-MPNN from scratch, 5 members    (3) CheMeleon fine-tuned, 5 members    (4) multi-task MLP (HDAC6 + HDAC1/2/3/8/10), 5 seeds
Chemprop members use different random 10 % validation sets (best-validation-loss checkpoint).  Saved in $CHP_FINAL and results/final_models.
Run: python 96_train_final_models.py   (tf2-gpu9 env for MLP/MT; calls chemprop)"""
import os, sys, json, subprocess, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
sys.path.insert(0, os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/scripts"); import importlib
P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); W = os.environ.get("CHP_FINAL", os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/results/final_models"); CP = os.environ.get("CHEMPROP_BIN", "chemprop"); dev = torch.device("cuda"); os.makedirs(f"{P}/results/final_models", exist_ok=True)
d = pd.read_csv(f"{P}/data/processed/HDAC6_clean_with_splits82.csv"); N = len(d); y = d.pIC50.values.astype(np.float32)
# ---- Chemprop members
ARGS = {"dmpnn": "--epochs 60 --warmup-epochs 3 --dropout 0.2 --ffn-num-layers 2 --message-hidden-dim 300 --ffn-hidden-dim 300", "chemeleon": "--epochs 30 --warmup-epochs 2 --from-foundation CheMeleon"}
splits = []
for k in range(5):
    p = np.random.RandomState(500 + k).permutation(N); nv = N // 10; splits.append(dict(train=p[nv:].tolist(), val=p[:nv].tolist(), test=p[:5].tolist()))   # 'test' = 5 dummy rows (needed by the CLI; not used)
json.dump(splits, open(f"{W}/splits.json", "w"))
for v, a in ARGS.items():
    if os.path.exists(f"{W}/{v}/config.toml"): print("skip", v); continue
    cmd = f"{CP} train --data-path $CHP_WORK/all.csv --task-type regression --smiles-columns smiles --target-columns pIC50 --splits-file {W}/splits.json --num-replicates 5 {a} --output-dir {W}/{v} --accelerator gpu --devices 1 --num-workers 0"
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True); print(v, "rc", r.returncode, r.stderr[-300:] if r.returncode else "", flush=True)
# ---- MLP ensemble + multitask ensemble (reuse 31_multitask_82 data machinery)
M = importlib.import_module("31_multitask_82")
rows_all = np.arange(M.N); Yall = M.Y.copy(); cfg = M.GRID[0]
torch.manual_seed(0)
mt_models = []
for k in range(5):
    m, mu, sd = M.fit(rows_all, Yall, cfg, 4000 + k, 150); mt_models.append((m.state_dict(), mu, sd))
torch.save(dict(models=mt_models, cfg=cfg, tasks=M.TASKS), f"{P}/results/final_models/mt_ens5.pt")
Yh6 = Yall.copy(); Yh6[:, 1:] = np.nan                                      # HDAC6-only single task = same network with the isoform outputs masked
st_models = []
for k in range(5):
    m, mu, sd = M.fit(rows_all, Yh6, cfg, 5000 + k, 100); st_models.append((m.state_dict(), mu, sd))
torch.save(dict(models=st_models, cfg=cfg, tasks=M.TASKS), f"{P}/results/final_models/mlp_ens5.pt"); print("MLP/MT saved", flush=True)
