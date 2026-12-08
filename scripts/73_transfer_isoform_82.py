"""Sequential transfer learning: PRETRAIN an ECFP6 MLP on the HDAC1/2/3/8/10 isoform pIC50 labels (HDAC6 output masked -> the network never sees an HDAC6 label),
then FINE-TUNE the whole network on the HDAC6 TRAIN compounds with a fresh single-output head (small lr).  Same leakage controls as 31_multitask_82 (HDAC6 test compounds removed
from pretraining entirely; scaffold split: isoform-only compounds sharing a scaffold with a test compound removed; external set removed).  No validation set: the fine-tune epoch and
fine-tune lr are chosen by 3-fold CV inside the training compounds (note: the CV folds share one pretrained trunk, so the epoch choice is slightly optimistic; test/external are untouched).
Final = 5 independent (pretrain seed, fine-tune seed) pairs, Ens5 = mean.   Usage: SPLITS=random82_s0 python 73_transfer_isoform_82.py"""
import os, sys, time, json, copy, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
sys.path.insert(0, os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/scripts"); import importlib; M = importlib.import_module("31_multitask_82")
from sklearn.model_selection import KFold, GroupKFold
dev = M.dev; X, XE, Y, h6, scaf, ye, NE = M.X, M.XE, M.Y, M.h6, M.scaf, M.ye, M.NE; BS = 128; EV = 5; FT_EP = 100; PRE_EP = int(os.environ.get("PRE_EP", "100"))
PRE_CFG = M.GRID[0]; FT_GRID = [dict(lr=1e-4), dict(lr=3e-4)]; WD, DROP, IDROP = 0.3, 0.1, 0.2
def finetune(trunk, rows, yv, cfg, seed, epochs, val=None):
    """trunk: pretrained MT model (copied).  rows: HDAC6-labelled rows.  val=(rows, y) -> returns RMSE curve, else (model, mu, sd)."""
    torch.manual_seed(seed); m = copy.deepcopy(trunk); m.out = nn.Linear(128, 1).to(dev); m.drop, m.idrop = DROP, IDROP
    mu, sd = yv.mean(), yv.std(); Z = torch.tensor((yv - mu) / sd, dtype=torch.float32, device=dev); Xt = X[rows]; opt = torch.optim.AdamW(m.parameters(), lr=cfg["lr"], weight_decay=WD); curve = []
    for ep in range(1, epochs + 1):
        m.train(); perm = torch.randperm(len(rows), device=dev)
        for i in range(0, len(rows), BS):
            j = perm[i:i + BS]; loss = Fn.mse_loss(m(Xt[j]).squeeze(-1), Z[j]); opt.zero_grad(); loss.backward(); opt.step()
        if val is not None and ep % EV == 0:
            m.eval()
            with torch.no_grad(): pv = m(X[val[0]]).squeeze(-1).cpu().numpy() * sd + mu
            curve.append(float(np.sqrt(np.mean((pv - val[1]) ** 2))))
    return curve if val is not None else (m, mu, sd)
@torch.no_grad()
def pred(m, A, mu, sd): m.eval(); return m(A).squeeze(-1).cpu().numpy() * sd + mu
rows_out = []
for sp in os.environ.get("SPLITS", "random82_s0").split(","):
    t0 = time.time(); s0 = int(sp.split("_s")[1]) if "_s" in sp else 0; rows_tr, te6, Ym, stat = M.split_rows(sp); Ym = Ym.copy(); Ym[:, 0] = np.nan   # HDAC6 labels never used in pretraining
    tr6 = np.where(h6[sp].values == "train")[0]; y6 = Y[tr6, 0]; n_iso = int((~np.isnan(Ym[rows_tr][:, 1:])).sum())
    folds = list(KFold(3, shuffle=True, random_state=0).split(tr6)) if sp.startswith("random") else list(GroupKFold(3).split(tr6, groups=scaf[tr6]))
    # one pretrained trunk for CV selection
    trunk, _, _ = M.fit(rows_tr, Ym, PRE_CFG, 7, PRE_EP); best = (1e9, None, None)
    for cfg in FT_GRID:
        cur = np.mean([finetune(trunk, tr6[a], y6[a], cfg, 7 + k, FT_EP, val=(tr6[b], y6[b])) for k, (a, b) in enumerate(folds)], 0); k = int(np.argmin(cur))
        print(f"  {sp} ft lr {cfg['lr']}: best CV rmse {cur[k]:.3f} at epoch {(k+1)*EV}", flush=True)
        if cur[k] < best[0]: best = (float(cur[k]), cfg, (k + 1) * EV)
    cvr, cfg, ne = best; PT, PE = [], []
    for k in range(5):
        tk, _, _ = M.fit(rows_tr, Ym, PRE_CFG, 1000 * s0 + k, PRE_EP); m, mu, sd = finetune(tk, tr6, y6, cfg, 1000 * s0 + k, ne)
        PT.append(pred(m, X[te6], mu, sd)); PE.append(pred(m, XE, mu, sd))
    for sub, a, b in (("test", Y[te6, 0], np.mean(PT, 0)), ("ext", ye, np.mean(PE, 0))):
        r = M.metrics(a, b); r.update(model="TransferIso_Ens5", split=sp, subset=sub, ft_lr=cfg["lr"], epochs=ne, cv_rmse=cvr, n_iso_labels_pretrain=n_iso); rows_out.append(r)
    for sub, a, b in (("test", Y[te6, 0], PT[0]), ("ext", ye, PE[0])):
        r = M.metrics(a, b); r.update(model="TransferIso_single", split=sp, subset=sub, ft_lr=cfg["lr"], epochs=ne, cv_rmse=cvr, n_iso_labels_pretrain=n_iso); rows_out.append(r)
    print(f"TRANSFER {sp} {time.time()-t0:.0f}s iso labels {n_iso} lr {cfg['lr']} ep {ne} | test R2 {rows_out[-4]['R2']:.3f} MAE {rows_out[-4]['MAE']:.3f} | ext R2 {rows_out[-3]['R2']:.3f} MAE {rows_out[-3]['MAE']:.3f}", flush=True)
    pd.DataFrame(rows_out).to_csv(os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/results/metrics_transfer_iso"+os.environ.get("TAG","")+".csv", index=False)
