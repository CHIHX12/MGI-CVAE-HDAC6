"""Fixes motivated by the error diagnosis (regression to the mean at the tails; label noise), tested on the ECFP6-count MLP (3 seeds per variant, 10 splits, same config):
 base : MSE
 W    : density-weighted MSE (weights ~ 1/KDE of the training pIC50 distribution, clipped to [0.5, 4], renormalised)  -> pays more attention to the tails
 H    : heteroscedastic Gaussian NLL (network outputs mean and log-variance)                                         -> down-weights noisy / hard compounds
 C    : base + linear re-calibration y = a + b*pred fitted on 3-fold OUT-OF-FOLD predictions of the TRAINING part only  -> undoes shrinkage
 WC   : W + C
Test/external never used for any choice."""
import os
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn, time
from sklearn.model_selection import KFold, GroupKFold
from sklearn.metrics import r2_score, mean_absolute_error
from scipy.stats import gaussian_kde
torch.set_num_threads(3); P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); dev = torch.device("cuda")
df = pd.read_csv(f"{P}/data/processed/HDAC6_clean_with_splits82.csv"); ext = pd.read_csv(f"{P}/data/processed/HDAC6_external_with_scaffold.csv"); y = df.pIC50.values.astype(np.float32); ye = ext.pIC50.values.astype(np.float32); scaf = df.scaffold.fillna("").values
FX = np.load(f"{P}/data/processed/HDAC6_features_extra.npz"); X = np.log1p(FX["ecfp6c"].astype(np.float32)); XE = np.log1p(FX["ecfp6c_ext"].astype(np.float32)); cfg = dict(lr=1e-3, wd=0.3, drop=0.1, in_drop=0.2)
class MLP(nn.Module):
    def __init__(s, hetero):
        super().__init__(); d = [2048, 512, 256, 128]; s.h = nn.ModuleList([nn.Linear(d[i], d[i + 1]) for i in range(3)]); s.o = nn.Linear(128, 2 if hetero else 1); s.het = hetero
    def forward(s, x):
        x = Fn.dropout(x, cfg["in_drop"], s.training)
        for l in s.h: x = Fn.dropout(Fn.gelu(l(x)), cfg["drop"], s.training)
        o = s.o(x); return (o[:, 0], o[:, 1].clamp(-4, 3)) if s.het else (o.squeeze(-1), None)
def fit(Xtr, ytr, wtr, hetero, seed):
    torch.manual_seed(seed); mu, sd = ytr.mean(), ytr.std(); Xt = torch.tensor(Xtr).to(dev); yt = torch.tensor(((ytr - mu) / sd).astype(np.float32)).to(dev); wt = torch.tensor(wtr.astype(np.float32)).to(dev)
    m = MLP(hetero).to(dev); opt = torch.optim.AdamW(m.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"]); n = len(ytr)
    for _ in range(max(1, int(round(100 * 4648 / n)))):
        m.train(); p = torch.randperm(n, device=dev)
        for i in range(0, n, 128):
            j = p[i:i + 128]; mean, s = m(Xt[j]); e2 = (mean - yt[j]) ** 2
            loss = (wt[j] * (0.5 * torch.exp(-s) * e2 + 0.5 * s)).sum() / wt[j].sum() if hetero else (wt[j] * e2).sum() / wt[j].sum(); opt.zero_grad(); loss.backward(); opt.step()
    m.eval(); return m, mu, sd
@torch.no_grad()
def pred(mm, A): m, mu, sd = mm; a = torch.tensor(A).to(dev); return np.concatenate([m(a[k:k + 1024])[0].cpu().numpy() for k in range(0, len(A), 1024)]) * sd + mu
def weights(ytr):
    k = gaussian_kde(ytr, bw_method=0.25); w = 1.0 / k(ytr); w = w / w.mean(); w = np.clip(w, 0.5, 4); return w / w.mean()
rows = []; t0 = time.time()
for sp in [f"{k}82_s{s}" for k in ("random", "scaffold") for s in range(5)]:
    tr = np.where(df[sp] == "train")[0]; te = np.where(df[sp] == "test")[0]; kind = sp.split("82")[0]; s0 = int(sp[-1]); one = np.ones(len(tr), np.float32); wW = weights(y[tr]).astype(np.float32)
    folds = list(GroupKFold(3).split(tr, groups=scaf[tr])) if kind == "scaffold" else list(KFold(3, shuffle=True, random_state=s0).split(tr))
    def ens(w, het, seed0): ms = [fit(X[tr], y[tr], w, het, seed0 + k) for k in range(3)]; return np.mean([pred(m, X[te]) for m in ms], 0), np.mean([pred(m, XE) for m in ms], 0)
    def calib(w, het):                                               # OOF linear calibration on the training part
        oof = np.zeros(len(tr), np.float32)
        for k, (a, b) in enumerate(folds): oof[b] = pred(fit(X[tr][a], y[tr][a], w[a], het, 77 + k), X[tr][b])
        b_, a_ = np.polyfit(oof, y[tr], 1); return a_, b_
    out = {}
    out["base"] = ens(one, False, 100 * s0); out["W"] = ens(wW, False, 200 * s0); out["H"] = ens(one, True, 300 * s0)
    a, b = calib(one, False); out["C"] = (a + b * out["base"][0], a + b * out["base"][1]); a2, b2 = calib(wW, False); out["WC"] = (a2 + b2 * out["W"][0], a2 + b2 * out["W"][1])
    cal = {"C": (a, b), "WC": (a2, b2)}
    for v, (pt, pe) in out.items():
        tail = (y[te] < 6) | (y[te] > 8); rows.append(dict(split=sp, variant=v, R2=r2_score(y[te], pt), MAE=mean_absolute_error(y[te], pt), RMSE_tails=float(np.sqrt(np.mean((pt[tail] - y[te][tail]) ** 2))), RMSE_center=float(np.sqrt(np.mean((pt[~tail] - y[te][~tail]) ** 2))),
                         ext_R2=r2_score(ye, pe), ext_MAE=mean_absolute_error(ye, pe), calib_slope=cal.get(v, (np.nan, np.nan))[1]))
    pd.DataFrame(rows).to_csv(f"{P}/results/metrics_tail_noise_fixes.csv", index=False); print(sp, f"{time.time()-t0:.0f}s", {r["variant"]: round(r["R2"], 3) for r in rows[-5:]}, flush=True)
