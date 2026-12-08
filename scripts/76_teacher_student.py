"""Teacher -> student (knowledge distillation / born-again) for HDAC6 pIC50, ECFP6-count MLP, 8:2, no validation set, Ens5 everywhere, same fixed config for all variants.
 B   baseline         : 5 nets on the training labels (= the 'teacher' ensemble)
 D1  born-again       : student target = 0.5*y + 0.5*teacher_OOF   (teacher_OOF = 5-fold out-of-fold predictions of nets trained WITHOUT that compound; KFold random / GroupKFold scaffold)
 D2  pool distillation: student = training labels + teacher (Ens5) soft labels on the unlabeled pool (5,186 real compounds; 50 % lowest member-SD; weight 0.5)
 D3  D1 + D2
Pool leakage guards: scaffold splits drop pool compounds whose scaffold is in the test set; external-set parents excluded.  Test/external never used for any choice.
Output: results/metrics_teacher_student.csv"""
import os
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn, time
from sklearn.model_selection import KFold, GroupKFold
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from scipy.stats import pearsonr
torch.set_num_threads(3); P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); dev = torch.device("cuda")
df = pd.read_csv(f"{P}/data/processed/HDAC6_clean_with_splits82.csv"); ext = pd.read_csv(f"{P}/data/processed/HDAC6_external_with_scaffold.csv"); pool = pd.read_csv(f"{P}/data/processed/HDAC6_pool.csv")
y = df.pIC50.values.astype(np.float32); ye = ext.pIC50.values.astype(np.float32); scaf = df.scaffold.fillna("").values; pscaf = pool.scaffold.fillna("").values
FX = np.load(f"{P}/data/processed/HDAC6_features_extra.npz"); XP = np.log1p(np.load(f"{P}/data/processed/HDAC6_pool_features.npz")["ecfp6c"].astype(np.float32))
X = np.log1p(FX["ecfp6c"].astype(np.float32)); XE = np.log1p(FX["ecfp6c_ext"].astype(np.float32)); cfg = dict(lr=1e-3, wd=0.3, drop=0.1, in_drop=0.2)
class MLP(nn.Module):
    def __init__(s):
        super().__init__(); d = [2048, 512, 256, 128]; s.h = nn.ModuleList([nn.Linear(d[i], d[i + 1]) for i in range(3)]); s.o = nn.Linear(128, 1)
    def forward(s, x):
        x = Fn.dropout(x, cfg["in_drop"], s.training)
        for l in s.h: x = Fn.dropout(Fn.gelu(l(x)), cfg["drop"], s.training)
        return s.o(x).squeeze(-1)
def fit(Xtr, ytr, wtr, seed):
    torch.manual_seed(seed); mu, sd = np.average(ytr, weights=wtr), ytr.std(); Xt = torch.tensor(Xtr).to(dev); yt = torch.tensor(((ytr - mu) / sd).astype(np.float32)).to(dev); wt = torch.tensor(wtr.astype(np.float32)).to(dev)
    m = MLP().to(dev); opt = torch.optim.AdamW(m.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"]); n = len(ytr); ep = max(1, int(round(100 * 4648 / n)))
    for _ in range(ep):
        m.train(); p = torch.randperm(n, device=dev)
        for i in range(0, n, 128):
            j = p[i:i + 128]; loss = (wt[j] * (m(Xt[j]) - yt[j]) ** 2).sum() / wt[j].sum(); opt.zero_grad(); loss.backward(); opt.step()
    m.eval(); return m, mu, sd
@torch.no_grad()
def pred(mm, A):
    m, mu, sd = mm; a = torch.tensor(A).to(dev); return np.concatenate([m(a[k:k + 1024]).cpu().numpy() for k in range(0, len(A), 1024)]) * sd + mu
def ens(Xtr, ytr, wtr, seed0, outs):
    ms = [fit(Xtr, ytr, wtr, seed0 + k) for k in range(5)]; return [np.array([pred(m, A) for m in ms]) for A in outs]
rows = []; t0 = time.time()
for sp in [f"{k}82_s{s}" for k in ("random", "scaffold") for s in range(5)]:
    tr = np.where(df[sp] == "train")[0]; te = np.where(df[sp] == "test")[0]; s0 = int(sp[-1]); kind = sp.split("82")[0]
    keep = ~pool.parent.isin(set(ext.parent)).values
    if kind == "scaffold": keep &= ~np.isin(pscaf, list(set(scaf[te])))
    XPk = XP[keep]; w1 = np.ones(len(tr), np.float32)
    PT_te, PT_ext, PT_pool = ens(X[tr], y[tr], w1, 1000 * s0, [X[te], XE, XPk]); tm, ts = PT_pool.mean(0), PT_pool.std(0)       # B = teacher
    folds = list(GroupKFold(5).split(tr, groups=scaf[tr])) if kind == "scaffold" else list(KFold(5, shuffle=True, random_state=s0).split(tr)); oof = np.zeros(len(tr), np.float32)
    for k, (a, b) in enumerate(folds): oof[b] = pred(fit(X[tr][a], y[tr][a], np.ones(len(a), np.float32), 77 + k), X[tr][b])
    sel = np.argsort(ts)[: len(ts) // 2]; Xp, yp = XPk[sel], tm[sel].astype(np.float32); ybd = (0.5 * y[tr] + 0.5 * oof).astype(np.float32)
    res = {"B": (PT_te, PT_ext)}
    res["D1_born_again"] = ens(X[tr], ybd, w1, 2000 * s0, [X[te], XE])
    res["D2_pool"] = ens(np.vstack([X[tr], Xp]), np.concatenate([y[tr], yp]), np.concatenate([w1, np.full(len(yp), .5, np.float32)]), 3000 * s0, [X[te], XE])
    res["D3_both"] = ens(np.vstack([X[tr], Xp]), np.concatenate([ybd, yp]), np.concatenate([w1, np.full(len(yp), .5, np.float32)]), 4000 * s0, [X[te], XE])
    for v, (a, b) in res.items():
        for sub, yt, pp in (("test", y[te], a.mean(0)), ("ext", ye, b.mean(0))): rows.append(dict(split=sp, variant=v, subset=sub, R2=r2_score(yt, pp), MAE=mean_absolute_error(yt, pp), RMSE=mean_squared_error(yt, pp) ** .5, Pearson=pearsonr(yt, pp)[0], n_pool_used=len(yp), oof_RMSE=float(np.sqrt(np.mean((oof - y[tr]) ** 2)))))
    pd.DataFrame(rows).to_csv(f"{P}/results/metrics_teacher_student.csv", index=False); print(sp, f"{time.time()-t0:.0f}s", {v: round(r2_score(y[te], a.mean(0)), 3) for v, (a, b) in res.items()}, flush=True)
