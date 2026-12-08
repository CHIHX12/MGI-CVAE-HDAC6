"""Use the EJ-style loop's FINAL model (the 904-compounds-moved state: train R2 0.977, loop-test R2 0.986) as TEACHER and train STUDENTS.
Stage 1 re-runs the loop (8 worst test compounds per iteration, identical settings to 75_hard_example_loop.py, seed = iteration) until loop-test R2 >= 0.985 and SAVES the index sets.
Stage 2 teacher = 5 nets (different seeds) trained on the final training set (same KernelPCA-400 features, same net).  Teacher is scored on the UNTOUCHED hold-out H (581) and the external set.
Stage 3 students (ECFP6-count MLP, Ens5): 
  S0  trained on the final training set's true labels only (no teacher)
  S1  S0 + teacher soft labels on the 5,186-compound unlabeled pool (weight 0.5)
  S2  S1 but ALL pool compounds, weight 1.0
  S3  student trained on teacher soft labels ONLY (pool + final-train compounds relabelled by the teacher's *out-of-sample* prediction is not available for final-train, so: pool only)
Evaluation: hold-out H and external only (loop-test R2 is not meaningful).  Output results/loop_teacher_student.csv"""
import os
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn, time, json
from sklearn.decomposition import KernelPCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error
torch.set_num_threads(3); P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); dev = torch.device("cuda")
df = pd.read_csv(f"{P}/data/processed/HDAC6_clean_with_splits82.csv"); ext = pd.read_csv(f"{P}/data/processed/HDAC6_external_with_scaffold.csv"); pool = pd.read_csv(f"{P}/data/processed/HDAC6_pool.csv")
FX = np.load(f"{P}/data/processed/HDAC6_features_extra.npz"); PF = np.load(f"{P}/data/processed/HDAC6_pool_features.npz")
Xf = (FX["ecfp6c"] > 0).astype(np.float32); Xe = (FX["ecfp6c_ext"] > 0).astype(np.float32); Xp_b = (PF["ecfp6c"] > 0).astype(np.float32)
y = df.pIC50.values.astype(np.float32); ye = ext.pIC50.values.astype(np.float32)
rng = np.random.RandomState(0); perm = rng.permutation(len(y)); H = perm[:581]; rest = perm[581:]; ntr = int(.8 * len(rest)); tr, te = list(rest[:ntr]), list(rest[ntr:])
kp = KernelPCA(n_components=400, kernel="poly").fit(Xf); Z, ZE, ZP = [kp.transform(a).astype(np.float32) for a in (Xf, Xe, Xp_b)]
sc = StandardScaler().fit(y.reshape(-1, 1)); Y = sc.transform(y.reshape(-1, 1)).ravel().astype(np.float32)
class Net(nn.Module):
    def __init__(s, d=400):
        super().__init__(); s.f = nn.ModuleList([nn.Linear(d, 256), nn.Linear(256, 128), nn.Linear(128, 64)]); s.ln = nn.ModuleList([nn.LayerNorm(256), nn.LayerNorm(128), nn.LayerNorm(64)]); s.o = nn.Linear(64, 1); s.dp = nn.Dropout(.55); s.a = nn.LeakyReLU()
    def forward(s, x):
        for f, l in zip(s.f, s.ln): x = s.dp(s.a(l(f(x))))
        return s.o(x)
G = lambda a: torch.tensor(a, device=dev)
def train_kp(rows, seed):
    torch.manual_seed(seed); m = Net().to(dev); opt = torch.optim.Adam(m.parameters(), lr=.002); ti = G(np.array(rows)); n = len(rows); Zt, Yt = G(Z), G(Y)
    for ep in range(200):
        m.train(); p = torch.randperm(n, device=dev)
        for i in range(0, n, 128): j = ti[p[i:i + 128]]; loss = ((m(Zt[j]).squeeze(-1) - Yt[j]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    return m.eval()
@torch.no_grad()
def pk(m, A): return sc.inverse_transform(m(G(A)).squeeze(-1).cpu().numpy().reshape(-1, 1)).ravel()
t0 = time.time()
for it in range(300):                                   # ---- stage 1: the loop
    m = train_kp(tr, it); pte = pk(m, Z[te]); re = r2_score(y[te], pte)
    if it % 10 == 0: print("loop it", it, "test R2", round(re, 3), f"{time.time()-t0:.0f}s", flush=True)
    if re >= 0.985: break
    for w in sorted(np.argsort(-np.abs(pte - y[te]))[:8].tolist(), reverse=True): tr.append(te.pop(w))
np.save(f"{P}/results/loop_final_train.npy", np.array(tr)); np.save(f"{P}/results/loop_final_test.npy", np.array(te)); print("loop finished it", it, "n_train", len(tr), "n_test", len(te), "test R2", round(re, 3), flush=True)
rows = []
def rec(name, ph, pe, extra=None): rows.append(dict(model=name, holdout_R2=r2_score(y[H], ph), holdout_MAE=mean_absolute_error(y[H], ph), ext_R2=r2_score(ye, pe), ext_MAE=mean_absolute_error(ye, pe), **(extra or {})))
tm = [train_kp(tr, 900 + k) for k in range(5)]                     # ---- stage 2: teacher ensemble
TH, TE, TP = [np.array([pk(m, A) for m in tm]) for A in (Z[H], ZE, ZP)]; rec("Teacher (EJ-loop final state, 5 nets)", TH.mean(0), TE.mean(0), dict(loop_test_R2=re, train_R2=float(r2_score(y[tr], np.mean([pk(m, Z[tr]) for m in tm], 0)))))
print("teacher", rows[-1], flush=True)
# ---- stage 3: students (ECFP6 MLP)
cfg = dict(lr=1e-3, wd=0.3, drop=0.1, in_drop=0.2); X = np.log1p(FX["ecfp6c"].astype(np.float32)); XE = np.log1p(FX["ecfp6c_ext"].astype(np.float32)); XPc = np.log1p(PF["ecfp6c"].astype(np.float32))
class MLP(nn.Module):
    def __init__(s):
        super().__init__(); d = [2048, 512, 256, 128]; s.h = nn.ModuleList([nn.Linear(d[i], d[i + 1]) for i in range(3)]); s.o = nn.Linear(128, 1)
    def forward(s, x):
        x = Fn.dropout(x, cfg["in_drop"], s.training)
        for l in s.h: x = Fn.dropout(Fn.gelu(l(x)), cfg["drop"], s.training)
        return s.o(x).squeeze(-1)
def fit(Xtr, ytr, wtr, seed):
    torch.manual_seed(seed); mu, sd = np.average(ytr, weights=wtr), ytr.std(); Xt = G(Xtr); yt = G(((ytr - mu) / sd).astype(np.float32)); wt = G(wtr.astype(np.float32)); m = MLP().to(dev); opt = torch.optim.AdamW(m.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"]); n = len(ytr)
    for _ in range(max(1, int(round(100 * 4648 / n)))):
        m.train(); p = torch.randperm(n, device=dev)
        for i in range(0, n, 128): j = p[i:i + 128]; loss = (wt[j] * (m(Xt[j]) - yt[j]) ** 2).sum() / wt[j].sum(); opt.zero_grad(); loss.backward(); opt.step()
    m.eval(); return m, mu, sd
@torch.no_grad()
def pr(mm, A): m, mu, sd = mm; return m(G(A)).cpu().numpy() * sd + mu
def students(Xtr, ytr, wtr, s0): ms = [fit(Xtr, ytr, wtr, s0 + k) for k in range(5)]; return [np.mean([pr(m, A) for m in ms], 0) for A in (X[H], XE)]
orig_tr = np.array(rest[:ntr]); orig_te = np.array(rest[ntr:]); moved = np.isin(orig_te, np.array(tr)); print("restored 8:2 split:", len(orig_tr), "train /", len(orig_te), "test ; test compounds the teacher saw (moved):", int(moved.sum()), flush=True)
def rec2(name, pt, ph, pe, extra=None):
    rows.append(dict(model=name, orig_test_R2=r2_score(y[orig_te], pt), orig_test_MAE=mean_absolute_error(y[orig_te], pt), test_moved_R2=r2_score(y[orig_te][moved], pt[moved]), test_unmoved_R2=r2_score(y[orig_te][~moved], pt[~moved]),
                     holdout_R2=r2_score(y[H], ph), ext_R2=r2_score(ye, pe), ext_MAE=mean_absolute_error(ye, pe), **(extra or {})))
rows.clear(); T_te = np.array([pk(m, Z[orig_te]) for m in tm]).mean(0); rec2("Teacher (EJ-loop final state, 5 nets)", T_te, TH.mean(0), TE.mean(0))
def students(Xtr_, ytr_, wtr_, s0): ms = [fit(Xtr_, ytr_, wtr_, s0 + k) for k in range(5)]; return [np.mean([pr(m, A) for m in ms], 0) for A in (X[orig_te], X[H], XE)]
Xtr, ytr = X[orig_tr], y[orig_tr]; w = np.ones(len(orig_tr), np.float32); tp = TP.mean(0).astype(np.float32); t_tr = np.array([pk(m, Z[orig_tr]) for m in tm]).mean(0).astype(np.float32); t_te = T_te.astype(np.float32)
a = students(Xtr, ytr, w, 10); rec2("R0 student: original 80% true labels only (no teacher)", *a)
a = students(np.vstack([Xtr, XPc]), np.concatenate([ytr, tp]), np.concatenate([w, np.full(len(tp), .5, np.float32)]), 20); rec2("S1 + teacher soft labels on unlabeled pool", *a)
a = students(np.vstack([Xtr, XPc, X[orig_te]]), np.concatenate([ytr, tp, t_te]), np.concatenate([w, np.full(len(tp), .5, np.float32), np.full(len(t_te), .5, np.float32)]), 30); rec2("S2 + teacher soft labels on pool AND on the restored test inputs (transductive)", *a)
a = students(Xtr, 0.5 * ytr + 0.5 * t_tr, w, 40); rec2("S3 born-again: targets 0.5*y + 0.5*teacher(train compounds)", *a)
a = students(np.vstack([Xtr, XPc]), np.concatenate([t_tr, tp]), np.ones(len(t_tr) + len(tp), np.float32), 50); rec2("S4 teacher soft labels ONLY (train compounds + pool)", *a)
R = pd.DataFrame(rows); R.to_csv(f"{P}/results/loop_teacher_student.csv", index=False); print(R.round(3).to_string(index=False))
