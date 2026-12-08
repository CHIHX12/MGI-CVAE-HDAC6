"""Re-enactment of the iterative 'move the worst-predicted TEST compound into TRAIN' loop found in the user's own notebooks (EJ/smiles_ pytorch_新指紋_*_ECFP*.ipynb):
   fingerprint -> KernelPCA(400, poly) fitted on ALL compounds (train+test) -> 8:2 split -> repeat { train 3-hidden-layer net (256-128-64, LayerNorm, LeakyReLU, dropout .55, Adam lr .002, 200 epochs)
   from scratch; score test R2; take the test compound with the LARGEST error, append it to the TRAIN set and DROP it from the test set }; checkpoints saved whenever test R2 >= 0.5.
We run exactly that loop on the curated HDAC6 data and additionally score, at every iteration, (i) a HOLD-OUT set H (10 % of compounds, never touched by the loop) and (ii) the external BindingDB set.
Output: results/hard_example_loop{TAG}.csv (iteration, n_train, n_test, test_R2, train_R2, holdout_R2, holdout_MAE, ext_R2, ext_MAE)."""
import os
import numpy as np, pandas as pd, torch, torch.nn as nn, time, sys
from sklearn.decomposition import KernelPCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error
torch.set_num_threads(3); P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); dev = torch.device("cuda"); MAXIT = int(sys.argv[1]) if len(sys.argv) > 1 else 700; STEP = int(sys.argv[2]) if len(sys.argv) > 2 else 1; TAG = sys.argv[3] if len(sys.argv) > 3 else ""
df = pd.read_csv(f"{P}/data/processed/HDAC6_clean_with_splits82.csv"); FX = np.load(f"{P}/data/processed/HDAC6_features_extra.npz")
Xf = (FX["ecfp6c"] > 0).astype(np.float32); Xe = (FX["ecfp6c_ext"] > 0).astype(np.float32); y = df.pIC50.values.astype(np.float32); ye = pd.read_csv(f"{P}/data/processed/HDAC6_external_with_scaffold.csv").pIC50.values.astype(np.float32)
rng = np.random.RandomState(0); perm = rng.permutation(len(y)); H = perm[:581]; rest = perm[581:]; ntr = int(.8 * len(rest)); tr, te = list(rest[:ntr]), list(rest[ntr:])
kp = KernelPCA(n_components=400, kernel="poly").fit(np.vstack([Xf]))      # fitted on ALL compounds (incl. test and hold-out), as in the notebooks
Z, ZE = kp.transform(Xf).astype(np.float32), kp.transform(Xe).astype(np.float32)
sc = StandardScaler().fit(y.reshape(-1, 1)); Y = sc.transform(y.reshape(-1, 1)).ravel().astype(np.float32)
class Net(nn.Module):
    def __init__(s, d=400):
        super().__init__(); s.f = nn.ModuleList([nn.Linear(d, 256), nn.Linear(256, 128), nn.Linear(128, 64)]); s.ln = nn.ModuleList([nn.LayerNorm(256), nn.LayerNorm(128), nn.LayerNorm(64)]); s.o = nn.Linear(64, 1); s.dp = nn.Dropout(.55); s.a = nn.LeakyReLU()
    def forward(s, x):
        for f, l in zip(s.f, s.ln): x = s.dp(s.a(l(f(x))))
        return s.o(x)
G = lambda a: torch.tensor(a, device=dev)
Zt, Zet = G(Z), G(ZE); Yt = G(Y); rows = []; t0 = time.time()
for it in range(MAXIT):
    torch.manual_seed(it); m = Net().to(dev); opt = torch.optim.Adam(m.parameters(), lr=.002); ti = G(np.array(tr)); n = len(tr)
    for ep in range(200):
        m.train(); p = torch.randperm(n, device=dev)
        for i in range(0, n, 128):
            j = ti[p[i:i + 128]]; loss = ((m(Zt[j]).squeeze(-1) - Yt[j]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad(): ptr, pte, ph, pe = [m(Zt[G(np.array(a))]).squeeze(-1).cpu().numpy() for a in (tr, te, list(H), list(range(0)) or [0])][:3] + [m(Zet).squeeze(-1).cpu().numpy()]
    inv = lambda a: sc.inverse_transform(a.reshape(-1, 1)).ravel()
    ptr, pte, ph, pe = inv(ptr), inv(pte), inv(ph), inv(pe); rt = r2_score(y[tr], ptr); re = r2_score(y[te], pte)
    rows.append(dict(iteration=it, n_train=len(tr), n_test=len(te), test_R2=re, train_R2=rt, holdout_R2=r2_score(y[H], ph), holdout_MAE=mean_absolute_error(y[H], ph), ext_R2=r2_score(ye, pe), ext_MAE=mean_absolute_error(ye, pe), test_MAE=mean_absolute_error(y[te], pte)))
    if it % 10 == 0 or re >= .9: pd.DataFrame(rows).to_csv(f"{P}/results/hard_example_loop{TAG}.csv", index=False); print({k: round(v, 3) for k, v in rows[-1].items()}, f"{time.time()-t0:.0f}s", flush=True)
    if re >= 0.985: break
    for w in sorted(np.argsort(-np.abs(pte - y[te]))[:STEP].tolist(), reverse=True): tr.append(te.pop(w))        # worst STEP test compound(s) -> train
pd.DataFrame(rows).to_csv(f"{P}/results/hard_example_loop{TAG}.csv", index=False); print("finished")
