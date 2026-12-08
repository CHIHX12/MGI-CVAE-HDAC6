"""Controlled demonstration of how augmentation BEFORE the split inflates R2.  Same data (5,810 curated compounds), same MLP (ECFP6 count, tuned-style config), same labels.
 S0  compound split 80/20, no augmentation                     (the clean protocol used throughout)
 S2  compound split 80/20, THEN augment the training compounds (copies = binomially-thinned ECFP counts, 10 % of count mass removed), test = original test compounds
 S1  augment every compound x5 FIRST, then split the ROWS 80/20 at random (a molecule's copies land in both train and test)  <- the leaky order
The 'copies' stand for any alternative representation of the same parent molecule (conformers, docking poses, stereoisomer/salt drawings, noisy augmentation)."""
import os
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn, json, time
from sklearn.metrics import r2_score, mean_squared_error
torch.set_num_threads(3)
P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); dev = torch.device("cuda")
df = pd.read_csv(f"{P}/data/processed/HDAC6_clean_with_splits82.csv"); y = df.pIC50.values.astype(np.float32); FX = np.load(f"{P}/data/processed/HDAC6_features_extra.npz")
C = FX["ecfp6c"].astype(np.int32); N = len(y); K = 5; cfg = dict(lr=1e-3, wd=0.3, drop=0.1, in_drop=0.2); EPOCHS = 120
def thin(c, rng): return rng.binomial(c, 0.9).astype(np.float32)
class MLP(nn.Module):
    def __init__(s):
        super().__init__(); d = [2048, 512, 256, 128]; s.hid = nn.ModuleList([nn.Linear(d[i], d[i + 1]) for i in range(3)]); s.out = nn.Linear(128, 1)
    def forward(s, x):
        x = Fn.dropout(x, cfg["in_drop"], s.training)
        for l in s.hid: x = Fn.dropout(Fn.gelu(l(x)), cfg["drop"], s.training)
        return s.out(x).squeeze(-1)
def fit_eval(Xtr, ytr, tests, seed):
    torch.manual_seed(seed); mu, sd = ytr.mean(), ytr.std(); Xt = torch.tensor(np.log1p(Xtr)).to(dev); yt = torch.tensor((ytr - mu) / sd).to(dev); m = MLP().to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"]); n = len(ytr)
    for ep in range(EPOCHS):
        m.train(); perm = torch.randperm(n, device=dev)
        for i in range(0, n, 128):
            j = perm[i:i + 128]; loss = Fn.mse_loss(m(Xt[j]), yt[j]); opt.zero_grad(); loss.backward(); opt.step()
    m.eval(); out = {}
    with torch.no_grad():
        for name, (X, yy) in tests.items(): p = m(torch.tensor(np.log1p(X).astype(np.float32)).to(dev)).cpu().numpy() * sd + mu; out[name] = (r2_score(yy, p), mean_squared_error(yy, p) ** .5)
    return out
rows = []
for seed in range(3):
    rng = np.random.RandomState(seed); perm = rng.permutation(N); tr, te = perm[:int(.8 * N)], perm[int(.8 * N):]
    # S0 clean
    r = fit_eval(C[tr].astype(np.float32), y[tr], {"train": (C[tr], y[tr]), "test": (C[te], y[te])}, seed); rows.append(("S0 split compounds, no augmentation", seed, *r["train"], *r["test"]))
    # S2 split first, augment train only
    Xa = np.vstack([C[tr].astype(np.float32)] + [thin(C[tr], rng) for _ in range(K - 1)]); ya = np.tile(y[tr], K)
    r = fit_eval(Xa, ya, {"train": (C[tr], y[tr]), "test": (C[te], y[te])}, seed); rows.append(("S2 split compounds FIRST, then augment train", seed, *r["train"], *r["test"]))
    # S1 augment first, then split rows
    Xall = np.vstack([C.astype(np.float32)] + [thin(C, rng) for _ in range(K - 1)]); yall = np.tile(y, K); cid = np.tile(np.arange(N), K)
    pr = rng.permutation(len(yall)); a, b = pr[:int(.8 * len(pr))], pr[int(.8 * len(pr)):]; shared = np.isin(cid[b], cid[a]).mean()
    r = fit_eval(Xall[a], yall[a], {"train": (Xall[a], yall[a]), "test": (Xall[b], yall[b])}, seed); rows.append((f"S1 augment FIRST, then split rows ({100*shared:.0f}% of test rows have a copy of the same molecule in train)", seed, *r["train"], *r["test"]))
    print("seed", seed, "done", flush=True)
R = pd.DataFrame(rows, columns=["scenario", "seed", "train_R2", "train_RMSE", "test_R2", "test_RMSE"]); R["scenario"] = R.scenario.str.replace(r"\(\d+%", "(~100%", regex=True)
R.to_csv(f"{P}/results/leakage_demo.csv", index=False); print(R.groupby("scenario")[["train_R2", "test_R2", "train_RMSE", "test_RMSE"]].agg(["mean", "std"]).round(3).to_string())
