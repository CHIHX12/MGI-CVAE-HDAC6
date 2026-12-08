"""Data augmentation study (fingerprint MLP, ECFP6 count, fixed tuned-style config).
A. CORRECT order (split compounds first, augment TRAIN only) on the 5 random + 5 scaffold 8:2 splits, several augmentation types/strengths -> does augmentation help the clean test set?
   noaug | thin0.9 x5 | thin0.7 x5 | thin0.5 x5 | exact x5 (= SMILES enumeration / conformer copies: identical fingerprint)
B. WRONG order (augment every compound first, then split ROWS 80/20) for thin0.9 x5 and exact x5, on 5 seeds -> reproduces the 0.98 artefact.
Test set is always the original (un-augmented) held-out compounds in A; in B the test rows are augmented copies (that is what the leaky protocol does)."""
import os
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
torch.set_num_threads(3); P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); dev = torch.device("cuda")
df = pd.read_csv(f"{P}/data/processed/HDAC6_clean_with_splits82.csv"); y = df.pIC50.values.astype(np.float32); C = np.load(f"{P}/data/processed/HDAC6_features_extra.npz")["ecfp6c"].astype(np.int32); N = len(y)
cfg = dict(lr=1e-3, wd=0.3, drop=0.1, in_drop=0.2); K = 5
class MLP(nn.Module):
    def __init__(s):
        super().__init__(); d = [2048, 512, 256, 128]; s.hid = nn.ModuleList([nn.Linear(d[i], d[i + 1]) for i in range(3)]); s.out = nn.Linear(128, 1)
    def forward(s, x):
        x = Fn.dropout(x, cfg["in_drop"], s.training)
        for l in s.hid: x = Fn.dropout(Fn.gelu(l(x)), cfg["drop"], s.training)
        return s.out(x).squeeze(-1)
def fit_eval(Xtr, ytr, Xte, yte, seed, total_steps=None):
    torch.manual_seed(seed); mu, sd = ytr.mean(), ytr.std(); Xt = torch.tensor(np.log1p(Xtr).astype(np.float32)).to(dev); yt = torch.tensor((ytr - mu) / sd).to(dev); m = MLP().to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"]); n = len(ytr); steps_per = (n + 127) // 128
    epochs = max(1, int(round(120 * 4648 / n)))  # equalise the number of gradient steps across augmentation sizes
    for ep in range(epochs):
        m.train(); perm = torch.randperm(n, device=dev)
        for i in range(0, n, 128):
            j = perm[i:i + 128]; loss = Fn.mse_loss(m(Xt[j]), yt[j]); opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad(): p = m(torch.tensor(np.log1p(Xte).astype(np.float32)).to(dev)).cpu().numpy() * sd + mu
    return r2_score(yte, p), mean_absolute_error(yte, p), mean_squared_error(yte, p) ** .5
def aug(Xc, kind, rng):
    if kind == "noaug": return [Xc.astype(np.float32)]
    if kind == "exact": return [Xc.astype(np.float32)] * K
    q = float(kind.replace("thin", "")); return [Xc.astype(np.float32)] + [rng.binomial(Xc, q).astype(np.float32) for _ in range(K - 1)]
rows = []
for sp in [f"{k}82_s{s}" for k in ("random", "scaffold") for s in range(5)]:
    tr = np.where(df[sp] == "train")[0]; te = np.where(df[sp] == "test")[0]; seed = int(sp[-1])
    for kind in ["noaug", "thin0.9", "thin0.7", "thin0.5", "exact"]:
        rng = np.random.RandomState(seed); parts = aug(C[tr], kind, rng); Xa = np.vstack(parts); ya = np.tile(y[tr], len(parts))
        r2, mae, rmse = fit_eval(Xa, ya, C[te].astype(np.float32), y[te], seed); rows.append(dict(order="A split-then-augment", split=sp, aug=kind, n_train_rows=len(ya), R2=r2, MAE=mae, RMSE=rmse))
    print(sp, "done", flush=True)
for seed in range(5):
    for kind in ["thin0.9", "exact"]:
        rng = np.random.RandomState(seed); parts = aug(C, kind, rng); Xall = np.vstack(parts); yall = np.tile(y, len(parts)); cid = np.tile(np.arange(N), len(parts))
        pr = rng.permutation(len(yall)); a, b = pr[:int(.8 * len(pr))], pr[int(.8 * len(pr)):]; shared = np.isin(cid[b], cid[a]).mean()
        r2, mae, rmse = fit_eval(Xall[a], yall[a], Xall[b], yall[b], seed); rows.append(dict(order=f"B augment-then-split (rows; {100*shared:.0f}% test rows have sibling in train)", split=f"rowsplit_s{seed}", aug=kind, n_train_rows=len(a), R2=r2, MAE=mae, RMSE=rmse))
    print("B seed", seed, flush=True)
R = pd.DataFrame(rows); R.to_csv(f"{P}/results/augmentation_study.csv", index=False)
R["kind"] = R.split.str.extract(r"^(random|scaffold|rowsplit)")[0]; R["order"] = R.order.str.replace(r"\(rows;.*", "", regex=True)
pd.set_option("display.width", 200)
print(R.groupby(["order", "kind", "aug"])[["R2", "MAE", "RMSE"]].agg(["mean", "std"]).round(3).to_string())
