"""V3 label cleaning (Huber + 2 rounds of out-of-fold down-weighting, as in 50_noise_aware_82.py) applied to the ALL-features + KRINA interaction-pattern (dockS) model.
Same per-split config as the plain dockS run (metrics_feat_<spec>.csv).  No self-training (the unlabelled pool was not docked).  Compare: plain dockS (MSE) vs V3 on the same splits."""
import os, sys, time, json, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
from sklearn.model_selection import KFold, GroupKFold
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from scipy.stats import pearsonr, spearmanr
torch.set_num_threads(3)
P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); PR = f"{P}/data/processed"; dev = torch.device("cuda"); NMEM, DELTA = 5, 0.5
SPEC = "ecfp6c+fcfp4c+ap+tt+maccs+avalon+erg+desc+dockS"; BASEFILE = f"{P}/results/metrics_feat_{SPEC.replace('+', '_')}.csv"
BL = SPEC.split("+"); CONT = [b for b in BL if b in ("desc", "dockS")]; DISC = [b for b in BL if b not in CONT]
df = pd.read_csv(f"{PR}/HDAC6_clean_with_splits82.csv"); ext = pd.read_csv(f"{PR}/HDAC6_external_with_scaffold.csv"); y = df.pIC50.values.astype(np.float32); ye = ext.pIC50.values.astype(np.float32); NE = len(ext); scaf = df.scaffold.fillna("").values
FX = dict(np.load(f"{PR}/HDAC6_features_extra.npz")); FX.update({k: v for k, v in np.load(f"{PR}/HDAC6_features_dock.npz").items() if not k.endswith("_names")})
def tf(a, b):
    a = a.astype(np.float32)
    if b in ("ecfp6c", "fcfp4c", "ap", "tt", "avalon", "erg"): return np.log1p(a)
    if b in ("desc", "dockS"): return np.sign(a) * np.log1p(np.abs(a))
    return a
Xb = torch.tensor(np.hstack([tf(FX[b], b) for b in DISC])).to(dev); Xbe = torch.tensor(np.hstack([tf(FX[b + "_ext"], b) for b in DISC])).to(dev)
Dr = np.hstack([tf(FX[b], b) for b in CONT]); Dre = np.hstack([tf(FX[b + "_ext"], b) for b in CONT]); NIN = Xb.shape[1] + Dr.shape[1]
base = pd.read_csv(BASEFILE); base = base[(base.model == "Ens5") & (base.subset == "test")].set_index("split")
def set_inputs(tr):
    mu, sd = Dr[tr].mean(0), Dr[tr].std(0); sd[sd == 0] = 1; z = lambda D: torch.tensor(np.clip((D - mu) / sd, -5, 5)).to(dev)
    return torch.cat([Xb, z(Dr)], 1), torch.cat([Xbe, z(Dre)], 1)
class MLP(nn.Module):
    def __init__(s, drop, in_drop):
        super().__init__(); d = [NIN, 512, 256, 128]; s.hid = nn.ModuleList([nn.Linear(d[i], d[i + 1]) for i in range(3)]); s.out = nn.Linear(128, 1); s.drop, s.idrop = drop, in_drop
    def forward(s, x):
        x = Fn.dropout(x, s.idrop, s.training)
        for l in s.hid: x = Fn.dropout(Fn.gelu(l(x)), s.drop, s.training)
        return s.out(x).squeeze(-1)
def train(Xtr, ytr, w, cfg, epochs, seed, huber=True):
    torch.manual_seed(seed); np.random.seed(seed); torch.cuda.manual_seed_all(seed); mu, sd = float(ytr.mean()), float(ytr.std()); yt = torch.tensor((ytr - mu) / sd, device=dev); wt = torch.tensor(w, device=dev, dtype=torch.float32)
    m = MLP(cfg["drop"], cfg["in_drop"]).to(dev); opt = torch.optim.AdamW(m.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"]); n = len(ytr)
    for ep in range(epochs):
        m.train(); perm = torch.randperm(n, device=dev)
        for i in range(0, n, 128):
            j = perm[i:i + 128]; e = m(Xtr[j]) - yt[j]; l = Fn.huber_loss(e, torch.zeros_like(e), delta=DELTA, reduction="none") if huber else e ** 2
            loss = (wt[j] * l).sum() / wt[j].sum().clamp(min=1e-6); opt.zero_grad(); loss.backward(); opt.step()
    return m, mu, sd
@torch.no_grad()
def pred(m, A, mu, sd): m.eval(); return m(A).cpu().numpy() * sd + mu
def metr(a, b): return dict(R2=r2_score(a, b), MAE=mean_absolute_error(a, b), RMSE=mean_squared_error(a, b) ** .5, Pearson=pearsonr(a, b)[0], Spearman=spearmanr(a, b)[0])
def run(split):
    s0 = int(split.split("_s")[1]) if "_s" in split else 0; lab = df[split].values; tr, te = np.where(lab == "train")[0], np.where(lab == "test")[0]; ytr = y[tr]
    b = base.loc[split]; cfg = json.loads(b.chosen); ne = int(b.chosen_epochs); X, XE = set_inputs(tr)
    folds = list(KFold(3, shuffle=True, random_state=0).split(tr)) if split.startswith("random") else list(GroupKFold(3).split(tr, groups=scaf[tr])); w = np.ones(len(tr), np.float32)
    for r in range(2):
        oof = np.zeros(len(tr), np.float32)
        for k, (a, bb) in enumerate(folds): m, mu, sd = train(X[tr[a]], ytr[a], w[a], cfg, ne, 500 + 10 * r + k); oof[bb] = pred(m, X[tr[bb]], mu, sd)
        res = ytr - oof; s = 1.4826 * np.median(np.abs(res - np.median(res))); w = np.clip((2 * s / np.maximum(np.abs(res), 1e-6)) ** 2, 0.05, 1).astype(np.float32)
    Pt, Pe = [], []
    for k in range(NMEM): m, mu, sd = train(X[tr], ytr, w, cfg, ne, 1000 * s0 + k); Pt.append(pred(m, X[te], mu, sd)); Pe.append(pred(m, XE, mu, sd))
    out = []
    for sub, arr, yt in (("test", np.array(Pt), y[te]), ("ext", np.array(Pe), ye)):
        r = metr(yt, arr.mean(0)); r.update(split=split, variant="V3_dockS", subset=sub, n=len(yt), frac_downweighted=float((w < 1).mean())); out.append(r)
    return out
if __name__ == "__main__":
    splits = os.environ.get("SPLITS", ",".join([f"random82_s{s}" for s in range(5)] + [f"scaffold82_s{s}" for s in range(5)] + ["temporal82"])).split(","); R = []
    for sp in splits:
        t0 = time.time(); R += run(sp); a = [x for x in R if x["split"] == sp]
        print(f"{sp} {time.time()-t0:.0f}s | V3+dockS test R2 {a[0]['R2']:.3f} (plain dockS {base.loc[sp].R2:.3f}) | ext R2 {a[1]['R2']:.3f} MAE {a[1]['MAE']:.3f} r {a[1]['Pearson']:.3f}", flush=True)
        pd.DataFrame(R).to_csv(f"{P}/results/metrics_v3dock.csv", index=False)
    print("done")
