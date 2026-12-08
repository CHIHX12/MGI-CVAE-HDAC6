"""Regularised ECFP-MLP (3 hidden layers, GELU, AdamW) with hyper-parameters AND stopping epoch chosen by CV inside the TRAIN set.

Why: the fixed-200-epoch, unregularised network overfits (train R2 0.84 vs test 0.49).  There is no validation split (8:2), so the
training portion is split 3-fold (shuffled KFold for random splits, GroupKFold by Bemis-Murcko scaffold for scaffold/temporal splits).
For each config the mean CV-RMSE curve over epochs is computed; the (config, n_epochs<=200) with the lowest CV-RMSE is picked.
The test set and the external set are never used for any choice and are scored once with the final model(s).
Final model = 5 independently seeded networks trained on the whole training portion with the chosen config & epoch count; Ens5 = mean.
Grid (8 configs): (lr, weight_decay) in {(1e-4, 0.01), (5e-4, 0.3)} x hidden dropout {0.2, 0.5} x input (bit) dropout {0, 0.2};  batch 128.
Usage: python 16_mlp_tuned_82.py ecfp4_cnt            [env SPLITS=random82_s0,scaffold82_s0 to restrict]
"""
import sys, os, time, json, itertools, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from sklearn.model_selection import KFold, GroupKFold
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from scipy.stats import pearsonr, spearmanr
RDLogger.DisableLog("rdApp.*"); torch.set_num_threads(3)
SPEC = sys.argv[1] if len(sys.argv) > 1 else "ecfp6c"; BLOCKS = SPEC.split("+"); VAR = SPEC.replace("+", "_")
EPOCHS, BS, NMEM, EVAL_EVERY = int(os.environ.get("EPOCHS", "300")), 128, 5, 5
GRID = [dict(lr=1e-3, wd=0.3, drop=0.1, in_drop=0.2), dict(lr=1e-3, wd=1.0, drop=0.1, in_drop=0.2), dict(lr=1e-3, wd=0.3, drop=0.2, in_drop=0.4), dict(lr=5e-4, wd=0.3, drop=0.2, in_drop=0.2)]
P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); dev = torch.device("cuda")
df = pd.read_csv(f"{P}/data/processed/HDAC6_clean_with_splits82.csv"); ext = pd.read_csv(f"{P}/data/processed/HDAC6_external_with_scaffold.csv")
y = df.pIC50.values.astype(np.float32); ye = ext.pIC50.values.astype(np.float32); NE = len(ext); scaf = df.scaffold.fillna("").values
FX = dict(np.load(f"{P}/data/processed/HDAC6_features_extra.npz")); FX.update(dict(np.load(f"{P}/data/processed/HDAC6_features_emb.npz"))); FX.update(dict(np.load(f"{P}/data/processed/HDAC6_features_minimol.npz"))); FX.update({k: v for k, v in np.load(f"{P}/data/processed/HDAC6_features_dock.npz").items() if not k.endswith("_names")})
def tf(b, ext_=False):
    a = FX[b + ("_ext" if ext_ else "")].astype(np.float32)
    if b in ("ecfp6c", "fcfp4c", "ap", "tt", "avalon", "erg"): return np.log1p(a)
    if b == "desc": return np.sign(a) * np.log1p(np.abs(a))        # signed log; z-scored per split (train stats) later
    if b in ("dockS", "dockV"): return np.sign(a) * np.log1p(np.abs(a))   # KRINA interaction-pattern energies; z-scored per split (train stats) later
    if b in ("cberta", "minimol"): return a                                       # frozen ChemBERTa embedding; z-scored per split later
    return a                                                         # maccs bits
CONT = [b for b in BLOCKS if b in ("desc", "cberta", "dockS", "dockV", "minimol")]; disc = [b for b in BLOCKS if b not in CONT]; HASDESC = bool(CONT)
Xb = torch.tensor(np.hstack([tf(b) for b in disc])).to(dev) if disc else None; Xbe = torch.tensor(np.hstack([tf(b, True) for b in disc])).to(dev) if disc else None
Dr = np.hstack([tf(b) for b in CONT]) if HASDESC else None; Dre = np.hstack([tf(b, True) for b in CONT]) if HASDESC else None
X = XE = None; NIN = (Xb.shape[1] if disc else 0) + (Dr.shape[1] if HASDESC else 0)
def set_inputs(tr):
    """per-split inputs; the descriptor block is z-scored with TRAIN-row statistics only"""
    global X, XE
    parts, parts_e = ([Xb], [Xbe]) if disc else ([], [])
    if HASDESC:
        mu, sd = Dr[tr].mean(0), Dr[tr].std(0); sd[sd == 0] = 1
        parts.append(torch.tensor(np.clip((Dr - mu) / sd, -5, 5)).to(dev)); parts_e.append(torch.tensor(np.clip((Dre - mu) / sd, -5, 5)).to(dev))
    X, XE = torch.cat(parts, 1), torch.cat(parts_e, 1)


class MLP(nn.Module):
    def __init__(s, drop, in_drop, nin=None):
        super().__init__(); d = [nin or NIN, 512, 256, 128]; s.hid = nn.ModuleList([nn.Linear(d[i], d[i + 1]) for i in range(3)]); s.out = nn.Linear(128, 1); s.drop, s.idrop = drop, in_drop
    def forward(s, x):
        x = Fn.dropout(x, s.idrop, s.training)
        for l in s.hid: x = Fn.dropout(Fn.gelu(l(x)), s.drop, s.training)
        return s.out(x).squeeze(-1)

def metrics(a, b):
    return dict(R2=r2_score(a, b), MAE=mean_absolute_error(a, b), RMSE=mean_squared_error(a, b) ** .5,
                Pearson=pearsonr(a, b)[0] if np.std(b) > 0 else np.nan, Spearman=spearmanr(a, b)[0] if np.std(b) > 0 else np.nan)

@torch.no_grad()
def predict(m, A, mu, sd): m.eval(); return m(A).cpu().numpy() * sd + mu

def fit(tr, ytr, cfg, seed, n_epochs, va=None, yva=None):
    """train on rows tr; if va given, return list of (epoch, val RMSE) every EVAL_EVERY epochs; else return model"""
    torch.manual_seed(seed); np.random.seed(seed); torch.cuda.manual_seed_all(seed)
    mu, sd = float(ytr.mean()), float(ytr.std()); Xtr = X[tr]; yt = torch.tensor((ytr - mu) / sd, device=dev)
    m = MLP(cfg["drop"], cfg["in_drop"]).to(dev); opt = torch.optim.AdamW(m.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"]); curve = []
    for ep in range(1, n_epochs + 1):
        m.train(); perm = torch.randperm(len(tr), device=dev)
        for i in range(0, len(tr), BS):
            j = perm[i:i + BS]; opt.zero_grad(); Fn.mse_loss(m(Xtr[j]), yt[j]).backward(); opt.step()
        if va is not None and ep % EVAL_EVERY == 0: curve.append((ep, mean_squared_error(yva, predict(m, X[va], mu, sd)) ** .5))
    return curve if va is not None else (m, mu, sd)


def choose(tr, split):
    rk = split.startswith("random")
    folds = list(KFold(3, shuffle=True, random_state=0).split(tr)) if rk else list(GroupKFold(3).split(tr, groups=scaf[tr]))
    best = (1e9, None, None); table = []
    for ci, cfg in enumerate(GRID):
        curves = np.array([[v for _, v in fit(tr[a], y[tr[a]], cfg, 7 + k, EPOCHS, tr[b], y[tr[b]])] for k, (a, b) in enumerate(folds)])  # folds x checkpoints
        mean = curves.mean(0); k = int(np.argmin(mean)); table.append(dict(cfg=ci, **cfg, best_epoch=(k + 1) * EVAL_EVERY, cv_rmse=float(mean[k])))
        if mean[k] < best[0]: best = (float(mean[k]), cfg, (k + 1) * EVAL_EVERY)
    return best, table


def run(split, shuffle=False, fixed=None):
    s0 = int(split.split("_s")[1]) if "_s" in split else 0
    lab = df[split].values; tr, te = np.where(lab == "train")[0], np.where(lab == "test")[0]; ytr = y[tr].copy(); set_inputs(tr)
    if shuffle: ytr = np.random.RandomState(1).permutation(ytr)
    if fixed is None: (cvr, cfg, ne), tbl = choose(tr, split)
    else: cfg, ne = fixed; cvr, tbl = np.nan, []
    truth = {"train": ytr if shuffle else y[tr], "test": y[te], "ext": ye}; Pm = {"train": [], "test": [], "ext": []}; rows, preds = [], []
    for k in range(NMEM):
        m, mu, sd = fit(tr, ytr, cfg, 1000 * s0 + k, ne)
        for sub, A in (("train", X[tr]), ("test", X[te]), ("ext", XE)):
            p = predict(m, A, mu, sd); Pm[sub].append(p); r = metrics(truth[sub], p); r.update(split=split, model=f"member{k}", subset=sub, n=len(p), y_shuffled=shuffle); rows.append(r)
    for sub in ("train", "test", "ext"):
        pe = np.mean(Pm[sub], axis=0); r = metrics(truth[sub], pe)
        r.update(split=split, model="Ens5", subset=sub, n=len(pe), y_shuffled=shuffle, chosen=json.dumps(cfg), chosen_epochs=ne, cv_rmse=cvr); rows.append(r)
        if sub != "train":
            preds.append(pd.DataFrame(dict(split=split, model="Ens5", subset=sub, idx=te if sub == "test" else np.arange(NE), y_true=truth[sub], y_pred=pe, y_std_members=np.std(Pm[sub], axis=0), y_shuffled=shuffle)))
    return rows, preds, tbl, (cfg, ne)


if __name__ == "__main__":
    splits = os.environ.get("SPLITS", ",".join([f"random82_s{s}" for s in range(5)] + [f"scaffold82_s{s}" for s in range(5)] + ["temporal82"])).split(",")
    tag = "_feat"; R, PR, TB, chosen = [], [], [], {}
    jobs = [(s, False) for s in splits]
    for sp, sh in jobs:
        t = time.time(); r, p, tbl, ch = run(sp, sh, fixed=chosen.get(sp) if sh else None); R += r; PR += p; TB += [dict(split=sp, **x) for x in tbl]
        if not sh: chosen[sp] = ch
        g = lambda sub: [x for x in r if x["model"] == "Ens5" and x["subset"] == sub][0]
        print(f"[{VAR}] nin={NIN} {sp}{' SHUFFLED' if sh else ''} {time.time()-t:.0f}s | chosen={json.dumps(ch[0])} epochs={ch[1]} | train R2={g('train')['R2']:.3f} | test R2={g('test')['R2']:.3f} MAE={g('test')['MAE']:.3f} RMSE={g('test')['RMSE']:.3f} | ext R2={g('ext')['R2']:.3f} r={g('ext')['Pearson']:.3f}", flush=True)
        pd.DataFrame(R).to_csv(f"{P}/results/metrics{tag}_{VAR}.csv", index=False)
    pd.concat(PR).to_csv(f"{P}/results/predictions{tag}_{VAR}.csv.gz", index=False); pd.DataFrame(TB).to_csv(f"{P}/results/cv_table{tag}_{VAR}.csv", index=False); print("done")
