"""Noise-aware + iterative self-training MLP for HDAC6 pIC50 (8:2 splits, no validation set, Ens5).

Features : ECFP6c + FCFP4c + AtomPair + Torsion + MACCS + Avalon + ErG + RDKit descriptors (the best representation of the bake-off; desc z-scored on TRAIN rows)
Config   : per split, the (lr, wd, dropout, input-dropout, epochs) chosen by the inner-CV baseline run (training data only) -> every variant uses the SAME config,
           so differences are due to the noise handling only.  Baseline (MSE loss) = metrics_feat_<all-features>.csv.
Variants (each: 5 networks, Ens5 = mean):
  V1 huber        : Huber loss (delta = 0.5 z-units ~ 0.5 log units) instead of MSE
  V2 huber+repl   : V1 + replicate-aware weights w = 1/(1+(spread/0.5)^2) for compounds measured in several assays (spread = max-min pIC50)
  V3 huber+clean  : V1 + 2 rounds of out-of-fold label cleaning: 3-fold OOF residuals r_i (fold structure as in CV: KFold / scaffold-grouped); robust scale s = 1.4826*MAD;
                    w_i = clip((2 s/|r_i|)^2, 0.05, 1); retrain with weights.  Uses TRAINING labels only.
  V4 V3+selftrain : noisy-student self-training on an UNLABELLED pool (5,186 real compounds with an isoform label but no HDAC6 label):
                    teacher (V3 Ens5) pseudo-labels the pool, the 50 % most consistent pseudo-labels (lowest member SD) are added with weight 0.3, student retrained from scratch
                    (dropout + input-dropout = noise), 2 iterations.
Leakage guards for the pool: test compounds are not in the pool by construction; scaffold splits drop pool compounds whose Murcko scaffold occurs in the test set;
temporal split drops pool compounds first published after the last training year; external-set compounds are excluded; test/external data are never pseudo-labelled or used for any choice.
Usage: python 50_noise_aware_82.py            (env SPLITS=random82_s0,... to restrict)"""
import os, sys, time, json, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
from sklearn.model_selection import KFold, GroupKFold
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from scipy.stats import pearsonr, spearmanr
torch.set_num_threads(3)
P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); PR = f"{P}/data/processed"; dev = torch.device("cuda")
SPEC = "ecfp6c+fcfp4c+ap+tt+maccs+avalon+erg+desc"; BASEFILE = f"{P}/results/metrics_feat_{SPEC.replace('+', '_')}.csv"
BLOCKS = SPEC.split("+"); DISC = [b for b in BLOCKS if b != "desc"]; NMEM, DELTA, LAMBDA_PL = 5, 0.5, 0.3
df = pd.read_csv(f"{PR}/HDAC6_clean_with_splits82.csv"); ext = pd.read_csv(f"{PR}/HDAC6_external_with_scaffold.csv"); pool = pd.read_csv(f"{PR}/HDAC6_pool.csv")
y = df.pIC50.values.astype(np.float32); ye = ext.pIC50.values.astype(np.float32); NE = len(ext); scaf = df.scaffold.fillna("").values; pscaf = pool.scaffold.fillna("").values
FX = dict(np.load(f"{PR}/HDAC6_features_extra.npz")); FP_ = dict(np.load(f"{PR}/HDAC6_pool_features.npz"))
def tf(a, b):
    a = a.astype(np.float32)
    if b in ("ecfp6c", "fcfp4c", "ap", "tt", "avalon", "erg"): return np.log1p(a)
    if b == "desc": return np.sign(a) * np.log1p(np.abs(a))
    return a
Xb = torch.tensor(np.hstack([tf(FX[b], b) for b in DISC])).to(dev); Xbe = torch.tensor(np.hstack([tf(FX[b + "_ext"], b) for b in DISC])).to(dev); Xbp = torch.tensor(np.hstack([tf(FP_[b], b) for b in DISC])).to(dev)
Dr, Dre, Dpr = tf(FX["desc"], "desc"), tf(FX["desc_ext"], "desc"), tf(FP_["desc"], "desc"); NIN = Xb.shape[1] + Dr.shape[1]
spread = df.spread.fillna(0).values.astype(np.float32); nmeas = df.n_meas.values
W_REPL = np.where(nmeas > 1, 1.0 / (1.0 + (spread / 0.5) ** 2), 1.0).astype(np.float32)
base = pd.read_csv(BASEFILE); base = base[(base.model == "Ens5") & (base.subset == "test")].set_index("split")


def set_inputs(tr):
    mu, sd = Dr[tr].mean(0), Dr[tr].std(0); sd[sd == 0] = 1; z = lambda D: torch.tensor(np.clip((D - mu) / sd, -5, 5)).to(dev)
    return torch.cat([Xb, z(Dr)], 1), torch.cat([Xbe, z(Dre)], 1), torch.cat([Xbp, z(Dpr)], 1)


class MLP(nn.Module):
    def __init__(s, drop, in_drop):
        super().__init__(); d = [NIN, 512, 256, 128]; s.hid = nn.ModuleList([nn.Linear(d[i], d[i + 1]) for i in range(3)]); s.out = nn.Linear(128, 1); s.drop, s.idrop = drop, in_drop
    def forward(s, x):
        x = Fn.dropout(x, s.idrop, s.training)
        for l in s.hid: x = Fn.dropout(Fn.gelu(l(x)), s.drop, s.training)
        return s.out(x).squeeze(-1)


def train(Xtr, ytr, w, cfg, epochs, seed, huber=True):
    torch.manual_seed(seed); np.random.seed(seed); torch.cuda.manual_seed_all(seed)
    mu, sd = float(ytr.mean()), float(ytr.std()); yt = torch.tensor((ytr - mu) / sd, device=dev); wt = torch.tensor(w, device=dev, dtype=torch.float32)
    m = MLP(cfg["drop"], cfg["in_drop"]).to(dev); opt = torch.optim.AdamW(m.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"]); n = len(ytr)
    for ep in range(epochs):
        m.train(); perm = torch.randperm(n, device=dev)
        for i in range(0, n, 128):
            j = perm[i:i + 128]; e = m(Xtr[j]) - yt[j]
            l = Fn.huber_loss(e, torch.zeros_like(e), delta=DELTA, reduction="none") if huber else e ** 2
            loss = (wt[j] * l).sum() / wt[j].sum().clamp(min=1e-6); opt.zero_grad(); loss.backward(); opt.step()
    return m, mu, sd

@torch.no_grad()
def pred(m, A, mu, sd): m.eval(); return m(A).cpu().numpy() * sd + mu

def ensemble(Xtr, ytr, w, cfg, ne, s0, XP_list, huber=True):
    outs = [[] for _ in XP_list]
    for k in range(NMEM):
        m, mu, sd = train(Xtr, ytr, w, cfg, ne, 1000 * s0 + k, huber)
        for i, A in enumerate(XP_list): outs[i].append(pred(m, A, mu, sd))
    return [np.array(o) for o in outs]            # each: (NMEM, n)

def metr(a, b):
    return dict(R2=r2_score(a, b), MAE=mean_absolute_error(a, b), RMSE=mean_squared_error(a, b) ** .5, Pearson=pearsonr(a, b)[0], Spearman=spearmanr(a, b)[0])


def oof_weights(X, tr, ytr, w0, cfg, ne, split, s0, rounds=2):
    rk = split.startswith("random"); w = w0.copy(); info = []
    folds = list(KFold(3, shuffle=True, random_state=0).split(tr)) if rk else list(GroupKFold(3).split(tr, groups=scaf[tr]))
    for r in range(rounds):
        oof = np.zeros(len(tr), np.float32)
        for k, (a, b) in enumerate(folds):
            m, mu, sd = train(X[tr[a]], ytr[a], w[a], cfg, ne, 500 + 10 * r + k); oof[b] = pred(m, X[tr[b]], mu, sd)
        res = ytr - oof; s = 1.4826 * np.median(np.abs(res - np.median(res))); w = np.clip((2 * s / np.maximum(np.abs(res), 1e-6)) ** 2, 0.05, 1.0).astype(np.float32)
        info.append(dict(round=r + 1, oof_R2=float(r2_score(ytr, oof)), robust_sigma=float(s), frac_downweighted=float((w < 1).mean()), mean_w=float(w.mean())))
    return w, info


def run(split):
    s0 = int(split.split("_s")[1]) if "_s" in split else 0
    lab = df[split].values; tr, te = np.where(lab == "train")[0], np.where(lab == "test")[0]; ytr = y[tr]
    b = base.loc[split]; cfg = json.loads(b.chosen); ne = int(b.chosen_epochs); X, XE, XP = set_inputs(tr)
    # pool exclusions
    keep = np.ones(len(pool), bool)
    if split.startswith("scaffold"): keep &= ~np.isin(pscaf, list(set(scaf[te])))
    if split.startswith("temporal"): keep &= pool.year.values <= df.year.values[tr].max()
    XPk = XP[torch.tensor(np.where(keep)[0], device=dev)]; stat = dict(pool_total=len(pool), pool_used=int(keep.sum()), pool_removed=int((~keep).sum()), cfg=json.dumps(cfg), epochs=ne)
    out, preds, extra = [], [], {}
    def record(name, arrs, note=""):
        for sub, A, yt, idx in (("test", arrs[0], y[te], te), ("ext", arrs[1], ye, np.arange(NE))):
            pe = A.mean(0); r = metr(yt, pe); r.update(split=split, variant=name, subset=sub, n=len(yt), R2_single_mean=float(np.mean([r2_score(yt, A[k]) for k in range(NMEM)])), note=note, **stat); out.append(r)
            preds.append(pd.DataFrame(dict(split=split, variant=name, subset=sub, idx=idx, y_true=yt, y_pred=pe)))
    # V1
    a = ensemble(X[tr], ytr, np.ones(len(tr), np.float32), cfg, ne, s0, [X[te], XE]); record("V1_huber", a)
    # V2
    a = ensemble(X[tr], ytr, W_REPL[tr], cfg, ne, s0, [X[te], XE]); record("V2_huber_repl", a, note=f"mean_w={W_REPL[tr].mean():.3f}")
    # V3
    w3, info = oof_weights(X, tr, ytr, np.ones(len(tr), np.float32), cfg, ne, split, s0)
    a3 = ensemble(X[tr], ytr, w3, cfg, ne, s0, [X[te], XE, XPk]); record("V3_huber_clean", a3[:2], note=json.dumps(info))
    # V4: self-training, 2 iterations
    teach = a3[2]
    for it in (1, 2):
        pl, sdv = teach.mean(0), teach.std(0); sel = sdv <= np.median(sdv); selt = torch.tensor(np.where(sel)[0], device=dev)
        Xs = torch.cat([X[tr], XPk[selt]]); ys = np.concatenate([ytr, pl[sel]]); ws = np.concatenate([w3, np.full(sel.sum(), LAMBDA_PL, np.float32)])
        st = ensemble(Xs, ys, ws, cfg, ne, s0, [X[te], XE, XPk]); record(f"V4_selftrain_it{it}", st[:2], note=f"pseudo-labelled {int(sel.sum())} of {len(pl)}; PL sd median {np.median(sdv):.3f}"); teach = st[2]
    return out, preds


if __name__ == "__main__":
    splits = os.environ.get("SPLITS", ",".join([f"random82_s{s}" for s in range(5)] + [f"scaffold82_s{s}" for s in range(5)] + ["temporal82"])).split(","); tag = os.environ.get("TAG", "")
    R, PRD = [], []
    for sp in splits:
        t0 = time.time(); r, p = run(sp); R += r; PRD += p; bt = base.loc[sp]
        line = " | ".join(f"{v}: {[x for x in r if x['variant'] == v and x['subset'] == 'test'][0]['R2']:.3f}" for v in ("V1_huber", "V2_huber_repl", "V3_huber_clean", "V4_selftrain_it1", "V4_selftrain_it2"))
        print(f"{sp} {time.time()-t0:.0f}s | test R2 baseline(MSE): {bt.R2:.3f} | {line}", flush=True)
        pd.DataFrame(R).to_csv(f"{P}/results/metrics_noise{tag}.csv", index=False)
    pd.concat(PRD).to_csv(f"{P}/results/predictions_noise{tag}.csv.gz", index=False); print("done")
