"""Multi-task (HDAC6 + HDAC1/2/3/8/10) MLP with V3 noise-aware label cleaning, all-features input, 8:2 splits, Ens5.

Variants (same per-split config = the one chosen by inner CV in 31_multitask_82.py; same training rows; same leakage controls as 31):
  MT_MSE : masked per-task MSE, no cleaning (all-feature baseline)
  MT_V3  : masked per-task HUBER (delta 0.5 z) + 2 rounds of out-of-fold label cleaning.  OOF = 3-fold over the training rows (KFold for random,
           scaffold-grouped for scaffold/temporal; held-out rows fully masked in training); for EACH task the robust residual scale s_t = 1.4826*MAD is computed on that
           task's labelled entries and w = clip((2 s_t/|r|)^2, 0.05, 1) is assigned per (compound, task) entry.
Evaluation: HDAC6 on test and external; isoform tasks on the held-out test compounds that carry a measured isoform value (their labels never entered training).
Usage: python 52_mt_clean_82.py   (env SPLITS=... to restrict; TAG=... suffix)"""
import os, sys, time, json, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.model_selection import KFold, GroupKFold
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from scipy.stats import pearsonr, spearmanr
RDLogger.DisableLog("rdApp.*"); torch.set_num_threads(3)
TASKS = ["HDAC6", "HDAC1", "HDAC2", "HDAC3", "HDAC8", "HDAC10"]; NT = len(TASKS); NMEM, DELTA = 5, 0.5
P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); PR = f"{P}/data/processed"; dev = torch.device("cuda")
h6 = pd.read_csv(f"{PR}/HDAC6_clean_with_splits82.csv"); ext = pd.read_csv(f"{PR}/HDAC6_external_with_scaffold.csv")
iso = {n: pd.read_csv(f"{PR}/{n}_clean.csv") for n in TASKS[1:]}; pool = pd.read_csv(f"{PR}/HDAC6_pool.csv"); cfgs = pd.read_csv(f"{P}/results/mt_chosen_configs.csv").set_index("split")
# ---- union table, identical construction to 31_multitask_82.py
rows = h6[["parent", "smiles", "year", "scaffold"]].copy(); rows["scaffold"] = rows.scaffold.fillna("")
extra = pd.concat([d[["parent", "smiles", "year"]] for d in iso.values()]).drop_duplicates("parent"); extra = extra[~extra.parent.isin(set(h6.parent))].copy()
extra["scaffold"] = [MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(s), includeChirality=False) for s in extra.smiles]
U = pd.concat([rows, extra], ignore_index=True); NH6, N = len(h6), len(U); pidx = {p: i for i, p in enumerate(U.parent)}
Y = np.full((N, NT), np.nan, np.float32); YR = np.full((N, NT), np.nan, np.float32); Y[:NH6, 0] = h6.pIC50.values; YR[:NH6, 0] = h6.year.values
for t, n in enumerate(TASKS[1:], 1):
    for p, v, yr in zip(iso[n].parent, iso[n].pIC50, iso[n].year): Y[pidx[p], t] = v; YR[pidx[p], t] = yr
ext_rows = np.array([pidx[p] for p in ext.parent if p in pidx]); ye = ext.pIC50.values.astype(np.float32); NE = len(ext)
scaf = U.scaffold.values; yr_any = np.nanmin(np.where(np.isnan(YR), np.inf, YR), axis=1)
# ---- all-feature inputs for the union (HDAC6 rows from the HDAC6 tables, isoform-only rows from the pool tables; 3 external-set parents have no pool row and are never trained on)
SPEC = "ecfp6c+fcfp4c+ap+tt+maccs+avalon+erg+desc"; DISC = [b for b in SPEC.split("+") if b != "desc"]
FX = dict(np.load(f"{PR}/HDAC6_features_extra.npz")); FPL = dict(np.load(f"{PR}/HDAC6_pool_features.npz")); prow = {p: i for i, p in enumerate(pool.parent)}
def tf(a, b):
    a = a.astype(np.float32)
    if b in ("ecfp6c", "fcfp4c", "ap", "tt", "avalon", "erg"): return np.log1p(a)
    if b == "desc": return np.sign(a) * np.log1p(np.abs(a))
    return a
def union_block(b):
    top, pl = tf(FX[b], b), tf(FPL[b], b); bot = np.zeros((N - NH6, top.shape[1]), np.float32)
    for i, p in enumerate(extra.parent.values):
        if p in prow: bot[i] = pl[prow[p]]
    return np.vstack([top, bot])
Xb = torch.tensor(np.hstack([union_block(b) for b in DISC])).to(dev); Dr = union_block("desc"); Xbe = torch.tensor(np.hstack([tf(FX[b + "_ext"], b) for b in DISC])).to(dev); Dre = tf(FX["desc_ext"], "desc")
NIN = Xb.shape[1] + Dr.shape[1]; print(f"union {N} rows, input dim {NIN}; labels/task {dict(zip(TASKS, (~np.isnan(Y)).sum(0)))}", flush=True)


def set_inputs(rows_tr):
    mu, sd = Dr[rows_tr].mean(0), Dr[rows_tr].std(0); sd[sd == 0] = 1; z = lambda D: torch.tensor(np.clip((D - mu) / sd, -5, 5)).to(dev)
    return torch.cat([Xb, z(Dr)], 1), torch.cat([Xbe, z(Dre)], 1)


class MT(nn.Module):
    def __init__(s, drop, in_drop):
        super().__init__(); d = [NIN, 512, 256, 128]; s.hid = nn.ModuleList([nn.Linear(d[i], d[i + 1]) for i in range(3)]); s.out = nn.Linear(128, NT); s.drop, s.idrop = drop, in_drop
    def forward(s, x):
        x = Fn.dropout(x, s.idrop, s.training)
        for l in s.hid: x = Fn.dropout(Fn.gelu(l(x)), s.drop, s.training)
        return s.out(x)


def train(X, rows_tr, Ym, Wm, cfg, epochs, seed, huber):
    """Wm: (len(rows_tr), NT) entry weights (numpy). Returns model, mu(NT), sd(NT)."""
    torch.manual_seed(seed); np.random.seed(seed); torch.cuda.manual_seed_all(seed)
    Yt = Ym[rows_tr]; mu = np.nanmean(Yt, 0); sd = np.nanstd(Yt, 0); sd[~np.isfinite(sd) | (sd == 0)] = 1.0; mu[~np.isfinite(mu)] = 0.0
    Z = torch.tensor((Yt - mu) / sd, device=dev); M = (~torch.isnan(Z)).float(); Z = torch.nan_to_num(Z); WM = M * torch.tensor(Wm, device=dev, dtype=torch.float32); Xt = X[rows_tr]
    m = MT(cfg["drop"], cfg["in_drop"]).to(dev); opt = torch.optim.AdamW(m.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"]); n = len(rows_tr)
    for ep in range(epochs):
        m.train(); perm = torch.randperm(n, device=dev)
        for i in range(0, n, 128):
            j = perm[i:i + 128]; e = m(Xt[j]) - Z[j]
            l = Fn.huber_loss(e, torch.zeros_like(e), delta=DELTA, reduction="none") if huber else e ** 2
            w = WM[j]; den = w.sum(0); per = (w * l).sum(0) / den.clamp(min=1e-6); loss = per[den > 0].mean(); opt.zero_grad(); loss.backward(); opt.step()
    return m, mu, sd

@torch.no_grad()
def pred(m, A, mu, sd): m.eval(); return m(A).cpu().numpy() * sd + mu


def split_rows(split):   # identical to 31_multitask_82.py
    lab = h6[split].values; tr6 = np.where(lab == "train")[0]; te6 = np.where(lab == "test")[0]; iso_only = np.arange(NH6, N)
    Ym = Y.copy(); drop_rows = set(te6.tolist()) | set(ext_rows.tolist()); keep_iso = np.ones(len(iso_only), bool)
    if split.startswith("scaffold"): keep_iso &= ~np.isin(scaf[iso_only], list(set(scaf[te6])))
    if split.startswith("temporal"):
        cutoff = h6.year.values[tr6].max(); keep_iso &= (yr_any[iso_only] <= cutoff); Ym[(YR > cutoff)] = np.nan
    rows_tr = np.array(sorted((set(tr6.tolist()) | set(iso_only[keep_iso].tolist())) - drop_rows))
    return rows_tr, te6, Ym, dict(n_train_rows=len(rows_tr), n_iso_only_used=int(keep_iso.sum()), n_iso_only_removed=int((~keep_iso).sum()))


def oof_clean(X, rows_tr, Ym, cfg, ne, split, rounds=2):
    folds = list(KFold(3, shuffle=True, random_state=0).split(rows_tr)) if split.startswith("random") else list(GroupKFold(3).split(rows_tr, groups=scaf[rows_tr]))
    W = np.ones((len(rows_tr), NT), np.float32); info = []
    for r in range(rounds):
        oof = np.full((len(rows_tr), NT), np.nan, np.float32)
        for k, (a, b) in enumerate(folds):
            m, mu, sd = train(X, rows_tr[a], Ym, W[a], cfg, ne, 700 + 10 * r + k, True); oof[b] = pred(m, X[rows_tr[b]], mu, sd)
        Wn = np.ones_like(W); stat = {}
        for t, nme in enumerate(TASKS):
            ok = ~np.isnan(Ym[rows_tr, t]) & ~np.isnan(oof[:, t])
            if ok.sum() < 20: continue
            res = Ym[rows_tr, t][ok] - oof[ok, t]; s = 1.4826 * np.median(np.abs(res - np.median(res)))
            Wn[ok, t] = np.clip((2 * s / np.maximum(np.abs(res), 1e-6)) ** 2, 0.05, 1.0); stat[nme] = dict(sigma=round(float(s), 3), frac_down=round(float((Wn[ok, t] < 1).mean()), 3), oofR2=round(float(r2_score(Ym[rows_tr, t][ok], oof[ok, t])), 3))
        W = Wn; info.append(dict(round=r + 1, tasks=stat))
    return W, info


def metr(a, b):
    return dict(R2=r2_score(a, b), MAE=mean_absolute_error(a, b), RMSE=mean_squared_error(a, b) ** .5, Pearson=pearsonr(a, b)[0] if len(a) > 2 and np.std(b) > 0 else np.nan, Spearman=spearmanr(a, b)[0] if len(a) > 2 and np.std(b) > 0 else np.nan)


def run(split):
    s0 = int(split.split("_s")[1]) if "_s" in split else 0; rows_tr, te6, Ym, stat = split_rows(split); cfg = json.loads(cfgs.loc[split, "chosen"]); ne = int(cfgs.loc[split, "epochs"])
    X, XE = set_inputs(rows_tr); out, preds = [], []; stat.update(cfg=json.dumps(cfg), epochs=ne)
    def evaluate(variant, W, huber, note=""):
        Pt, Pe = [], []
        for k in range(NMEM):
            m, mu, sd = train(X, rows_tr, Ym, W, cfg, ne, 1000 * s0 + k, huber); Pt.append(pred(m, X[te6], mu, sd)); Pe.append(pred(m, XE, mu, sd))
        for sub, arr, rr in (("test", np.array(Pt), te6), ("ext", np.array(Pe), None)):
            pe = arr.mean(0); pst = arr.std(0)
            for t, nme in enumerate(TASKS):
                yt = Y[rr, t] if sub == "test" else (ye if t == 0 else np.full(NE, np.nan, np.float32)); ok = ~np.isnan(yt)
                if ok.sum() >= 5:
                    r = metr(yt[ok], pe[ok, t]); r.update(split=split, variant=variant, subset=sub, task=nme, n=int(ok.sum()), note=note, **stat); out.append(r)
                preds.append(pd.DataFrame(dict(split=split, variant=variant, subset=sub, idx=(rr if sub == "test" else np.arange(NE)), task=nme, y_true=yt, y_pred=pe[:, t], y_std=pst[:, t])))
    evaluate("MT_MSE", np.ones((len(rows_tr), NT), np.float32), False)
    W, info = oof_clean(X, rows_tr, Ym, cfg, ne, split); evaluate("MT_V3", W, True, note=json.dumps(info))
    return out, preds


if __name__ == "__main__":
    splits = os.environ.get("SPLITS", ",".join([f"random82_s{s}" for s in range(5)] + [f"scaffold82_s{s}" for s in range(5)] + ["temporal82"])).split(","); tag = os.environ.get("TAG", "")
    R, PRD = [], []
    for sp in splits:
        t0 = time.time(); r, p = run(sp); R += r; PRD += p
        g = lambda v, sub, task: [x for x in r if x["variant"] == v and x["subset"] == sub and x["task"] == task][0]
        iso_line = {k: (round(g("MT_MSE", "test", k)["R2"], 2), round(g("MT_V3", "test", k)["R2"], 2)) for k in TASKS[1:]}
        print(f"{sp} {time.time()-t0:.0f}s | HDAC6 test R2 MSE={g('MT_MSE','test','HDAC6')['R2']:.3f} V3={g('MT_V3','test','HDAC6')['R2']:.3f} | HDAC6 ext R2 MSE={g('MT_MSE','ext','HDAC6')['R2']:.3f} V3={g('MT_V3','ext','HDAC6')['R2']:.3f} "
              f"| isoform test R2 (MSE,V3) {iso_line}", flush=True)
        pd.DataFrame(R).to_csv(f"{P}/results/metrics_mtclean{tag}.csv", index=False)
    pd.concat(PRD).to_csv(f"{P}/results/predictions_mtclean{tag}.csv.gz", index=False); print("done")
