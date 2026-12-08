"""Multi-task ECFP-MLP over HDAC6 + HDAC1/2/3/8/10 pIC50 (8:2 HDAC6 splits, no validation set, CV-tuned, Ens5).

Tasks (outputs): HDAC6, HDAC1, HDAC2, HDAC3, HDAC8, HDAC10; masked MSE on per-task z-scored pIC50 (each task's loss is the mean over its labelled
entries in the batch; tasks absent from a batch are skipped).  Features: ECFP6 count (2048, log1p).  Network: 3 hidden GELU layers 512-256-128 + 6 outputs.

LEAKAGE CONTROLS (important for multi-task):
  * every HDAC6 TEST compound is removed from training completely (all of its labels, incl. HDAC1/2/3/8/10) -> its isoform labels are held out too
  * scaffold splits: isoform-only compounds sharing a Murcko scaffold with any test compound are removed from training
  * temporal split: isoform-only compounds AND isoform labels whose first publication year is after the last training year of HDAC6 are removed
  * external (BindingDB) HDAC6 compounds are removed from training
  * hyper-parameters + stopping epoch: 3-fold CV INSIDE the training rows (random -> KFold, scaffold/temporal -> GroupKFold by scaffold); metric = RMSE on
    held-out HDAC6 labels; validation rows are fully masked (all tasks) during CV training
Evaluation: HDAC6 on the same test/external compounds as the single-task models; isoform tasks on the test compounds that carry a measured isoform value.
Usage: python 31_multitask_82.py [ecfp6_cnt]       (env SPLITS=... to restrict)
"""
import os, sys, time, json, itertools, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.model_selection import KFold, GroupKFold
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from scipy.stats import pearsonr, spearmanr
RDLogger.DisableLog("rdApp.*"); torch.set_num_threads(3)
VAR = sys.argv[1] if len(sys.argv) > 1 else "ecfp6_cnt"; diam, kind = VAR.replace("ecfp", "").split("_")
TASKS = ["HDAC6", "HDAC1", "HDAC2", "HDAC3", "HDAC8", "HDAC10"]; NT = len(TASKS)
EPOCHS, BS, NMEM, EVAL_EVERY = 300, 128, 5, 10
GRID = [dict(lr=1e-3, wd=0.3, drop=0.1, in_drop=0.2), dict(lr=1e-3, wd=1.0, drop=0.1, in_drop=0.2), dict(lr=1e-3, wd=0.3, drop=0.2, in_drop=0.4), dict(lr=5e-4, wd=0.3, drop=0.2, in_drop=0.2)]
P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); dev = torch.device("cuda"); PR = f"{P}/data/processed"
h6 = pd.read_csv(f"{PR}/HDAC6_clean_with_splits82.csv"); ext = pd.read_csv(f"{PR}/HDAC6_external_with_scaffold.csv")
iso = {n: pd.read_csv(f"{PR}/{n}_clean.csv") for n in TASKS[1:]}
# ---------------- union table: HDAC6 rows first (same index as in the split file), then isoform-only compounds
rows = h6[["parent", "smiles", "year", "scaffold"]].copy(); rows["scaffold"] = rows.scaffold.fillna("")
extra = pd.concat([d[["parent", "smiles", "year"]] for d in iso.values()]).drop_duplicates("parent"); extra = extra[~extra.parent.isin(set(h6.parent))].copy()
extra["scaffold"] = [MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(s), includeChirality=False) for s in extra.smiles]
U = pd.concat([rows, extra], ignore_index=True); NH6, N = len(h6), len(U); pidx = {p: i for i, p in enumerate(U.parent)}
Y = np.full((N, NT), np.nan, np.float32); YR = np.full((N, NT), np.nan, np.float32)
Y[:NH6, 0] = h6.pIC50.values; YR[:NH6, 0] = h6.year.values
for t, n in enumerate(TASKS[1:], 1):
    for p, v, yr in zip(iso[n].parent, iso[n].pIC50, iso[n].year): Y[pidx[p], t] = v; YR[pidx[p], t] = yr
ext_rows = np.array([pidx[p] for p in ext.parent if p in pidx]); ye = ext.pIC50.values.astype(np.float32); NE = len(ext)
gen = rdFingerprintGenerator.GetMorganGenerator(radius=int(diam) // 2, fpSize=2048)
def fp(smiles):
    o = []
    for s in smiles:
        v = gen.GetCountFingerprintAsNumPy(Chem.MolFromSmiles(s)).astype(np.float32); o.append(np.log1p(v) if kind == "cnt" else (v > 0).astype(np.float32))
    return torch.tensor(np.array(o)).to(dev)
X, XE = fp(U.smiles), fp(ext.smiles); scaf = U.scaffold.values; yr_any = np.nanmin(np.where(np.isnan(YR), np.inf, YR), axis=1)
print(f"union compounds {N} (HDAC6 {NH6}, isoform-only {N-NH6}); labels per task: {dict(zip(TASKS, (~np.isnan(Y)).sum(0)))}", flush=True)


class MT(nn.Module):
    def __init__(s, drop, in_drop, nin=2048):
        super().__init__(); d = [nin, 512, 256, 128]; s.hid = nn.ModuleList([nn.Linear(d[i], d[i + 1]) for i in range(3)]); s.out = nn.Linear(128, NT); s.drop, s.idrop = drop, in_drop
    def forward(s, x):
        x = Fn.dropout(x, s.idrop, s.training)
        for l in s.hid: x = Fn.dropout(Fn.gelu(l(x)), s.drop, s.training)
        return s.out(x)

def metrics(a, b):
    return dict(R2=r2_score(a, b), MAE=mean_absolute_error(a, b), RMSE=mean_squared_error(a, b) ** .5,
                Pearson=pearsonr(a, b)[0] if len(a) > 2 and np.std(b) > 0 else np.nan, Spearman=spearmanr(a, b)[0] if len(a) > 2 and np.std(b) > 0 else np.nan)

def fit(rows_tr, Ymask, cfg, seed, n_epochs, val_rows=None):
    """Ymask: (N,NT) labels with unusable entries already NaN.  Returns (curve of HDAC6 val RMSE) or (model, mu, sd)."""
    torch.manual_seed(seed); np.random.seed(seed); torch.cuda.manual_seed_all(seed)
    Yt = Ymask[rows_tr]; mu = np.nanmean(Yt, 0); sd = np.nanstd(Yt, 0); sd[~np.isfinite(sd) | (sd == 0)] = 1.0; mu[~np.isfinite(mu)] = 0.0
    Z = torch.tensor((Yt - mu) / sd, device=dev); M = ~torch.isnan(Z); Z = torch.nan_to_num(Z); Mf = M.float(); Xt = X[rows_tr]
    m = MT(cfg["drop"], cfg["in_drop"]).to(dev); opt = torch.optim.AdamW(m.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"]); curve = []
    if val_rows is not None: vr = val_rows[~np.isnan(Y[val_rows, 0])]; yv = Y[vr, 0]
    for ep in range(1, n_epochs + 1):
        m.train(); perm = torch.randperm(len(rows_tr), device=dev)
        for i in range(0, len(rows_tr), BS):
            j = perm[i:i + BS]; pred = m(Xt[j]); se = ((pred - Z[j]) ** 2) * Mf[j]; cnt = Mf[j].sum(0)
            per = se.sum(0) / cnt.clamp(min=1); loss = per[cnt > 0].mean(); opt.zero_grad(); loss.backward(); opt.step()
        if val_rows is not None and ep % EVAL_EVERY == 0:
            m.eval()
            with torch.no_grad(): pv = m(X[vr]).cpu().numpy()[:, 0] * sd[0] + mu[0]
            curve.append(mean_squared_error(yv, pv) ** .5)
    return curve if val_rows is not None else (m, mu, sd)

@torch.no_grad()
def predict(m, A, mu, sd): m.eval(); return m(A).cpu().numpy() * sd + mu


def split_rows(split):
    lab = h6[split].values; tr6 = np.where(lab == "train")[0]; te6 = np.where(lab == "test")[0]; iso_only = np.arange(NH6, N)
    Ym = Y.copy(); drop_rows = set(te6.tolist()) | set(ext_rows.tolist())
    keep_iso = np.ones(len(iso_only), bool)
    if split.startswith("scaffold"): keep_iso &= ~np.isin(scaf[iso_only], list(set(scaf[te6])))
    if split.startswith("temporal"):
        cutoff = h6.year.values[tr6].max(); keep_iso &= (yr_any[iso_only] <= cutoff); Ym[(YR > cutoff)] = np.nan   # only labels published up to the cutoff
    rows_tr = np.array(sorted((set(tr6.tolist()) | set(iso_only[keep_iso].tolist())) - drop_rows))
    stat = dict(n_train_rows=len(rows_tr), n_HDAC6_train=len(tr6), n_iso_only_used=int(keep_iso.sum()), n_iso_only_removed=int((~keep_iso).sum()))
    return rows_tr, te6, Ym, stat


def choose(rows_tr, Ym, split):
    folds = list(KFold(3, shuffle=True, random_state=0).split(rows_tr)) if split.startswith("random") else list(GroupKFold(3).split(rows_tr, groups=scaf[rows_tr]))
    best = (1e9, None, None); tbl = []
    for ci, cfg in enumerate(GRID):
        curves = np.array([fit(rows_tr[a], Ym, cfg, 7 + k, EPOCHS, rows_tr[b]) for k, (a, b) in enumerate(folds)]); mean = curves.mean(0); k = int(np.argmin(mean))
        tbl.append(dict(cfg=ci, **cfg, best_epoch=(k + 1) * EVAL_EVERY, cv_rmse_HDAC6=float(mean[k])))
        if mean[k] < best[0]: best = (float(mean[k]), cfg, (k + 1) * EVAL_EVERY)
    return best, tbl


def run(split):
    s0 = int(split.split("_s")[1]) if "_s" in split else 0
    rows_tr, te6, Ym, stat = split_rows(split); (cvr, cfg, ne), tbl = choose(rows_tr, Ym, split)
    Pt = {"test": [], "ext": []}; Pe = []
    for k in range(NMEM):
        m, mu, sd = fit(rows_tr, Ym, cfg, 1000 * s0 + k, ne)
        Pt["test"].append(predict(m, X[te6], mu, sd)); Pt["ext"].append(predict(m, XE, mu, sd))
    out, preds = [], []
    for sub, rr in (("test", te6), ("ext", None)):
        arr = np.array(Pt[sub]); pe = arr.mean(0); pstd = arr.std(0)
        for t, n in enumerate(TASKS):
            if sub == "test": yt = Y[rr, t]
            else: yt = ye if t == 0 else np.full(NE, np.nan, np.float32)
            ok = ~np.isnan(yt)
            if ok.sum() >= 5:
                r = metrics(yt[ok], pe[ok, t]); r.update(split=split, subset=sub, task=n, n=int(ok.sum()), model="Ens5", chosen=json.dumps(cfg), epochs=ne, cv_rmse_HDAC6=cvr, **stat)
                rm = np.mean([metrics(yt[ok], arr[k][ok, t])["R2"] for k in range(NMEM)]); r["R2_single_mean"] = rm; out.append(r)
            preds.append(pd.DataFrame(dict(split=split, subset=sub, idx=(rr if sub == "test" else np.arange(NE)), task=n, y_true=yt, y_pred=pe[:, t], y_std=pstd[:, t])))
    return out, preds, tbl, (cfg, ne, stat)


if __name__ == "__main__":
    splits = os.environ.get("SPLITS", ",".join([f"random82_s{s}" for s in range(5)] + [f"scaffold82_s{s}" for s in range(5)] + ["temporal82"])).split(","); tag = os.environ.get("TAG", "")
    R, PRD, TB = [], [], []
    for sp in splits:
        t0 = time.time(); r, p, tbl, (cfg, ne, stat) = run(sp); R += r; PRD += p; TB += [dict(split=sp, **x) for x in tbl]
        g = lambda sub, task: [x for x in r if x["subset"] == sub and x["task"] == task]
        h = g("test", "HDAC6")[0]; e = g("ext", "HDAC6")
        iso_s = {x["task"]: round(x["R2"], 2) for x in r if x["subset"] == "test" and x["task"] != "HDAC6"}
        print(f"MT-{VAR} {sp} {time.time()-t0:.0f}s | train rows {stat['n_train_rows']} (iso-only used {stat['n_iso_only_used']}, removed {stat['n_iso_only_removed']}) | chosen {json.dumps(cfg)} ep={ne} "
              f"| HDAC6 test R2={h['R2']:.3f} MAE={h['MAE']:.3f} RMSE={h['RMSE']:.3f} | ext R2={e[0]['R2']:.3f} | isoform test R2 {iso_s}", flush=True)
        pd.DataFrame(R).to_csv(f"{P}/results/metrics_mt{tag}_{VAR}.csv", index=False)
    pd.concat(PRD).to_csv(f"{P}/results/predictions_mt{tag}_{VAR}.csv.gz", index=False); pd.DataFrame(TB).to_csv(f"{P}/results/cv_table_mt{tag}_{VAR}.csv", index=False); print("done")
