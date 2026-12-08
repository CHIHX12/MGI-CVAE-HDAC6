"""TWO-STAGE variant (B3) of 113: stage 1 estimates assay offsets by ridge regression with FREE parent effects (parent + assay dummies, training parents only, prior ratio 10), stage 2 trains the usual MLP on the offset-corrected parent labels (mean of y_record - b_assay).  B0 = curated labels (reference).
Original docstring of 113: Assay-bias model: y_record = f(ECFP6-count(x_parent)) + b_assay + noise, b_assay ~ N(0, tau^2) (ridge penalty gamma = sigma^2/tau^2 on the sum over assays).  Trained on the RECORD-level training table
(parents of the training split only; test parents never seen, including their assays' records for those parents); predictions use f only (b = 0).  Evaluated against the curated median label exactly like the earlier models.
Variants (identical network, optimiser, inner validation for epoch/gamma selection; 3 seeds; 5 random + 5 scaffold splits):
  B0 curated one row per parent (reference)   B1 records, parent-weight 1/n_records, no offsets   B2 records + assay offsets (gamma in {1,4,16} chosen on inner validation)
Inner validation = 10 % of the TRAINING parents (curated label, f only); test and external never used for any choice."""
import os, time, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from sklearn.metrics import r2_score, mean_absolute_error
RDLogger.DisableLog("rdApp.*"); torch.set_num_threads(3); P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); dev = torch.device("cuda")
df = pd.read_csv(f"{P}/data/processed/HDAC6_clean_with_splits82.csv"); ext = pd.read_csv(f"{P}/data/processed/HDAC6_external_with_scaffold.csv"); rec = pd.read_csv(f"{P}/data/processed/HDAC6_records.csv")
gen = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048)
def fp(smiles): return torch.tensor(np.array([np.log1p(gen.GetCountFingerprintAsNumPy(Chem.MolFromSmiles(s)).astype(np.float32)) for s in smiles])).to(dev)
X, XE = fp(df.smiles), fp(ext.smiles); y = df.pIC50.values.astype(np.float32); ye = ext.pIC50.values.astype(np.float32); pidx = {p: i for i, p in enumerate(df.parent)}
rec["pi"] = rec.parent.map(pidx); rec["ai"] = pd.factorize(rec.assay)[0]; NA = rec.ai.max() + 1; nrec = rec.groupby("pi").size()
class Net(nn.Module):
    def __init__(s, drop=0.2, idrop=0.2):
        super().__init__(); d = [2048, 512, 256, 128]; s.hid = nn.ModuleList([nn.Linear(d[i], d[i + 1]) for i in range(3)]); s.out = nn.Linear(128, 1); s.drop, s.idrop = drop, idrop; s.b = nn.Parameter(torch.zeros(NA))
    def f(s, x):
        x = Fn.dropout(x, s.idrop, s.training)
        for l in s.hid: x = Fn.dropout(Fn.gelu(l(x)), s.drop, s.training)
        return s.out(x).squeeze(-1)
@torch.no_grad()
def pred(m, A, mu, sd): m.eval(); return m.f(A).cpu().numpy() * sd + mu
def fit(variant, gamma, tr_par, va_par, seed, max_ep=150):
    torch.manual_seed(seed); np.random.seed(seed)
    if variant == "B0": pi_ = tr_par; ai_ = np.zeros(len(tr_par), int); yy = y[tr_par]; w = np.ones(len(tr_par))
    else:
        r = rec[rec.pi.isin(set(tr_par.tolist()))]; pi_ = r.pi.values; ai_ = r.ai.values; yy = r.pIC50.values.astype(np.float32); w = 1.0 / nrec.loc[pi_].values
    mu, sd = float(y[tr_par].mean()), float(y[tr_par].std()); Xt = X[pi_]; yt = torch.tensor((yy - mu) / sd, device=dev).float(); at = torch.tensor(ai_, device=dev); wt = torch.tensor(w / w.mean(), device=dev).float()
    m = Net().to(dev); opt = torch.optim.AdamW([{"params": [p for n, p in m.named_parameters() if n != "b"], "weight_decay": 0.3}, {"params": [m.b], "weight_decay": 0.0}], lr=5e-4); best = (1e9, None, 0); N = len(pi_)
    for ep in range(1, max_ep + 1):
        m.train(); perm = torch.randperm(N, device=dev)
        for i in range(0, N, 128):
            j = perm[i:i + 128]; o = m.f(Xt[j]); 
            if variant == "B2": o = o + m.b[at[j]]
            loss = (wt[j] * (o - yt[j]) ** 2).mean()
            if variant == "B2": loss = loss + gamma / N * (m.b ** 2).sum()
            opt.zero_grad(); loss.backward(); opt.step()
        rv = float(np.sqrt(np.mean((pred(m, X[va_par], mu, sd) - y[va_par]) ** 2)))
        if rv < best[0]: best = (rv, {k: v.clone() for k, v in m.state_dict().items()}, ep)
    m.load_state_dict(best[1]); return m, mu, sd, best
import scipy.sparse as ssp
from sklearn.linear_model import Ridge
def corrected_labels(tr_par, lam=10.0):
    r = rec[rec.pi.isin(set(tr_par.tolist()))].reset_index(drop=True); b_all = np.zeros(NA)
    mpar = r[r.groupby("pi").assay.transform("nunique") >= 2]                                    # offsets are only identified by parents measured in >= 2 assays; all other assays keep b = 0
    pi_ = pd.factorize(mpar.pi)[0]; ua = np.unique(mpar.ai.values); amap = {a: i for i, a in enumerate(ua)}; aj = np.array([amap[a] for a in mpar.ai.values])
    Pm = ssp.csr_matrix((np.ones(len(mpar)), (np.arange(len(mpar)), pi_))); Am = ssp.csr_matrix((np.ones(len(mpar)), (np.arange(len(mpar)), aj))) * (1 / np.sqrt(lam))
    m = Ridge(alpha=0.01).fit(ssp.hstack([Pm, Am]).tocsr(), mpar.pIC50.values); b_all[ua] = m.coef_[pi_.max() + 1:] / np.sqrt(lam)
    r["yc"] = r.pIC50.values - b_all[r.ai.values]; yc = r.groupby("pi").yc.mean(); return yc, float(b_all[ua].std()), int((np.abs(b_all) > 0.05).sum()), len(ua)
rows = []; t0 = time.time()
for sp in [f"{k}82_s{s}" for k in ("random", "scaffold") for s in range(5)]:
    lab = df[sp].values; te = np.where(lab == "test")[0]; trall = np.where(lab == "train")[0]
    for seed in range(3):
        rng = np.random.RandomState(100 * seed + int(sp[-1])); perm = rng.permutation(trall); nv = int(0.1 * len(trall)); va, tr = perm[:nv], perm[nv:]
        yc, bsd, nbig, nb = corrected_labels(tr)
        for variant in ("B0", "B3"):
            y_save = y.copy()
            if variant == "B3": y[yc.index.values] = yc.values.astype(np.float32)             # corrected labels for training parents only (validation uses the curated labels)
            if variant == "B3": yv = y_save[va]
            ytr_backup = y[va].copy(); y[va] = y_save[va]
            m, mu, sd, best = fit("B0", 0, tr, va, seed)
            pt = pred(m, X[te], mu, sd); pe = pred(m, XE, mu, sd); y[:] = y_save
            rows.append(dict(split=sp, seed=seed, variant=variant, epoch=best[2], val_rmse=best[0], R2=r2_score(y[te], pt), MAE=mean_absolute_error(y[te], pt), ext_R2=r2_score(ye, pe), ext_MAE=mean_absolute_error(ye, pe), offset_sd=bsd if variant == "B3" else np.nan, n_offsets_gt_0p05=nbig if variant == "B3" else np.nan, n_assays_fit=nb if variant == "B3" else np.nan))
    print(sp, f"{time.time()-t0:.0f}s", {r["variant"]: round(r["R2"], 3) for r in rows[-2:]}, flush=True); pd.DataFrame(rows).to_csv(f"{P}/results/metrics_assay_offsets_2stage.csv", index=False)
