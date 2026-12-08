"""DrugBAN-style model over the WHOLE zinc-HDAC family (HDAC1-11, ChEMBL IC50 -> pIC50).
 Protein : full UniProt sequence -> embedding -> BiLSTM (per-residue features)
 Ligand  : molecular graph (RDKit atom features, dense GCN x3, per-atom features)
 Fusion  : low-rank Bilinear Attention Network (BAN, G=2 glimpses, rank 64) over all atom x residue pairs
 Head    : MLP -> pIC50 (one global z-score; the protein only enters through its sequence)
Training pairs = every (compound, HDAC) measurement of the 11 proteins, EXCLUDING all labels of the HDAC6 test compounds (same leakage controls as 31_multitask_82: scaffold split also drops
extra compounds sharing a scaffold with a test compound; external-set parents removed).  8 % of training compounds form an inner validation set (best-epoch selection, TRAINING part only).
Evaluation: HDAC6 test pairs (R2/MAE), external BindingDB set, and cross-protein ranking on test compounds with >=2 measured proteins.
Usage: SPLITS=random82_s0,... EPOCHS=60 python 105_ban_bilstm.py"""
import os, json, time, itertools, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from sklearn.metrics import r2_score, mean_absolute_error, roc_auc_score
from scipy.stats import kendalltau, pearsonr
RDLogger.DisableLog("rdApp.*"); torch.set_num_threads(3); P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); PR = f"{P}/data/processed"; dev = torch.device("cuda")
EPOCHS = int(os.environ.get("EPOCHS", "60")); BS = 128; NA = 100
PROT = ["HDAC1", "HDAC2", "HDAC3", "HDAC4", "HDAC5", "HDAC6", "HDAC7", "HDAC8", "HDAC9", "HDAC10", "HDAC11"]; NP = len(PROT); P6 = PROT.index("HDAC6")
seqs = json.load(open(f"{PR}/HDAC_family_sequences.json")); AA = "ACDEFGHIKLMNPQRSTVWY"; aidx = {a: i + 1 for i, a in enumerate(AA)}
tok = [torch.tensor([aidx.get(a, 21) for a in seqs[p]["sequence"]]) for p in PROT]; plen = torch.tensor([len(t) for t in tok]); L = int(plen.max())
PTOK = torch.zeros(NP, L, dtype=torch.long)
for i, t in enumerate(tok): PTOK[i, :len(t)] = t
PTOK, plen = PTOK.to(dev), plen
# ---------------- data
h6 = pd.read_csv(f"{PR}/HDAC6_clean_with_splits82.csv"); ext = pd.read_csv(f"{PR}/HDAC6_external_with_scaffold.csv"); other = {p: pd.read_csv(f"{PR}/{p}_clean.csv") for p in PROT if p != "HDAC6"}
rows = h6[["parent", "smiles", "scaffold"]].copy(); rows["scaffold"] = rows.scaffold.fillna("")
extra = pd.concat([d[["parent", "smiles"]] for d in other.values()]).drop_duplicates("parent"); extra = extra[~extra.parent.isin(set(h6.parent))].copy()
extra["scaffold"] = [MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(s), includeChirality=False) for s in extra.smiles]
U = pd.concat([rows, extra], ignore_index=True); NH6, N = len(h6), len(U); pidx = {p: i for i, p in enumerate(U.parent)}
Y = np.full((N, NP), np.nan, np.float32); Y[:NH6, P6] = h6.pIC50.values
for p, d in other.items():
    for par, v in zip(d.parent, d.pIC50): Y[pidx[par], PROT.index(p)] = v
ELEM = ["C", "N", "O", "S", "F", "Cl", "Br", "I", "P", "B", "Si", "Se", "Zn"]
def graph(smi):
    m = Chem.MolFromSmiles(smi); n = m.GetNumAtoms()
    if n > NA: return None
    f = np.zeros((NA, 38), np.float32); a = np.zeros((NA, NA), np.bool_)
    for at in m.GetAtoms():
        i = at.GetIdx(); s = at.GetSymbol(); f[i, ELEM.index(s) if s in ELEM else len(ELEM)] = 1; f[i, 14 + min(at.GetDegree(), 5)] = 1; f[i, 20 + min(at.GetTotalNumHs(), 4)] = 1
        f[i, 25 + {-1: 0, 0: 1, 1: 2}.get(at.GetFormalCharge(), 1)] = 1; f[i, 28 + [Chem.HybridizationType.SP, Chem.HybridizationType.SP2, Chem.HybridizationType.SP3].index(at.GetHybridization()) if at.GetHybridization() in (Chem.HybridizationType.SP, Chem.HybridizationType.SP2, Chem.HybridizationType.SP3) else 31] = 1
        f[i, 32] = at.GetIsAromatic(); f[i, 33] = at.IsInRing()
    for b in m.GetBonds(): i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx(); a[i, j] = a[j, i] = True
    return f, a, n
def build(smiles):
    G = [graph(s) for s in smiles]; ok = np.array([g is not None for g in G]); F = np.zeros((len(G), NA, 38), np.float16); A = np.zeros((len(G), NA, NA), np.bool_); n = np.zeros(len(G), np.int16)
    for i, g in enumerate(G):
        if g is not None: F[i], A[i], n[i] = g[0].astype(np.float16), g[1], g[2]
    return torch.tensor(F).to(dev), torch.tensor(A).to(dev), torch.tensor(n).to(dev), ok
t0 = time.time(); FU, AU, nU, okU = build(U.smiles.values); FE, AE, nE, okE = build(ext.smiles.values); print(f"graphs built {time.time()-t0:.0f}s; compounds {N}, >100 atoms: {int((~okU).sum())}; labelled pairs {int((~np.isnan(Y)).sum())}", flush=True)
# ---------------- model
class GCN(nn.Module):
    def __init__(s, d=128):
        super().__init__(); s.l = nn.ModuleList([nn.Linear(38, d), nn.Linear(d, d), nn.Linear(d, d)])
    def forward(s, f, a, n):
        I = torch.eye(NA, device=a.device)[None]; A = a.float() + I; A = A / A.sum(-1, keepdim=True); h = f.float()
        for l in s.l: h = Fn.relu(A @ l(h))
        mask = torch.arange(NA, device=a.device)[None] < n[:, None]; return h * mask[..., None], mask
class Net(nn.Module):
    def __init__(s, d=128, r=64, G=2):
        super().__init__(); s.emb = nn.Embedding(22, 64, padding_idx=0); s.lstm = nn.LSTM(64, 64, batch_first=True, bidirectional=True); s.gcn = GCN(d)
        s.U = nn.Linear(d, r); s.V = nn.Linear(128, r); s.p = nn.Parameter(torch.randn(G, r) * 0.1); s.bn = nn.BatchNorm1d(G * r)
        s.mlp = nn.Sequential(nn.Linear(G * r, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 1))
    def protein(s):
        out, _ = s.lstm(pack_padded_sequence(s.emb(PTOK), plen, batch_first=True, enforce_sorted=False)); out, _ = pad_packed_sequence(out, batch_first=True, total_length=L); return out   # (NP, L, 128)
    def forward(s, f, a, n, prot_idx, PS=None):
        PS = s.protein() if PS is None else PS; hl, ml = s.gcn(f, a, n); ps = PS[prot_idx]; mp = torch.arange(L, device=f.device)[None] < plen.to(f.device)[prot_idx][:, None]
        Lp, Pp = Fn.relu(s.U(hl)), Fn.relu(s.V(ps)); att = torch.einsum("bir,gr,bjr->bgij", Lp, s.p, Pp)
        msk = (ml[:, None, :, None] & mp[:, None, None, :]); att = att.masked_fill(~msk, -1e9); B, G = att.shape[:2]; att = torch.softmax(att.view(B, G, -1), -1).view_as(att)
        T = torch.einsum("bgij,bjr->bgir", att, Pp); fused = (T * Lp[:, None]).sum(2).reshape(B, -1); return s.mlp(s.bn(fused)).squeeze(-1)
def predict_pairs(m, F_, A_, n_, ci, pi, bs=256):
    m.eval(); out = []
    with torch.no_grad():
        PS = m.protein()
        for k in range(0, len(ci), bs): c = torch.tensor(ci[k:k + bs], device=dev); out.append(m(F_[c], A_[c], n_[c], torch.tensor(pi[k:k + bs], device=dev), PS).float().cpu().numpy())
    return np.concatenate(out)
def cross(Yte, Pt):
    taus = [kendalltau(Yte[i][~np.isnan(Yte[i])], Pt[i][~np.isnan(Yte[i])])[0] for i in range(len(Yte)) if (~np.isnan(Yte[i])).sum() >= 3]; ok_n = ok_k = 0
    for a, b in itertools.combinations(range(NP), 2):
        ok = ~np.isnan(Yte[:, a]) & ~np.isnan(Yte[:, b]); d = Yte[ok, a] - Yte[ok, b]; big = np.abs(d) >= 0.5; ok_n += big.sum(); ok_k += (np.sign(d[big]) == np.sign((Pt[ok, a] - Pt[ok, b])[big])).sum()
    sel = []
    for t in range(NP):
        if t == P6: continue
        ok = ~np.isnan(Yte[:, P6]) & ~np.isnan(Yte[:, t])
        if ok.sum() > 20: dt = Yte[ok, P6] - Yte[ok, t]; dp = Pt[ok, P6] - Pt[ok, t]; sel.append(pearsonr(dt, dp)[0])
    return float(np.nanmean(taus)), ok_k / max(ok_n, 1), float(np.mean(sel))
# ---------------- run
res = []
for sp in os.environ.get("SPLITS", "random82_s0").split(","):
    t0 = time.time(); lab = h6[sp].values; te6 = np.where(lab == "test")[0]; tr6 = np.where(lab == "train")[0]; scaf = U.scaffold.values; extra_idx = np.arange(NH6, N); keep = np.ones(len(extra_idx), bool)
    if sp.startswith("scaffold"): keep &= ~np.isin(scaf[extra_idx], list(set(scaf[te6])))
    drop = set(te6.tolist()) | set(pidx[p] for p in ext.parent if p in pidx); cmp_tr = np.array(sorted((set(tr6.tolist()) | set(extra_idx[keep].tolist())) - drop)); cmp_tr = cmp_tr[okU[cmp_tr]]
    rng = np.random.RandomState(int(sp[-1])); perm = rng.permutation(len(cmp_tr)); nv = int(.08 * len(cmp_tr)); cv, ct = cmp_tr[perm[:nv]], cmp_tr[perm[nv:]]
    def pairs(cs): ci, pi = np.where(~np.isnan(Y[cs])); return cs[ci], pi, Y[cs[ci], pi]
    ci_t, pi_t, y_t = pairs(ct); ci_v, pi_v, y_v = pairs(cv); mu, sd = y_t.mean(), y_t.std(); torch.manual_seed(int(sp[-1])); m = Net().to(dev); opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-2)
    best = (1e9, None, 0); yt_z = torch.tensor((y_t - mu) / sd, device=dev).float()
    for ep in range(1, EPOCHS + 1):
        m.train(); perm = np.random.permutation(len(ci_t))
        for k in range(0, len(perm), BS):
            j = perm[k:k + BS]; c = torch.tensor(ci_t[j], device=dev); loss = Fn.mse_loss(m(FU[c], AU[c], nU[c], torch.tensor(pi_t[j], device=dev)), yt_z[j]); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 5.0); opt.step()
        pv = predict_pairs(m, FU, AU, nU, ci_v, pi_v) * sd + mu; rv = float(np.sqrt(np.mean((pv - y_v) ** 2)))
        if rv < best[0]: best = (rv, {k: v.clone() for k, v in m.state_dict().items()}, ep)
        if ep % 5 == 0: print(f"  {sp} ep {ep} val RMSE {rv:.3f} (best {best[0]:.3f} @ {best[2]}) {time.time()-t0:.0f}s", flush=True)
    m.load_state_dict(best[1]); te_ok = te6[okU[te6]]
    Pt = np.stack([predict_pairs(m, FU, AU, nU, te_ok, np.full(len(te_ok), p)) * sd + mu for p in range(NP)], 1); Yte = Y[te_ok]; ok6 = ~np.isnan(Yte[:, P6]); y6 = Yte[ok6, P6]; p6 = Pt[ok6, P6]
    e_ok = np.where(okE)[0]; pe = predict_pairs(m, FE, AE, nE, e_ok, np.full(len(e_ok), P6)) * sd + mu; ye = ext.pIC50.values[e_ok]
    tau, acc, selp = cross(Yte, Pt); auc = roc_auc_score(np.where(y6 >= 7, 1, np.where(y6 <= 5, 0, -1))[(y6 >= 7) | (y6 <= 5)] , p6[(y6 >= 7) | (y6 <= 5)])
    r = dict(split=sp, best_epoch=best[2], n_train_pairs=len(y_t), n_test=len(y6), R2=r2_score(y6, p6), MAE=mean_absolute_error(y6, p6), AUC_100nM_vs_10uM=auc, ext_R2=r2_score(ye, pe), ext_MAE=mean_absolute_error(ye, pe), kendall_tau=tau, pair_order_acc=acc, sel_pearson=selp, secs=time.time() - t0); res.append(r)
    print("RESULT", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True); pd.DataFrame(res).to_csv(f"{P}/results/metrics_ban_bilstm.csv", index=False)
