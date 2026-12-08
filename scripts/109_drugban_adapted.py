"""DrugBAN (original BANLayer/MLPDecoder) adapted: BiLSTM protein encoder, GCN or CheMeleon ligand encoder, regression + optional ranking loss; over the HDAC family (HDAC1-11) with (i) an auxiliary same-drug / different-protein RANKING loss and (ii) a CheMeleon ligand encoder.  Run with /root/hdac6_venv/bin/python.
Variants (same splits, seeds, epochs):   A GCN ligand | B GCN + rank | C CheMeleon ligand | D CheMeleon + rank
 Ligand encoders: GCN = 3 dense GCN layers on RDKit atom features;  CheMeleon = FROZEN CheMeleon D-MPNN (1 M PubChem molecules, 1,613 Mordred targets) atom states (2048-d) -> learnable Linear(2048->128).
 Protein: UniProt sequence -> embedding -> BiLSTM (per-residue).   Fusion: low-rank bilinear attention (G=2, rank 64).   Head: MLP -> pIC50 (global z-score).
 Ranking loss: batches consist of whole COMPOUNDS (64 per batch, all their measured proteins); for every protein pair of the same compound with |pIC50 diff| >= 0.5 add RankNet softplus(-sign(dy)*(p_a-p_b)) on predicted raw pIC50 (weight 0.5).
 Leakage controls and evaluation exactly as in 105_ban_bilstm.py.   Usage: SPLITS=... VARIANTS=A,B,C,D EPOCHS=25 python 106_ban_rank_chemeleon.py"""
import os, json, time, itertools, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from sklearn.metrics import r2_score, mean_absolute_error, roc_auc_score
from scipy.stats import kendalltau, pearsonr
RDLogger.DisableLog("rdApp.*"); torch.set_num_threads(3); P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); PR = f"{P}/data/processed"; dev = torch.device("cuda")
EPOCHS = int(os.environ.get("EPOCHS", "25")); NCB = int(os.environ.get("NCB", "16")); NA = 100; MARGIN, LR = 0.5, 0.5
PROT = ["HDAC1", "HDAC2", "HDAC3", "HDAC4", "HDAC5", "HDAC6", "HDAC7", "HDAC8", "HDAC9", "HDAC10", "HDAC11"]; NP = len(PROT); P6 = PROT.index("HDAC6")
seqs = json.load(open(f"{PR}/HDAC_family_sequences.json")); AA = "ACDEFGHIKLMNPQRSTVWY"; aidx = {a: i + 1 for i, a in enumerate(AA)}
tok = [torch.tensor([aidx.get(a, 21) for a in seqs[p]["sequence"]]) for p in PROT]; plen = torch.tensor([len(t) for t in tok]); L = int(plen.max()); PTOK = torch.zeros(NP, L, dtype=torch.long)
for i, t in enumerate(tok): PTOK[i, :len(t)] = t
PTOK = PTOK.to(dev)
h6 = pd.read_csv(f"{PR}/HDAC6_clean_with_splits82.csv"); ext = pd.read_csv(f"{PR}/HDAC6_external_with_scaffold.csv"); other = {p: pd.read_csv(f"{PR}/{p}_clean.csv") for p in PROT if p != "HDAC6"}
rows = h6[["parent", "smiles", "scaffold"]].copy(); rows["scaffold"] = rows.scaffold.fillna("")
extra = pd.concat([d[["parent", "smiles"]] for d in other.values()]).drop_duplicates("parent"); extra = extra[~extra.parent.isin(set(h6.parent))].copy()
extra["scaffold"] = [MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(s), includeChirality=False) for s in extra.smiles]
U = pd.concat([rows, extra], ignore_index=True); NH6, N = len(h6), len(U); pidx = {p: i for i, p in enumerate(U.parent)}
Y = np.full((N, NP), np.nan, np.float32); Y[:NH6, P6] = h6.pIC50.values
for p, d in other.items():
    for par, v in zip(d.parent, d.pIC50): Y[pidx[par], PROT.index(p)] = v
ELEM = ["C", "N", "O", "S", "F", "Cl", "Br", "I", "P", "B", "Si", "Se", "Zn"]; HY = [Chem.HybridizationType.SP, Chem.HybridizationType.SP2, Chem.HybridizationType.SP3]
def graph(smi):
    m = Chem.MolFromSmiles(smi); n = m.GetNumAtoms()
    if n > NA: return None
    f = np.zeros((NA, 38), np.float32); a = np.zeros((NA, NA), np.bool_)
    for at in m.GetAtoms():
        i = at.GetIdx(); s = at.GetSymbol(); f[i, ELEM.index(s) if s in ELEM else len(ELEM)] = 1; f[i, 14 + min(at.GetDegree(), 5)] = 1; f[i, 20 + min(at.GetTotalNumHs(), 4)] = 1
        f[i, 25 + {-1: 0, 0: 1, 1: 2}.get(at.GetFormalCharge(), 1)] = 1; f[i, 28 + (HY.index(at.GetHybridization()) if at.GetHybridization() in HY else 3)] = 1; f[i, 32] = at.GetIsAromatic(); f[i, 33] = at.IsInRing()
    for b in m.GetBonds(): i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx(); a[i, j] = a[j, i] = True
    return f, a, n
def build(smiles):
    G = [graph(s) for s in smiles]; ok = np.array([g is not None for g in G]); F = np.zeros((len(G), NA, 38), np.float16); A = np.zeros((len(G), NA, NA), np.bool_); n = np.zeros(len(G), np.int16)
    for i, g in enumerate(G):
        if g is not None: F[i], A[i], n[i] = g[0].astype(np.float16), g[1], g[2]
    return torch.tensor(F).to(dev), torch.tensor(A).to(dev), torch.tensor(n).to(dev), ok
t0 = time.time(); FU, AU, nU, okU = build(U.smiles.values); FE, AE, nE, okE = build(ext.smiles.values)
# ---------- CheMeleon frozen atom states (ragged -> padded gather)
from chemprop import featurizers, data, nn as cnn
from chemprop.data import collate
ckpt = torch.load(os.path.expanduser("~/.chemprop/chemeleon_mp.pt"), weights_only=True, map_location="cpu"); mp = cnn.BondMessagePassing(**ckpt["hyper_parameters"]); mp.load_state_dict(ckpt["state_dict"]); mp = mp.to(dev).eval()
feat = featurizers.SimpleMoleculeMolGraphFeaturizer(atom_featurizer=featurizers.MultiHotAtomFeaturizer.v2())
def chem_states(smiles):
    out, off = [], np.zeros(len(smiles) + 1, np.int64); counts = []
    for k in range(0, len(smiles), 256):
        dps = [data.MoleculeDatapoint.from_smi(s) for s in smiles[k:k + 256]]; ds = data.MoleculeDataset(dps, feat); bm = collate.collate_batch([ds[i] for i in range(len(ds))]).bmg
        bm.to(dev)
        with torch.no_grad(): H = mp(bm)
        out.append(H.half()); counts += torch.bincount(bm.batch.cpu()).tolist()
    off[1:] = np.cumsum(counts); return torch.cat(out), torch.tensor(off, device=dev), torch.tensor(counts, device=dev)
VU, offU, cntU = chem_states(U.smiles.values.tolist()); VE, offE, cntE = chem_states(ext.smiles.values.tolist()); print(f"features built {time.time()-t0:.0f}s; CheMeleon atom states {tuple(VU.shape)}; compounds {N}; pairs {int((~np.isnan(Y)).sum())}", flush=True)
class Lig:
    def __init__(s, F, A, n, V, off, cnt): s.F, s.A, s.n, s.V, s.off, s.cnt = F, A, n, V, off, cnt
LU, LE = Lig(FU, AU, nU, VU, offU, cntU), Lig(FE, AE, nE, VE, offE, cntE)
import importlib.util, sys
_spec = importlib.util.spec_from_file_location("drugban_ban", os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/external/DrugBAN/ban.py"); _ban = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_ban)   # ORIGINAL DrugBAN BANLayer (MIT licence, github.com/peizhenbai/DrugBAN)
from torch.nn.utils.weight_norm import weight_norm
class MLPDecoder(nn.Module):                                            # identical to DrugBAN models.MLPDecoder (copied because models.py imports dgllife)
    def __init__(self, in_dim, hidden_dim, out_dim, binary=1):
        super().__init__(); self.fc1 = nn.Linear(in_dim, hidden_dim); self.bn1 = nn.BatchNorm1d(hidden_dim); self.fc2 = nn.Linear(hidden_dim, hidden_dim); self.bn2 = nn.BatchNorm1d(hidden_dim); self.fc3 = nn.Linear(hidden_dim, out_dim); self.bn3 = nn.BatchNorm1d(out_dim); self.fc4 = nn.Linear(out_dim, binary)
    def forward(self, x):
        x = self.bn1(Fn.relu(self.fc1(x))); x = self.bn2(Fn.relu(self.fc2(x))); x = self.bn3(Fn.relu(self.fc3(x))); return self.fc4(x)
class Net(nn.Module):
    """DrugBAN (original BANLayer + MLPDecoder, config of configs/DrugBAN.yaml: h_dim 256, 2 heads, k=3, decoder 256-512-128-1) with
       protein encoder = embedding + BiLSTM (instead of the CNN) and ligand encoder = dense GCN (as DrugBAN) or frozen CheMeleon D-MPNN; REGRESSION output."""
    def __init__(self, lig="gcn", d=128):
        super().__init__(); self.lig = lig; self.emb = nn.Embedding(22, 128, padding_idx=0); self.lstm = nn.LSTM(128, 64, batch_first=True, bidirectional=True)
        if lig == "gcn": self.init = nn.Linear(38, d, bias=False); self.gl = nn.ModuleList([nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)])
        else: self.proj = nn.Sequential(nn.Dropout(0.1), nn.Linear(2048, d), nn.ReLU())
        self.bcn = weight_norm(_ban.BANLayer(v_dim=d, q_dim=128, h_dim=256, h_out=2), name="h_mat", dim=None); self.dec = MLPDecoder(256, 512, 128, binary=1)
    def protein(self):
        out, _ = self.lstm(pack_padded_sequence(self.emb(PTOK), plen, batch_first=True, enforce_sorted=False)); out, _ = pad_packed_sequence(out, batch_first=True, total_length=L); return out
    def ligand(self, X, c):
        n = X.n[c]; mask = torch.arange(NA, device=c.device)[None] < n[:, None]
        if self.lig == "gcn":
            a = X.A[c].float() + torch.eye(NA, device=c.device)[None]; a = a / a.sum(-1, keepdim=True); h = self.init(X.F[c].float())
            for l in self.gl: h = Fn.relu(a @ l(h))
        else:
            idx = (X.off[c][:, None] + torch.arange(NA, device=c.device)[None]).clamp(max=X.V.shape[0] - 1); h = self.proj(X.V[idx].float())
        return h * mask[..., None], mask
    def forward(self, X, c_unique, inv, prot_idx, PS=None):
        PS = self.protein() if PS is None else PS; hl, _ = self.ligand(X, c_unique); f, _ = self.bcn(hl[inv], PS[prot_idx]); return self.dec(f).squeeze(-1)      # as DrugBAN: padded inputs, no mask, no softmax on the attention maps
def predict(m, X, ci, pi, bs=256):
    m.eval(); out = []
    with torch.no_grad():
        PS = m.protein()
        for k in range(0, len(ci), bs):
            c = ci[k:k + bs]; cu, inv = np.unique(c, return_inverse=True); out.append(m(X, torch.tensor(cu, device=dev), torch.tensor(inv, device=dev), torch.tensor(pi[k:k + bs], device=dev), PS).float().cpu().numpy())
    return np.concatenate(out)
def cross(Yte, Pt):
    taus = [kendalltau(Yte[i][~np.isnan(Yte[i])], Pt[i][~np.isnan(Yte[i])])[0] for i in range(len(Yte)) if (~np.isnan(Yte[i])).sum() >= 3]; ok_n = ok_k = 0
    for a, b in itertools.combinations(range(NP), 2):
        ok = ~np.isnan(Yte[:, a]) & ~np.isnan(Yte[:, b]); d = Yte[ok, a] - Yte[ok, b]; big = np.abs(d) >= MARGIN; ok_n += big.sum(); ok_k += (np.sign(d[big]) == np.sign((Pt[ok, a] - Pt[ok, b])[big])).sum()
    sel = []
    for t in range(NP):
        if t == P6: continue
        ok = ~np.isnan(Yte[:, P6]) & ~np.isnan(Yte[:, t])
        if ok.sum() > 20: sel.append(pearsonr(Yte[ok, P6] - Yte[ok, t], Pt[ok, P6] - Pt[ok, t])[0])
    return float(np.nanmean(taus)), ok_k / max(ok_n, 1), float(np.mean(sel))
VARS = {"A_GCN": ("gcn", False), "B_GCN+rank": ("gcn", True), "C_CheMeleon": ("chem", False), "D_CheMeleon+rank": ("chem", True)}; keepv = os.environ.get("VARIANTS", "A,B,C,D").split(",")
VARS = {k: v for k, v in VARS.items() if k[0] in keepv}; res = []
for sp in os.environ.get("SPLITS", "random82_s0").split(","):
    lab = h6[sp].values; te6 = np.where(lab == "test")[0]; tr6 = np.where(lab == "train")[0]; scaf = U.scaffold.values; extra_idx = np.arange(NH6, N); keep = np.ones(len(extra_idx), bool)
    if sp.startswith("scaffold"): keep &= ~np.isin(scaf[extra_idx], list(set(scaf[te6])))
    drop = set(te6.tolist()) | set(pidx[p] for p in ext.parent if p in pidx); cmp_tr = np.array(sorted((set(tr6.tolist()) | set(extra_idx[keep].tolist())) - drop)); cmp_tr = cmp_tr[okU[cmp_tr]]
    rng = np.random.RandomState(int(sp[-1])); perm0 = rng.permutation(len(cmp_tr)); nv = int(.08 * len(cmp_tr)); cv, ct = cmp_tr[perm0[:nv]], cmp_tr[perm0[nv:]]
    def pairs(cs): ci, pi = np.where(~np.isnan(Y[cs])); return cs[ci], pi, Y[cs[ci], pi]
    ci_v, pi_v, y_v = pairs(cv); _, _, y_t0 = pairs(ct); mu, sd = y_t0.mean(), y_t0.std(); Yz = torch.tensor(np.nan_to_num((Y - mu) / sd), device=dev).float(); Mk = torch.tensor(~np.isnan(Y), device=dev); Yraw = torch.tensor(np.nan_to_num(Y), device=dev).float()
    PAIRS = torch.tensor(list(itertools.combinations(range(NP), 2)), device=dev)
    for vname, (lig, use_rank) in VARS.items():
        t0 = time.time(); torch.manual_seed(int(sp[-1])); np.random.seed(int(sp[-1])); m = Net(lig).to(dev); opt = torch.optim.AdamW(m.parameters(), lr=float(os.environ.get("LR", "5e-5")), weight_decay=1e-2); best = (1e9, None, 0)
        for ep in range(1, EPOCHS + 1):
            m.train(); order = np.random.permutation(ct)
            for k in range(0, len(order), NCB):
                cb = order[k:k + NCB]; ci, pi = np.where(~np.isnan(Y[cb]))
                if len(ci) > 6 * len(cb):
                    keepi = np.concatenate([np.random.permutation(np.where(ci == q)[0])[:6] for q in range(len(cb))]); ci, pi = ci[keepi], pi[keepi]
                gc = cb[ci]; cu, inv = np.unique(gc, return_inverse=True)
                pred = m(LU, torch.tensor(cu, device=dev), torch.tensor(inv, device=dev), torch.tensor(pi, device=dev)); yz = Yz[torch.tensor(gc, device=dev), torch.tensor(pi, device=dev)]; loss = Fn.mse_loss(pred, yz)
                if use_rank:
                    raw = pred * sd + mu; dense = torch.full((len(cb), NP), float("nan"), device=dev); dense[torch.tensor(ci, device=dev), torch.tensor(pi, device=dev)] = raw
                    yr = torch.full((len(cb), NP), float("nan"), device=dev); yr[torch.tensor(ci, device=dev), torch.tensor(pi, device=dev)] = Yraw[torch.tensor(gc, device=dev), torch.tensor(pi, device=dev)]
                    pa, pb = dense[:, PAIRS[:, 0]], dense[:, PAIRS[:, 1]]; dy = yr[:, PAIRS[:, 0]] - yr[:, PAIRS[:, 1]]; ok = (~torch.isnan(dy)) & (dy.abs() >= MARGIN)
                    if ok.any(): loss = loss + LR * Fn.softplus(-torch.sign(dy[ok]) * (pa[ok] - pb[ok])).mean()
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 5.0); opt.step()
            pv = predict(m, LU, ci_v, pi_v) * sd + mu; rv = float(np.sqrt(np.mean((pv - y_v) ** 2)))
            if rv < best[0]: best = (rv, {kk: vv.clone() for kk, vv in m.state_dict().items()}, ep)
            if ep % 10 == 0: print(f"  {sp} {vname} ep {ep} val RMSE {rv:.3f} (best {best[0]:.3f} @ {best[2]}) {time.time()-t0:.0f}s", flush=True)
        m.load_state_dict(best[1]); te_ok = te6[okU[te6]]; Pt = np.stack([predict(m, LU, te_ok, np.full(len(te_ok), p)) * sd + mu for p in range(NP)], 1); Yte = Y[te_ok]; ok6 = ~np.isnan(Yte[:, P6]); y6 = Yte[ok6, P6]; p6 = Pt[ok6, P6]
        e_ok = np.where(okE)[0]; pe = predict(m, LE, e_ok, np.full(len(e_ok), P6)) * sd + mu; ye = ext.pIC50.values[e_ok]; tau, acc, selp = cross(Yte, Pt); cm = (y6 >= 7) | (y6 <= 5)
        r = dict(split=sp, variant=vname, best_epoch=best[2], R2=r2_score(y6, p6), MAE=mean_absolute_error(y6, p6), AUC_100nM_vs_10uM=roc_auc_score((y6[cm] >= 7).astype(int), p6[cm]), ext_R2=r2_score(ye, pe), ext_MAE=mean_absolute_error(ye, pe), kendall_tau=tau, pair_order_acc=acc, sel_pearson=selp, secs=time.time() - t0); res.append(r)
        print("RESULT", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True); pd.DataFrame(res).to_csv(f"{P}/results/metrics_drugban_adapted{os.environ.get('TAG', '')}.csv", index=False)
