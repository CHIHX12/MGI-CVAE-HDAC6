"""GCN / MLP pIC50 regressors, 8:2 train/test, NO validation set (neural networks only).

Spec (user): 200 epochs, lr = 1e-5, GELU, three layers, GPU.
  * three layers = 3 hidden layers (3 GCNConv for GCN; 3 hidden Linear for MLP) + 1 linear output head
  * Adam lr 1e-5 (constant), batch 32, dropout 0.1, no weight decay, targets z-scored with TRAIN mean/std, MSE loss
  * no validation set => no early stopping / checkpoint selection: train exactly 200 epochs, score the FINAL model once on
    test (and on the independent external set). Nothing is tuned on test.
  * split seed s -> torch seed s
Usage:  python 12_train_nn_82.py GCN
        python 12_train_nn_82.py MLP ecfp4_cnt      (ecfp{2,4,6}_{cnt,bin}; ecfp4_cnt = default 'MLP')
"""
import sys, time, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from torch_geometric.nn import GCNConv, global_mean_pool
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from scipy.stats import pearsonr, spearmanr
RDLogger.DisableLog("rdApp.*"); torch.set_num_threads(3)
ARCH = sys.argv[1]; VAR = sys.argv[2] if len(sys.argv) > 2 else "ecfp4_cnt"
import os
LR = float(os.environ.get("NN_LR", "1e-5"))          # default = user-specified 1e-5; override only for labelled comparison runs
NAME = "GCN" if ARCH == "GCN" else ("MLP" if VAR == "ecfp4_cnt" else f"MLP-{VAR}")
if LR != 1e-5: NAME += f"-lr{LR:g}"
EPOCHS, BS, HID, DROP = 200, 32, 256, 0.1
P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); dev = torch.device("cuda")
df = pd.read_csv(f"{P}/data/processed/HDAC6_clean_with_splits82.csv"); ext = pd.read_csv(f"{P}/data/processed/HDAC6_external_with_scaffold.csv")
y = df.pIC50.values.astype(np.float32); ye = ext.pIC50.values.astype(np.float32); N = len(df); NE = len(ext)

# ------------------------------------------------ inputs
if ARCH == "GCN":
    ELEM = [6, 7, 8, 9, 16, 17, 35, 53, 15]; HYB = [Chem.HybridizationType.SP, Chem.HybridizationType.SP2, Chem.HybridizationType.SP3]
    oh = lambda v, c: [float(v == k) for k in c] + [float(v not in c)]
    def afeat(a): return (oh(a.GetAtomicNum(), ELEM) + oh(a.GetDegree(), [0, 1, 2, 3, 4]) + oh(a.GetFormalCharge(), [-1, 0, 1]) +
                          oh(a.GetTotalNumHs(), [0, 1, 2, 3]) + oh(a.GetHybridization(), HYB) + [float(a.GetIsAromatic()), float(a.IsInRing())])
    class GraphStore:
        """all molecules as one concatenated graph on GPU; batches are gathered on the GPU (no CPU collate)"""
        def __init__(s, smiles):
            xs, es, nc, ec = [], [], [], []
            for smi in smiles:
                m = Chem.MolFromSmiles(smi); xs.append(torch.tensor([afeat(a) for a in m.GetAtoms()], dtype=torch.float32))
                e = [[b.GetBeginAtomIdx(), b.GetEndAtomIdx()] for b in m.GetBonds()]; e += [[j, i] for i, j in e]
                es.append(torch.tensor(e, dtype=torch.long).t() if e else torch.zeros((2, 0), dtype=torch.long)); nc.append(len(xs[-1])); ec.append(es[-1].shape[1])
            s.X = torch.cat(xs).to(dev); s.E = torch.cat(es, 1).to(dev)
            s.nc = torch.tensor(nc, device=dev); s.ec = torch.tensor(ec, device=dev)
            s.ns = torch.cumsum(s.nc, 0) - s.nc; s.es = torch.cumsum(s.ec, 0) - s.ec
        def batch(s, ids):
            B = len(ids); nn_, ne_ = s.nc[ids], s.ec[ids]; ar = torch.arange(B, device=dev)
            nb = torch.repeat_interleave(ar, nn_); noff = torch.cumsum(nn_, 0) - nn_
            nidx = s.ns[ids][nb] + torch.arange(len(nb), device=dev) - noff[nb]
            eb = torch.repeat_interleave(ar, ne_); eoff = torch.cumsum(ne_, 0) - ne_
            eidx = s.es[ids][eb] + torch.arange(len(eb), device=dev) - eoff[eb]
            return s.X[nidx], s.E[:, eidx] + noff[eb], nb
    S, SE = GraphStore(df.smiles), GraphStore(ext.smiles); NF = S.X.shape[1]
    class GCN(nn.Module):
        def __init__(s):
            super().__init__(); s.convs = nn.ModuleList([GCNConv(NF if i == 0 else HID, HID) for i in range(3)]); s.out = nn.Linear(HID, 1)
        def forward(s, store, ids):
            h, ei, nb = store.batch(ids)
            for c in s.convs: h = Fn.dropout(Fn.gelu(c(h, ei)), DROP, s.training)
            return s.out(global_mean_pool(h, nb, size=len(ids))).squeeze(-1)
    fwd = lambda m, store, ids: m(store, ids); STORE, STORE_E = S, SE; new = GCN
else:
    diam, kind = VAR.replace("ecfp", "").split("_"); gen = rdFingerprintGenerator.GetMorganGenerator(radius=int(diam) // 2, fpSize=2048)
    def fp(smiles):
        o = []
        for s_ in smiles:
            v = gen.GetCountFingerprintAsNumPy(Chem.MolFromSmiles(s_)).astype(np.float32); o.append(np.log1p(v) if kind == "cnt" else (v > 0).astype(np.float32))
        return torch.tensor(np.array(o)).to(dev)
    STORE, STORE_E = fp(df.smiles), fp(ext.smiles)
    class MLP(nn.Module):
        def __init__(s, nin=2048):
            super().__init__(); d = [nin, 512, 256, 128]; s.hid = nn.ModuleList([nn.Linear(d[i], d[i + 1]) for i in range(3)]); s.out = nn.Linear(128, 1)
        def forward(s, X, ids):
            x = X[ids]
            for l in s.hid: x = Fn.dropout(Fn.gelu(l(x)), DROP, s.training)
            return s.out(x).squeeze(-1)
    fwd = lambda m, store, ids: m(store, ids); new = MLP


def metrics(a, b):
    return dict(R2=r2_score(a, b), MAE=mean_absolute_error(a, b), RMSE=mean_squared_error(a, b) ** .5,
                Pearson=pearsonr(a, b)[0] if np.std(b) > 0 else np.nan, Spearman=spearmanr(a, b)[0] if np.std(b) > 0 else np.nan)

@torch.no_grad()
def predict(m, store, ids, mu, sd):
    m.eval(); ids = torch.as_tensor(ids, device=dev)
    return torch.cat([fwd(m, store, ids[i:i + 512]).cpu() for i in range(0, len(ids), 512)]).numpy() * sd + mu


def run(split, shuffle=False):
    seed = int(split.split("_s")[1]) if "_s" in split else 0
    torch.manual_seed(seed); np.random.seed(seed); torch.cuda.manual_seed_all(seed)
    lab = df[split].values; tr, te = np.where(lab == "train")[0], np.where(lab == "test")[0]
    ytr = y[tr].copy()
    if shuffle: ytr = np.random.RandomState(1).permutation(ytr)
    mu, sd = float(ytr.mean()), float(ytr.std()); yt = torch.tensor((ytr - mu) / sd, device=dev); trt = torch.as_tensor(tr, device=dev)
    m = new().to(dev); opt = torch.optim.Adam(m.parameters(), lr=LR); losses = []
    for ep in range(EPOCHS):
        m.train(); perm = torch.randperm(len(tr), device=dev); tot = 0.0
        for i in range(0, len(tr), BS):
            j = perm[i:i + BS]; opt.zero_grad(); loss = Fn.mse_loss(fwd(m, STORE, trt[j]), yt[j]); loss.backward(); opt.step(); tot += loss.detach() * len(j)
        losses.append(float(tot) / len(tr))
    rows, preds = [], []
    for sub, store, ids, yy in (("train", STORE, tr, ytr if shuffle else y[tr]), ("test", STORE, te, y[te]), ("ext", STORE_E, np.arange(NE), ye)):
        p = predict(m, store, ids, mu, sd); r = metrics(yy, p)
        r.update(split=split, model=NAME, subset=sub, n=len(p), final_train_loss_z=losses[-1], loss_ep1_z=losses[0], loss_ep50_z=losses[49], y_shuffled=shuffle); rows.append(r)
        if sub != "train": preds.append(pd.DataFrame(dict(split=split, model=NAME, subset=sub, idx=ids, y_true=yy, y_pred=p, y_shuffled=shuffle)))
    return rows, preds, losses


if __name__ == "__main__":
    splits = [f"random82_s{s}" for s in range(5)] + [f"scaffold82_s{s}" for s in range(5)] + ["temporal82"]
    R, PR, L = [], [], []
    for sp, sh in [(s, False) for s in splits] + [("random82_s0", True), ("scaffold82_s0", True)]:
        t = time.time(); r, p, l = run(sp, sh); R += r; PR += p; L += [dict(split=sp, y_shuffled=sh, epoch=e + 1, train_loss_z=v) for e, v in enumerate(l)]
        a, b = [x for x in r if x["subset"] == "train"][0], [x for x in r if x["subset"] == "test"][0]
        print(f"{NAME} {sp}{' SHUFFLED' if sh else ''} {time.time()-t:.0f}s train R2={a['R2']:.3f} | test R2={b['R2']:.3f} MAE={b['MAE']:.3f} RMSE={b['RMSE']:.3f} | train loss(z) ep1={l[0]:.3f} ep200={l[-1]:.3f}", flush=True)
        pd.DataFrame(R).to_csv(f"{P}/results/metrics82_nn_{NAME}.csv", index=False)
    pd.concat(PR).to_csv(f"{P}/results/predictions82_nn_{NAME}.csv.gz", index=False); pd.DataFrame(L).to_csv(f"{P}/results/loss82_nn_{NAME}.csv", index=False); print("done")
