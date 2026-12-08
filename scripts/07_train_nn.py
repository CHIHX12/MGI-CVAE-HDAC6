"""GCN and MLP pIC50 regressors on the SAME splits as the tree/SVR models (05_train.py).

Spec requested by user: 200 epochs, lr = 1e-5, GELU, three layers, GPU.
  * "three layers" = 3 hidden layers (3 GCNConv layers for GCN, 3 hidden Linear layers for MLP) + 1 linear output head
  * Adam, lr 1e-5, constant (no scheduler), batch 32, dropout 0.1, no weight decay, 200 epochs
  * targets standardised with TRAIN mean/std; MSE loss
  * model selection: the epoch with the lowest VAL RMSE is kept (checkpoint); TEST / external scored once with it
  * split seed s -> torch seed s  (random_s0..4, scaffold_s0..4, temporal)
Usage: python 07_train_nn.py {GCN|MLP}
"""
import os
import sys, time, copy, json, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
from rdkit import Chem, RDLogger
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, global_mean_pool, global_add_pool
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from scipy.stats import pearsonr, spearmanr
RDLogger.DisableLog("rdApp.*")
ARCH = sys.argv[1]; assert ARCH in ("GCN", "MLP")
EPOCHS, LR, BS, HID, DROP = 200, 1e-5, 32, 256, 0.1
P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); dev = torch.device("cuda")
df = pd.read_csv(f"{P}/data/processed/HDAC6_clean_with_splits.csv")
ext = pd.read_csv(f"{P}/data/processed/HDAC6_external_with_scaffold.csv")
F = np.load(f"{P}/data/processed/HDAC6_features.npz")
y = df.pIC50.values.astype(np.float32); ye = ext.pIC50.values.astype(np.float32)

# ---------------- graph featurisation ----------------
ELEM = [6, 7, 8, 9, 16, 17, 35, 53, 15]; HYB = [Chem.HybridizationType.SP, Chem.HybridizationType.SP2, Chem.HybridizationType.SP3]
def onehot(v, choices): return [float(v == c) for c in choices] + [float(v not in choices)]
def atom_feat(a):
    return (onehot(a.GetAtomicNum(), ELEM) + onehot(a.GetDegree(), [0, 1, 2, 3, 4]) + onehot(a.GetFormalCharge(), [-1, 0, 1]) +
            onehot(a.GetTotalNumHs(), [0, 1, 2, 3]) + onehot(a.GetHybridization(), HYB) + [float(a.GetIsAromatic()), float(a.IsInRing())])
def graph(smi, yy):
    m = Chem.MolFromSmiles(smi)
    x = torch.tensor([atom_feat(a) for a in m.GetAtoms()], dtype=torch.float32)
    ei = [[b.GetBeginAtomIdx(), b.GetEndAtomIdx()] for b in m.GetBonds()]; ei += [[j, i] for i, j in ei]
    ei = torch.tensor(ei, dtype=torch.long).t().contiguous() if ei else torch.zeros((2, 0), dtype=torch.long)
    return Data(x=x, edge_index=ei, y=torch.tensor([yy]))
G = [graph(s, v) for s, v in zip(df.smiles, y)]; GE = [graph(s, v) for s, v in zip(ext.smiles, ye)]
NF = G[0].x.shape[1]
FP = torch.tensor(np.log1p(F["Xc"].astype(np.float32))); FPE = torch.tensor(np.log1p(F["Xce"].astype(np.float32)))


class GCN(nn.Module):
    def __init__(s):
        super().__init__(); s.convs = nn.ModuleList([GCNConv(NF if i == 0 else HID, HID) for i in range(3)]); s.out = nn.Linear(HID, 1)
    def forward(s, d):
        h = d.x
        for c in s.convs: h = Fn.dropout(Fn.gelu(c(h, d.edge_index)), DROP, s.training)
        return s.out(global_mean_pool(h, d.batch)).squeeze(-1)


class MLP(nn.Module):
    def __init__(s, nin=2048):
        super().__init__(); dims = [nin, 512, 256, 128]
        s.hid = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(3)]); s.out = nn.Linear(128, 1)
    def forward(s, x):
        for l in s.hid: x = Fn.dropout(Fn.gelu(l(x)), DROP, s.training)
        return s.out(x).squeeze(-1)


def metrics(yt, yp):
    return dict(R2=r2_score(yt, yp), MAE=mean_absolute_error(yt, yp), RMSE=mean_squared_error(yt, yp) ** .5,
                Pearson=pearsonr(yt, yp)[0], Spearman=spearmanr(yt, yp)[0])


@torch.no_grad()
def predict(model, items, mu, sd):
    model.eval(); out = []
    if ARCH == "GCN":
        for b in DataLoader(items, batch_size=256): out.append(model(b.to(dev)).cpu())
    else:
        for i in range(0, len(items), 1024): out.append(model(items[i:i + 1024].to(dev)).cpu())
    return torch.cat(out).numpy() * sd + mu


def run(split):
    seed = int(split.split("_s")[1]) if "_s" in split else 0
    torch.manual_seed(seed); np.random.seed(seed); torch.cuda.manual_seed_all(seed)
    lab = df[split].values; tr, va, te = [np.where(lab == k)[0] for k in ("train", "val", "test")]
    mu, sd = float(y[tr].mean()), float(y[tr].std()); yt = torch.tensor((y[tr] - mu) / sd)
    model = (GCN() if ARCH == "GCN" else MLP()).to(dev); opt = torch.optim.Adam(model.parameters(), lr=LR)
    if ARCH == "GCN":
        trl = DataLoader([G[i] for i in tr], batch_size=BS, shuffle=True)
        sets = {"train": [G[i] for i in tr], "val": [G[i] for i in va], "test": [G[i] for i in te], "ext": GE}
        getY = lambda b: (b.y.to(dev) - mu) / sd
    else:
        sets = {"train": FP[tr], "val": FP[va], "test": FP[te], "ext": FPE}
    best = (1e9, None, -1); hist = []
    for ep in range(EPOCHS):
        model.train(); tot = 0; n = 0
        if ARCH == "GCN":
            for b in trl:
                b = b.to(dev); opt.zero_grad(); loss = Fn.mse_loss(model(b), getY(b).view(-1)); loss.backward(); opt.step(); tot += loss.item() * b.num_graphs; n += b.num_graphs
        else:
            perm = torch.randperm(len(tr))
            for i in range(0, len(tr), BS):
                idx = perm[i:i + BS]; opt.zero_grad(); loss = Fn.mse_loss(model(FP[tr][idx].to(dev)), yt[idx].to(dev)); loss.backward(); opt.step(); tot += loss.item() * len(idx); n += len(idx)
        pv = predict(model, sets["val"], mu, sd); rm = mean_squared_error(y[va], pv) ** .5; hist.append((ep, tot / n, rm))
        if rm < best[0]: best = (rm, copy.deepcopy(model.state_dict()), ep)
    final_train_mse_std = hist[-1][1]; model.load_state_dict(best[1])
    truth = {"train": y[tr], "val": y[va], "test": y[te], "ext": ye}; rows, preds = [], []
    for sub in ("train", "val", "test", "ext"):
        p = predict(model, sets[sub], mu, sd); r = metrics(truth[sub], p)
        r.update(split=split, model=ARCH, subset=sub, n=len(p), best_epoch=best[2], final_train_loss_std=final_train_mse_std, y_shuffled=False); rows.append(r)
        if sub in ("test", "ext"):
            preds.append(pd.DataFrame(dict(split=split, model=ARCH, subset=sub, idx=te if sub == "test" else np.arange(len(ext)), y_true=truth[sub], y_pred=p, y_shuffled=False)))
    return rows, preds, hist


if __name__ == "__main__":
    splits = [f"random_s{s}" for s in range(5)] + [f"scaffold_s{s}" for s in range(5)] + ["temporal"]
    R, PR, H = [], [], []
    for sp in splits:
        t = time.time(); r, p, h = run(sp); R += r; PR += p; H += [dict(split=sp, epoch=e, train_loss=a, val_rmse=b) for e, a, b in h]
        te = [x for x in r if x["subset"] == "test"][0]
        print(f"{ARCH} {sp} {time.time()-t:.0f}s best_ep={te['best_epoch']} train_loss(final,std-units)={r[0]['final_train_loss_std']:.3f} "
              f"test R2={te['R2']:.3f} MAE={te['MAE']:.3f} RMSE={te['RMSE']:.3f}", flush=True)
        pd.DataFrame(R).to_csv(f"{P}/results/metrics_nn_{ARCH}.csv", index=False)
    pd.concat(PR).to_csv(f"{P}/results/predictions_nn_{ARCH}.csv.gz", index=False); pd.DataFrame(H).to_csv(f"{P}/results/history_nn_{ARCH}.csv", index=False)
    print("done")
