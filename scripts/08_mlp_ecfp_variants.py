"""MLP (3 hidden layers, GELU, lr 1e-5, 200 epochs, GPU) with different ECFP representations.
Same splits / protocol as 07_train_nn.py.  Variants: ecfp{2,4,6}_{bin,cnt}  (2/4/6 = diameter, radius 1/2/3), 2048 bits.
ecfp4_cnt == the MLP already run in 07_train_nn.py (baseline, not re-run here).
Usage: python 08_mlp_ecfp_variants.py ecfp6_cnt
"""
import os
import sys, time, copy, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from scipy.stats import pearsonr, spearmanr
RDLogger.DisableLog("rdApp.*"); torch.set_num_threads(3)
VAR = sys.argv[1]; diam, kind = VAR.replace("ecfp", "").split("_"); RAD = int(diam) // 2; COUNT = kind == "cnt"
EPOCHS, LR, BS, DROP = 200, 1e-5, 32, 0.1
P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); dev = torch.device("cuda")
df = pd.read_csv(f"{P}/data/processed/HDAC6_clean_with_splits.csv"); ext = pd.read_csv(f"{P}/data/processed/HDAC6_external_with_scaffold.csv")
y = df.pIC50.values.astype(np.float32); ye = ext.pIC50.values.astype(np.float32)
gen = rdFingerprintGenerator.GetMorganGenerator(radius=RAD, fpSize=2048)
def fp(smiles):
    out = []
    for s in smiles:
        m = Chem.MolFromSmiles(s); v = gen.GetCountFingerprintAsNumPy(m).astype(np.float32)
        out.append(np.log1p(v) if COUNT else (v > 0).astype(np.float32))
    return torch.tensor(np.array(out))
FP, FPE = fp(df.smiles), fp(ext.smiles)


class MLP(nn.Module):
    def __init__(s, nin=2048):
        super().__init__(); d = [nin, 512, 256, 128]
        s.hid = nn.ModuleList([nn.Linear(d[i], d[i + 1]) for i in range(3)]); s.out = nn.Linear(128, 1)
    def forward(s, x):
        for l in s.hid: x = Fn.dropout(Fn.gelu(l(x)), DROP, s.training)
        return s.out(x).squeeze(-1)

@torch.no_grad()
def predict(m, X, mu, sd):
    m.eval(); return torch.cat([m(X[i:i + 2048].to(dev)).cpu() for i in range(0, len(X), 2048)]).numpy() * sd + mu
def metrics(a, b): return dict(R2=r2_score(a, b), MAE=mean_absolute_error(a, b), RMSE=mean_squared_error(a, b) ** .5, Pearson=pearsonr(a, b)[0], Spearman=spearmanr(a, b)[0])

def run(split):
    seed = int(split.split("_s")[1]) if "_s" in split else 0
    torch.manual_seed(seed); np.random.seed(seed)
    lab = df[split].values; tr, va, te = [np.where(lab == k)[0] for k in ("train", "val", "test")]
    mu, sd = float(y[tr].mean()), float(y[tr].std()); Xtr = FP[tr].to(dev); yt = torch.tensor((y[tr] - mu) / sd).to(dev)
    m = MLP().to(dev); opt = torch.optim.Adam(m.parameters(), lr=LR); best = (1e9, None, -1)
    for ep in range(EPOCHS):
        m.train(); perm = torch.randperm(len(tr), device=dev)
        for i in range(0, len(tr), BS):
            idx = perm[i:i + BS]; opt.zero_grad(); Fn.mse_loss(m(Xtr[idx]), yt[idx]).backward(); opt.step()
        rm = mean_squared_error(y[va], predict(m, FP[va], mu, sd)) ** .5
        if rm < best[0]: best = (rm, copy.deepcopy(m.state_dict()), ep)
    m.load_state_dict(best[1]); rows, preds = [], []
    sets = {"train": (FP[tr], y[tr]), "val": (FP[va], y[va]), "test": (FP[te], y[te]), "ext": (FPE, ye)}
    for sub, (X, yy) in sets.items():
        p = predict(m, X, mu, sd); r = metrics(yy, p); r.update(split=split, model=f"MLP-{VAR}", subset=sub, n=len(p), best_epoch=best[2], y_shuffled=False); rows.append(r)
        if sub in ("test", "ext"): preds.append(pd.DataFrame(dict(split=split, model=f"MLP-{VAR}", subset=sub, idx=te if sub == "test" else np.arange(len(ext)), y_true=yy, y_pred=p, y_shuffled=False)))
    return rows, preds

if __name__ == "__main__":
    R, PR = [], []
    for sp in [f"random_s{s}" for s in range(5)] + [f"scaffold_s{s}" for s in range(5)] + ["temporal"]:
        t = time.time(); r, p = run(sp); R += r; PR += p; te = [x for x in r if x["subset"] == "test"][0]
        print(f"{VAR} {sp} {time.time()-t:.0f}s best_ep={te['best_epoch']} test R2={te['R2']:.3f} MAE={te['MAE']:.3f} RMSE={te['RMSE']:.3f}", flush=True)
        pd.DataFrame(R).to_csv(f"{P}/results/metrics_nn_MLP_{VAR}.csv", index=False)
    pd.concat(PR).to_csv(f"{P}/results/predictions_nn_MLP_{VAR}.csv.gz", index=False); print("done")
