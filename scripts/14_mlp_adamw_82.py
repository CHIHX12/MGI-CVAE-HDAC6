"""ECFP -> MLP pIC50 regressor, AdamW, 8:2 train/test, NO validation set.  (GCN dropped by user decision.)

  * features   : ECFP (Morgan, 2048 bits); default ecfp4_cnt = radius 2, count vector, log1p-transformed
  * network    : 3 hidden Linear layers (512-256-128) with GELU (+dropout 0.1) and a linear output head
  * optimiser  : AdamW  lr=1e-5 (as specified earlier), weight_decay=0.01 (torch default), batch 32, 200 epochs, MSE on z-scored pIC50
  * no val set : no early stopping / checkpoint choice -> the FINAL (epoch-200) model is scored once on test and on the external set
  * seeds      : 5 independently initialised/shuffled networks per split (member seeds 0-4); 'Ens5' = mean of the 5 predictions
  * splits     : random82_s0-4, scaffold82_s0-4, temporal82 (from 10_splits_82.py);  y-scrambled control on random82_s0 / scaffold82_s0
Usage: python 14_mlp_adamw_82.py ecfp4_cnt     (ecfp{2,4,6}_{cnt,bin})
"""
import sys, time, os, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from scipy.stats import pearsonr, spearmanr
RDLogger.DisableLog("rdApp.*"); torch.set_num_threads(3)
VAR = sys.argv[1] if len(sys.argv) > 1 else "ecfp4_cnt"; diam, kind = VAR.replace("ecfp", "").split("_")
LR, WD, EPOCHS, BS, DROP, NMEM = float(os.environ.get("NN_LR", "1e-5")), 0.01, 200, 32, 0.1, 5
NAME = f"AdamW-{VAR}" + ("" if LR == 1e-5 else f"-lr{LR:g}")
P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); dev = torch.device("cuda")
df = pd.read_csv(f"{P}/data/processed/HDAC6_clean_with_splits82.csv"); ext = pd.read_csv(f"{P}/data/processed/HDAC6_external_with_scaffold.csv")
y = df.pIC50.values.astype(np.float32); ye = ext.pIC50.values.astype(np.float32); NE = len(ext)
gen = rdFingerprintGenerator.GetMorganGenerator(radius=int(diam) // 2, fpSize=2048)
def fp(smiles):
    o = []
    for s in smiles:
        v = gen.GetCountFingerprintAsNumPy(Chem.MolFromSmiles(s)).astype(np.float32); o.append(np.log1p(v) if kind == "cnt" else (v > 0).astype(np.float32))
    return torch.tensor(np.array(o)).to(dev)
X, XE = fp(df.smiles), fp(ext.smiles)


class MLP(nn.Module):
    def __init__(s, nin=2048):
        super().__init__(); d = [nin, 512, 256, 128]; s.hid = nn.ModuleList([nn.Linear(d[i], d[i + 1]) for i in range(3)]); s.out = nn.Linear(128, 1)
    def forward(s, x):
        for l in s.hid: x = Fn.dropout(Fn.gelu(l(x)), DROP, s.training)
        return s.out(x).squeeze(-1)

def metrics(a, b):
    return dict(R2=r2_score(a, b), MAE=mean_absolute_error(a, b), RMSE=mean_squared_error(a, b) ** .5,
                Pearson=pearsonr(a, b)[0] if np.std(b) > 0 else np.nan, Spearman=spearmanr(a, b)[0] if np.std(b) > 0 else np.nan)

@torch.no_grad()
def predict(m, A, mu, sd): m.eval(); return m(A).cpu().numpy() * sd + mu


def train_member(tr, ytr, seed):
    torch.manual_seed(seed); np.random.seed(seed); torch.cuda.manual_seed_all(seed)
    mu, sd = float(ytr.mean()), float(ytr.std()); Xtr = X[tr]; yt = torch.tensor((ytr - mu) / sd, device=dev)
    m = MLP().to(dev); opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD); last = None
    for ep in range(EPOCHS):
        m.train(); perm = torch.randperm(len(tr), device=dev); tot = 0.0
        for i in range(0, len(tr), BS):
            j = perm[i:i + BS]; opt.zero_grad(); loss = Fn.mse_loss(m(Xtr[j]), yt[j]); loss.backward(); opt.step(); tot += loss.detach() * len(j)
        last = float(tot) / len(tr)
    return m, mu, sd, last


def run(split, shuffle=False):
    s0 = int(split.split("_s")[1]) if "_s" in split else 0
    lab = df[split].values; tr, te = np.where(lab == "train")[0], np.where(lab == "test")[0]; ytr = y[tr].copy()
    if shuffle: ytr = np.random.RandomState(1).permutation(ytr)
    truth = {"train": ytr if shuffle else y[tr], "test": y[te], "ext": ye}; P_ = {"train": [], "test": [], "ext": []}; rows, preds, losses = [], [], []
    for k in range(NMEM):
        m, mu, sd, last = train_member(tr, ytr, 1000 * s0 + k); losses.append(last)
        for sub, A in (("train", X[tr]), ("test", X[te]), ("ext", XE)):
            p = predict(m, A, mu, sd); P_[sub].append(p); r = metrics(truth[sub], p)
            r.update(split=split, model=f"member{k}", subset=sub, n=len(p), final_train_loss_z=last, y_shuffled=shuffle); rows.append(r)
    for sub in ("train", "test", "ext"):
        pe = np.mean(P_[sub], axis=0); r = metrics(truth[sub], pe); r.update(split=split, model="Ens5", subset=sub, n=len(pe), final_train_loss_z=np.mean(losses), y_shuffled=shuffle); rows.append(r)
        if sub != "train":
            ids = te if sub == "test" else np.arange(NE)
            preds.append(pd.DataFrame(dict(split=split, model="Ens5", subset=sub, idx=ids, y_true=truth[sub], y_pred=pe, y_std_members=np.std(P_[sub], axis=0), y_shuffled=shuffle)))
    return rows, preds


if __name__ == "__main__":
    splits = [f"random82_s{s}" for s in range(5)] + [f"scaffold82_s{s}" for s in range(5)] + ["temporal82"]
    R, PR = [], []
    for sp, sh in [(s, False) for s in splits] + [("random82_s0", True), ("scaffold82_s0", True)]:
        t = time.time(); r, p = run(sp, sh); R += r; PR += p
        g = lambda mdl, sub: [x for x in r if x["model"] == mdl and x["subset"] == sub][0]
        mem = np.mean([g(f"member{k}", "test")["R2"] for k in range(NMEM)])
        print(f"{NAME} {sp}{' SHUFFLED' if sh else ''} {time.time()-t:.0f}s | train R2(Ens5)={g('Ens5','train')['R2']:.3f} | test R2: members(mean)={mem:.3f} Ens5={g('Ens5','test')['R2']:.3f} "
              f"MAE={g('Ens5','test')['MAE']:.3f} RMSE={g('Ens5','test')['RMSE']:.3f}", flush=True)
        pd.DataFrame(R).to_csv(f"{P}/results/metrics_adamw_{VAR}.csv", index=False)
    pd.concat(PR).to_csv(f"{P}/results/predictions_adamw_{VAR}.csv.gz", index=False); print("done")
