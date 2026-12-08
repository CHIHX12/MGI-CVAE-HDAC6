"""Transfer learning from a model pretrained on 77 M molecules: FULL fine-tuning of ChemBERTa-77M-MTR (RoBERTa, 3 layers, 384-d; pretrained by DeepChem on PubChem SMILES with multi-task
physico-chemical regression, no HDAC data) + a regression head on the mean-pooled last layer.  8:2, no validation set; stopping epoch chosen by 3-fold CV inside the TRAIN part
(KFold random / GroupKFold scaffold); final = 5 seeds on the whole train part, Ens5 = mean; test and external scored once.  encoder lr 5e-5, head lr 1e-3, AdamW wd 0.01, linear warm-up/decay not used.
Usage: SPLITS=random82_s0 EPOCHS=20 python 74_chemberta_finetune_82.py"""
import sys, os, time, copy; sys.path[:0] = [p for p in [__import__("os").environ.get("HDAC6_PKGS", "")] if p]
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
from transformers import AutoTokenizer, AutoModel
from sklearn.model_selection import KFold, GroupKFold
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from scipy.stats import pearsonr
torch.set_num_threads(3); P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); dev = torch.device("cuda"); EPOCHS = int(os.environ.get("EPOCHS", "20")); BS = 32
df = pd.read_csv(f"{P}/data/processed/HDAC6_clean_with_splits82.csv"); ext = pd.read_csv(f"{P}/data/processed/HDAC6_external_with_scaffold.csv")
y = df.pIC50.values.astype(np.float32); ye = ext.pIC50.values.astype(np.float32); scaf = df.scaffold.fillna("").values
tk = AutoTokenizer.from_pretrained("DeepChem/ChemBERTa-77M-MTR")
def enc(s):
    b = tk(list(s), padding="max_length", truncation=True, max_length=200, return_tensors="pt"); return b["input_ids"].to(dev), b["attention_mask"].to(dev)
I, A = enc(df.smiles); IE, AE = enc(ext.smiles)
class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.enc = AutoModel.from_pretrained("DeepChem/ChemBERTa-77M-MTR"); s.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(384, 128), nn.GELU(), nn.Linear(128, 1))
    def forward(s, i, a):
        h = s.enc(input_ids=i, attention_mask=a).last_hidden_state; mk = a.unsqueeze(-1).float(); return s.head((h * mk).sum(1) / mk.sum(1)).squeeze(-1)
@torch.no_grad()
def pred(m, i, a, mu, sd):
    m.eval(); out = []
    for k in range(0, len(i), 256):
        with torch.autocast("cuda", dtype=torch.bfloat16): out.append(m(i[k:k + 256], a[k:k + 256]).float().cpu().numpy())
    return np.concatenate(out) * sd + mu
def train(tr, seed, epochs, val=None):
    torch.manual_seed(seed); np.random.seed(seed); m = Net().to(dev); mu, sd = y[tr].mean(), y[tr].std(); yt = torch.tensor((y[tr] - mu) / sd).to(dev); ti = torch.tensor(tr).to(dev)
    opt = torch.optim.AdamW([dict(params=m.enc.parameters(), lr=5e-5), dict(params=m.head.parameters(), lr=1e-3)], weight_decay=0.01); n = len(tr); curve = []
    for ep in range(1, epochs + 1):
        m.train(); perm = torch.randperm(n, device=dev)
        for i in range(0, n, BS):
            j = perm[i:i + BS]
            with torch.autocast("cuda", dtype=torch.bfloat16): p = m(I[ti[j]], A[ti[j]])
            loss = Fn.mse_loss(p.float(), yt[j]); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if val is not None: curve.append(float(np.sqrt(np.mean((pred(m, I[val], A[val], mu, sd) - y[val]) ** 2))))
    return curve if val is not None else (m, mu, sd)
rows = []
for sp in os.environ.get("SPLITS", "random82_s0").split(","):
    t0 = time.time(); tr = np.where(df[sp] == "train")[0]; te = np.where(df[sp] == "test")[0]; kind = sp.split("82")[0]; s0 = int(sp[-1])
    folds = list(GroupKFold(3).split(tr, groups=scaf[tr])) if kind == "scaffold" else list(KFold(3, shuffle=True, random_state=s0).split(tr))
    cv = np.mean([train(tr[a], s0, EPOCHS, val=tr[b]) for a, b in folds], 0); ne = int(np.argmin(cv)) + 1; print(f"{sp}: CV stop epoch {ne} (cv rmse {cv.min():.3f}) {time.time()-t0:.0f}s", flush=True)
    PT, PE = [], []
    for k in range(5):
        m, mu, sd = train(tr, 100 * s0 + k, ne); PT.append(pred(m, I[te], A[te], mu, sd)); PE.append(pred(m, IE, AE, mu, sd)); del m
    for model, pt, pe in (("ChemBERTa_FT_Ens5", np.mean(PT, 0), np.mean(PE, 0)), ("ChemBERTa_FT_single", PT[0], PE[0])):
        for sub, a, b in (("test", y[te], pt), ("ext", ye, pe)):
            rows.append(dict(model=model, split=sp, subset=sub, epochs=ne, R2=r2_score(a, b), MAE=mean_absolute_error(a, b), RMSE=mean_squared_error(a, b) ** .5, Pearson=pearsonr(a, b)[0]))
    print(pd.DataFrame(rows[-4:]).round(3).to_string(index=False), f"\n{time.time()-t0:.0f}s", flush=True); pd.DataFrame(rows).to_csv(f"{P}/results/metrics_chemberta_ft.csv", index=False)
