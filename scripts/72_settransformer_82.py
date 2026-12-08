"""Set-Transformer (self-attention) over ECFP6 substructure tokens.  Each molecule = the set of its present ECFP6 bits (hashed substructure ids) with log1p(count);
token = Embedding(bit id) + Linear(log1p count); a [CLS] token is prepended; 3 pre-norm Transformer encoder layers (d=128, 4 heads, GELU, ff 256) -> CLS -> MLP head.
Regularisation: token dropout (20 % of the present bits hidden each step), dropout 0.1, AdamW wd 0.05.  Same protocol as the MLPs: 8:2, NO validation set; the stopping epoch is chosen by
3-fold CV inside the TRAIN part (KFold random / GroupKFold scaffold); final = 5 seeds on the whole training part, Ens5 = mean; test and external scored once.
Usage: SPLITS=random82_s0,scaffold82_s0 EPOCHS=60 python 72_settransformer_82.py"""
import os, time, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
from sklearn.model_selection import KFold, GroupKFold
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from scipy.stats import pearsonr
torch.set_num_threads(3); torch.backends.cuda.matmul.allow_tf32 = True
P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); dev = torch.device("cuda"); EPOCHS = int(os.environ.get("EPOCHS", "60")); EV = 5; BS = 128; L = 160; NMEM = 5
SPLITS = os.environ.get("SPLITS", "random82_s0,random82_s1,random82_s2,scaffold82_s0,scaffold82_s1,scaffold82_s2").split(",")
df = pd.read_csv(f"{P}/data/processed/HDAC6_clean_with_splits82.csv"); ext = pd.read_csv(f"{P}/data/processed/HDAC6_external_with_scaffold.csv")
y = df.pIC50.values.astype(np.float32); ye = ext.pIC50.values.astype(np.float32); scaf = df.scaffold.fillna("").values
FX = np.load(f"{P}/data/processed/HDAC6_features_extra.npz")
def tok(C):
    ids = np.zeros((len(C), L), np.int64); val = np.zeros((len(C), L), np.float32)
    for i, r in enumerate(C):
        nz = np.nonzero(r)[0][:L]; ids[i, :len(nz)] = nz + 1; val[i, :len(nz)] = np.log1p(r[nz])
    return torch.tensor(ids).to(dev), torch.tensor(val).to(dev)
I, V = tok(FX["ecfp6c"]); IE, VE = tok(FX["ecfp6c_ext"])
class ST(nn.Module):
    def __init__(s, d=128, h=4, nl=3, ff=256, drop=0.1, tdrop=0.2):
        super().__init__(); s.emb = nn.Embedding(2049, d, padding_idx=0); s.cnt = nn.Linear(1, d); s.cls = nn.Parameter(torch.zeros(1, 1, d)); s.tdrop = tdrop
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, h, ff, drop, activation="gelu", batch_first=True, norm_first=True), nl); s.norm = nn.LayerNorm(d)
        s.head = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Dropout(drop), nn.Linear(128, 1))
    def forward(s, ids, val):
        pad = ids == 0
        if s.training and s.tdrop > 0: pad = pad | (torch.rand(ids.shape, device=ids.device) < s.tdrop)
        x = s.emb(ids) + s.cnt(val.unsqueeze(-1)); x = torch.cat([s.cls.expand(len(x), -1, -1), x], 1)
        m = torch.cat([torch.zeros(len(x), 1, dtype=torch.bool, device=x.device), pad], 1)
        h = s.norm(s.enc(x, src_key_padding_mask=m)[:, 0]); return s.head(h).squeeze(-1)
def train(tr_idx, seed, epochs, evals=None):
    """returns model after `epochs` epochs; if evals=(idx list) also returns the RMSE curve on those rows (every EV epochs)"""
    torch.manual_seed(seed); np.random.seed(seed); mu, sd = y[tr_idx].mean(), y[tr_idx].std(); yt = torch.tensor((y[tr_idx] - mu) / sd).to(dev); ti = torch.tensor(tr_idx).to(dev)
    m = ST().to(dev); opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=0.05); n = len(tr_idx); curve = []
    for ep in range(1, epochs + 1):
        m.train(); perm = torch.randperm(n, device=dev)
        for i in range(0, n, BS):
            j = perm[i:i + BS]; loss = Fn.mse_loss(m(I[ti[j]], V[ti[j]]), yt[j]); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if evals is not None and ep % EV == 0: curve.append(float(np.sqrt(np.mean((pred(m, I[evals], V[evals], mu, sd) - y[evals]) ** 2))))
    return m, mu, sd, curve
@torch.no_grad()
def pred(m, i, v, mu, sd):
    m.eval(); return np.concatenate([m(i[k:k + 512], v[k:k + 512]).cpu().numpy() for k in range(0, len(i), 512)]) * sd + mu
rows = []; t0 = time.time()
for sp in SPLITS:
    tr = np.where(df[sp] == "train")[0]; te = np.where(df[sp] == "test")[0]; kind = sp.split("82")[0]; seed0 = int(sp[-1])
    folds = list(GroupKFold(3).split(tr, groups=scaf[tr])) if kind == "scaffold" else list(KFold(3, shuffle=True, random_state=seed0).split(tr))
    cv = np.mean([train(tr[a], seed0, EPOCHS, evals=tr[b])[3] for a, b in folds], 0); ebest = EV * (int(np.argmin(cv)) + 1); print(f"{sp}: CV stop epoch {ebest} (cv rmse {cv.min():.3f}) {time.time()-t0:.0f}s", flush=True)
    PT, PE = [], []
    for s in range(NMEM):
        m, mu, sd, _ = train(tr, 100 * seed0 + s, ebest); PT.append(pred(m, I[te], V[te], mu, sd)); PE.append(pred(m, IE, VE, mu, sd))
    for name, a, b in (("test", y[te], np.mean(PT, 0)), ("ext", ye, np.mean(PE, 0))):
        rows.append(dict(model="SetTransformer_Ens5", split=sp, subset=name, epochs=ebest, R2=r2_score(a, b), MAE=mean_absolute_error(a, b), RMSE=mean_squared_error(a, b) ** .5, Pearson=pearsonr(a, b)[0]))
    for name, a, b in (("test", y[te], PT[0]), ("ext", ye, PE[0])):
        rows.append(dict(model="SetTransformer_single", split=sp, subset=name, epochs=ebest, R2=r2_score(a, b), MAE=mean_absolute_error(a, b), RMSE=mean_squared_error(a, b) ** .5, Pearson=pearsonr(a, b)[0]))
    print(pd.DataFrame(rows[-4:]).round(3).to_string(index=False), flush=True)
    pd.DataFrame(rows).to_csv(f"{P}/results/metrics_settransformer.csv", index=False)
