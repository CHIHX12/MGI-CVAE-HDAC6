"""Dual-head + cross-protein ranking multitask model (ECFP6-count MLP trunk, outputs for HDAC6/1/2/3/8/10).
Heads: (a) regression of pIC50 (per-task z-scored, masked MSE);  (b) CLASSIFICATION head: IC50 <= 100 nM (pIC50 >= 7) -> 1, IC50 >= 10,000 nM (pIC50 <= 5) -> 0, in-between -> masked;
Auxiliary RANKING loss (same compound, different proteins): for every compound with labels on >= 2 proteins and every protein pair whose measured pIC50 differs by >= 0.5, RankNet loss softplus(-sign(y_a-y_b)*(p_a-p_b)) on predicted RAW pIC50 (so the model must order proteins for a given molecule).
Variants (same trunk, config, epochs, seeds):  V0 regression only | V1 +classification | V2 +ranking | V3 +classification +ranking.
Leakage controls identical to 31_multitask_82 (all labels of HDAC6 test compounds removed from training; scaffold/temporal/external exclusions).
Evaluation on HDAC6 test compounds: R2/MAE, AUC(pIC50>=7) (classification head or regression output), external set; cross-protein metrics on test compounds with >=2 measured proteins: mean Kendall tau of the predicted vs measured protein order, pairwise order accuracy (|dy|>=0.5), selectivity Pearson/AUC(>=10-fold HDAC6 vs isoform).
Usage: SPLITS=random82_s0,... python 103_dual_rank_mt.py"""
import os, sys, time, itertools, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
sys.path.insert(0, os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/scripts"); import importlib
_a = sys.argv; sys.argv = [_a[0], "ecfp6_cnt"]; M = importlib.import_module("31_multitask_82"); sys.argv = _a
from sklearn.metrics import r2_score, mean_absolute_error, roc_auc_score
from scipy.stats import kendalltau, pearsonr
dev = M.dev; X, XE, Y, NT = M.X, M.XE, M.Y, M.NT; cfg = M.GRID[0]; EPOCHS = int(os.environ.get("EPOCHS", "120")); NSEED = int(os.environ.get("NSEED", "3")); BS = 128; MARGIN = 0.5; LC, LR = 0.5, 0.5
class Net(nn.Module):
    def __init__(s):
        super().__init__(); d = [2048, 512, 256, 128]; s.h = nn.ModuleList([nn.Linear(d[i], d[i + 1]) for i in range(3)]); s.reg = nn.Linear(128, NT); s.cls = nn.Linear(128, NT)
    def forward(s, x):
        x = Fn.dropout(x, cfg["in_drop"], s.training)
        for l in s.h: x = Fn.dropout(Fn.gelu(l(x)), cfg["drop"], s.training)
        return s.reg(x), s.cls(x)
class MMoE(nn.Module):
    """Multi-gate Mixture-of-Experts (Ma et al., KDD 2018): shared experts, one softmax gate per PROTEIN, per-protein regression and classification towers."""
    def __init__(s, K=4):
        super().__init__(); s.K = K; s.enc = nn.Linear(2048, 512); s.exp = nn.ModuleList([nn.Sequential(nn.Linear(512, 256), nn.GELU(), nn.Dropout(cfg["drop"]), nn.Linear(256, 128), nn.GELU()) for _ in range(K)])
        s.gate = nn.Linear(512, NT * K); s.Wr = nn.Parameter(torch.randn(NT, 128) * 0.05); s.br = nn.Parameter(torch.zeros(NT)); s.Wc = nn.Parameter(torch.randn(NT, 128) * 0.05); s.bc = nn.Parameter(torch.zeros(NT)); s.lb = 0.0
    def forward(s, x):
        x = Fn.dropout(x, cfg["in_drop"], s.training); h = Fn.dropout(Fn.gelu(s.enc(x)), cfg["drop"], s.training); E = torch.stack([e(h) for e in s.exp], 1)            # (B,K,128)
        g = torch.softmax(s.gate(h).view(-1, NT, s.K), -1); mix = torch.einsum("bnk,bkd->bnd", g, E); s.lb = s.K * (g.mean((0, 1)) ** 2).sum()                     # load-balance term (=1 when uniform)
        return (mix * s.Wr).sum(-1) + s.br, (mix * s.Wc).sum(-1) + s.bc
PAIRS = torch.tensor(list(itertools.combinations(range(NT), 2)), device=dev)
def fit(rows, Ym, use_cls, use_rank, seed, moe=False):
    torch.manual_seed(seed); np.random.seed(seed); Yt = Ym[rows]; mu = np.nanmean(Yt, 0); sd = np.nanstd(Yt, 0); sd[~np.isfinite(sd) | (sd == 0)] = 1; mu[~np.isfinite(mu)] = 0
    Yraw = torch.tensor(np.nan_to_num(Yt, nan=0.0), device=dev); Mk = torch.tensor(~np.isnan(Yt), device=dev).float(); Z = (Yraw - torch.tensor(mu, device=dev)) / torch.tensor(sd, device=dev)
    C = (Yraw >= 7).float(); CM = Mk * (((Yraw >= 7) | (Yraw <= 5)).float()); Xt = X[rows]; mu_t, sd_t = torch.tensor(mu, device=dev).float(), torch.tensor(sd, device=dev).float()
    m = (MMoE() if moe else Net()).to(dev); opt = torch.optim.AdamW(m.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"]); n = len(rows)
    for ep in range(EPOCHS):
        m.train(); perm = torch.randperm(n, device=dev)
        for i in range(0, n, BS):
            j = perm[i:i + BS]; r, c = m(Xt[j]); se = ((r - Z[j]) ** 2) * Mk[j]; cnt = Mk[j].sum(0); per = se.sum(0) / cnt.clamp(min=1); loss = per[cnt > 0].mean()
            if use_cls and CM[j].sum() > 0: loss = loss + LC * (Fn.binary_cross_entropy_with_logits(c, C[j], reduction="none") * CM[j]).sum() / CM[j].sum()
            if use_rank:
                p = r * sd_t + mu_t; ya, yb = Yraw[j][:, PAIRS[:, 0]], Yraw[j][:, PAIRS[:, 1]]; ma, mb = Mk[j][:, PAIRS[:, 0]], Mk[j][:, PAIRS[:, 1]]; d = ya - yb; ok = (ma * mb * (d.abs() >= MARGIN).float())
                if ok.sum() > 0: loss = loss + LR * (Fn.softplus(-torch.sign(d) * (p[:, PAIRS[:, 0]] - p[:, PAIRS[:, 1]])) * ok).sum() / ok.sum()
            if moe: loss = loss + 0.01 * (m.lb - 1)
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval(); return m, mu, sd
@torch.no_grad()
def predict(mm, A): m, mu, sd = mm; r, c = m(A); return r.cpu().numpy() * sd + mu, torch.sigmoid(c).cpu().numpy()
def cross_metrics(Yte, P):
    taus, acc_n, acc_k = [], 0, 0
    for i in range(len(Yte)):
        ok = ~np.isnan(Yte[i])
        if ok.sum() >= 2:
            t = kendalltau(Yte[i][ok], P[i][ok])[0]
            if np.isfinite(t): taus.append(t)
    for a, b in itertools.combinations(range(NT), 2):
        ok = ~np.isnan(Yte[:, a]) & ~np.isnan(Yte[:, b]); d = Yte[ok, a] - Yte[ok, b]; big = np.abs(d) >= MARGIN
        acc_n += big.sum(); acc_k += (np.sign(d[big]) == np.sign((P[ok, a] - P[ok, b])[big])).sum()
    dl = []
    for t in range(1, NT):
        ok = ~np.isnan(Yte[:, 0]) & ~np.isnan(Yte[:, t])
        if ok.sum() > 20: dt = Yte[ok, 0] - Yte[ok, t]; dp = P[ok, 0] - P[ok, t]; dl.append((pearsonr(dt, dp)[0], roc_auc_score(dt >= 1, dp) if 0 < (dt >= 1).sum() < len(dt) else np.nan))
    return dict(kendall_tau=float(np.mean(taus)), pair_order_acc=acc_k / max(acc_n, 1), sel_pearson=float(np.mean([a for a, _ in dl])), sel_auc=float(np.nanmean([b for _, b in dl])))
VARS = {"V0_reg": (False, False, False), "V3_reg+cls+rank": (True, True, False), "V4_MoE_reg": (False, False, True), "V5_MoE_reg+cls+rank": (True, True, True)}
if os.environ.get("VARIANTS"): VARS = {k: v for k, v in VARS.items() if k in os.environ["VARIANTS"].split(",")}
rows_out = []; t0 = time.time()
for sp in os.environ.get("SPLITS", "random82_s0").split(","):
    rows_tr, te6, Ym, stat = M.split_rows(sp); Yte = Y[te6]; y6 = Yte[:, 0]; ok6 = ~np.isnan(y6)
    for v, (uc, ur, um) in VARS.items():
        PR, PC, PRE, PCE = [], [], [], []
        for k in range(NSEED):
            mm = fit(rows_tr, Ym, uc, ur, 1000 * int(sp[-1]) + k, um); r, c = predict(mm, X[te6]); re_, ce_ = predict(mm, XE); PR.append(r); PC.append(c); PRE.append(re_[:, 0]); PCE.append(ce_[:, 0])
        P, Pc, Pe = np.mean(PR, 0), np.mean(PC, 0), np.mean(PRE, 0); PcE = np.mean(PCE, 0)
        lab = np.where(y6 >= 7, 1, np.where(y6 <= 5, 0, -1)); okc = ok6 & (lab >= 0); score = Pc[:, 0] if uc else P[:, 0]
        r_ = dict(split=sp, variant=v, R2=r2_score(y6[ok6], P[ok6, 0]), MAE=mean_absolute_error(y6[ok6], P[ok6, 0]), AUC_cls_100nM_vs_10uM=roc_auc_score(lab[okc], score[okc]), ext_R2=r2_score(M.ye, Pe), ext_MAE=mean_absolute_error(M.ye, Pe), n_cls=int(okc.sum()))
        r_.update(cross_metrics(Yte, P)); rows_out.append(r_)
    pd.DataFrame(rows_out).to_csv(os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/results/metrics_dual_rank.csv", index=False)
    print(sp, f"{time.time()-t0:.0f}s", {x["variant"]: (round(x["R2"], 3), round(x["kendall_tau"], 3), round(x["AUC_cls_100nM_vs_10uM"], 3)) for x in rows_out[-len(VARS):]}, flush=True)
