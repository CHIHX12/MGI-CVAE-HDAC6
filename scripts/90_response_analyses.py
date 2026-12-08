"""Analyses for the reviewer response: (1) replacement for Fig. 2 (clean protocol; MAE/RMSE); (2) applicability domain & ZBG-class performance (is the pIC50>9 oracle trustworthy for thio/hydrazide ZBGs?);
(3) reference-inhibitor physicochemical table with ONE consistent method + experimental (ChEMBL) HDAC6 pIC50.   Outputs in <PROJECT_ROOT>/response/."""
import os
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Crippen, Descriptors, rdMolDescriptors as R
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from scipy.stats import pearsonr, spearmanr
RDLogger.DisableLog("rdApp.*"); P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); O = f"{P}/response"
df = pd.read_csv(f"{P}/data/processed/HDAC6_zbg_class.csv"); ext = pd.read_csv(f"{P}/data/processed/HDAC6_external_with_scaffold.csv")
Pr = pd.read_csv(f"{P}/results/predictions_tuned_v2_ecfp6_cnt.csv.gz"); Pr = Pr[(~Pr.y_shuffled) & (Pr.model == "Ens5")]
met = lambda a, b: dict(R2=r2_score(a, b), MAE=mean_absolute_error(a, b), RMSE=mean_squared_error(a, b) ** .5, Pearson=pearsonr(a, b)[0], Spearman=spearmanr(a, b)[0])
# ---------- (1) performance table + parity figure
rows = []
for sp, d in Pr.groupby("split"):
    for sub, dd in d.groupby("subset"): rows.append(dict(split=sp, subset=sub, kind=sp.split("82")[0], n=len(dd), **met(dd.y_true, dd.y_pred)))
T = pd.DataFrame(rows); T.to_csv(f"{O}/performance_by_split.csv", index=False)
ms = lambda x: f"{x.mean():.3f} ± {x.std():.3f}" if len(x) > 1 else f"{x.mean():.3f}"
S = T.groupby(["kind", "subset"]).agg(n=("n", "mean"), **{c: (c, ms) for c in ["R2", "MAE", "RMSE", "Pearson", "Spearman"]}).reset_index(); S.to_csv(f"{O}/performance_summary.csv", index=False); print(S.to_string(index=False))
fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))
for a, (sp, sub, title) in zip(ax, [("random82_s0", "test", "Random split (test)"), ("scaffold82_s0", "test", "Scaffold split (test)"), ("scaffold82_s0", "ext", "External BindingDB set (n=1,425)")]):
    d = Pr[(Pr.split == sp) & (Pr.subset == sub)]; m = met(d.y_true, d.y_pred); a.scatter(d.y_true, d.y_pred, s=7, alpha=.4, c="#1f6feb"); a.plot([3, 11.5], [3, 11.5], "k--", lw=1)
    a.set_title(f"{title}\nR²={m['R2']:.2f}  MAE={m['MAE']:.2f}  RMSE={m['RMSE']:.2f}", fontsize=10); a.set_xlabel("experimental pIC50"); a.set_ylabel("predicted pIC50"); a.set_xlim(3, 11.5); a.set_ylim(3, 11.5)
plt.tight_layout(); plt.savefig(f"{O}/Fig2_replacement_parity.png", dpi=1200); plt.savefig(f"{O}/Fig2_replacement_parity.pdf")
# ---------- (2) applicability domain: max Tanimoto to training set (ECFP4 bits) vs error; ZBG classes
fp = lambda s: AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, 2048)
F = [fp(s) for s in df.smiles]; FE = [fp(s) for s in ext.smiles]; recs = []
for sp in [f"{k}82_s{s}" for k in ("random", "scaffold") for s in range(5)]:
    tr = np.where(df[sp] == "train")[0]; trF = [F[i] for i in tr]; d = Pr[(Pr.split == sp) & (Pr.subset == "test")]
    for i, yt, yp, sd in zip(d.idx, d.y_true, d.y_pred, d.y_std_members): recs.append(dict(split=sp, kind=sp.split("82")[0], idx=i, y_true=yt, y_pred=yp, sd=sd, maxsim=max(DataStructs.BulkTanimotoSimilarity(F[i], trF)), zbg=df.zbg[i]))
    dd = Pr[(Pr.split == sp) & (Pr.subset == "ext")]
    for i, yt, yp, sd in zip(dd.idx, dd.y_true, dd.y_pred, dd.y_std_members): recs.append(dict(split=sp, kind="external_" + sp.split("82")[0], idx=i, y_true=yt, y_pred=yp, sd=sd, maxsim=max(DataStructs.BulkTanimotoSimilarity(FE[i], trF)), zbg="ext"))
A = pd.DataFrame(recs); A["err"] = (A.y_pred - A.y_true).abs(); A.to_csv(f"{O}/ad_records.csv", index=False)
A["bin"] = pd.cut(A.maxsim, [0, .3, .4, .5, .6, .7, .8, 1.01], labels=["<0.3", "0.3-0.4", "0.4-0.5", "0.5-0.6", "0.6-0.7", "0.7-0.8", ">=0.8"])
ad = A.groupby(["kind", "bin"], observed=True).apply(lambda g: pd.Series(dict(n=len(g) / 5, MAE=g.err.mean(), RMSE=np.sqrt((g.err ** 2).mean()), mean_ens_sd=g.sd.mean()))).round(3); ad.to_csv(f"{O}/applicability_domain.csv"); print(ad.to_string())
z = A[A.kind.isin(["random", "scaffold"])].groupby(["kind", "zbg"]).apply(lambda g: pd.Series(dict(n_test_rows=len(g) / 5, R2=r2_score(g.y_true, g.y_pred) if len(g) > 20 else np.nan, MAE=g.err.mean(), bias=(g.y_pred - g.y_true).mean(), max_true=g.y_true.max(), max_pred=g.y_pred.max()))).round(3); z.to_csv(f"{O}/performance_by_ZBG_class.csv"); print(z.to_string())
hi = A[(A.kind.isin(["random", "scaffold"])) & (A.y_pred > 8.5)]; print("compounds predicted >8.5 :", len(hi), " measured>=8.5 fraction", round((hi.y_true >= 8.5).mean(), 3), " mean(true-pred)", round((hi.y_true - hi.y_pred).mean(), 3))
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8)); b = A[A.kind.isin(["random", "scaffold", "external_scaffold"])].groupby(["kind", "bin"], observed=True).err.apply(lambda e: np.sqrt((e ** 2).mean())).unstack(0)
b.plot(marker="o", ax=ax[0]); ax[0].set_ylabel("RMSE (pIC50)"); ax[0].set_xlabel("max Tanimoto (ECFP4) to training set"); ax[0].set_title("Error grows with distance from training data")
g = A[A.kind == "scaffold"]; ax[1].scatter(g.sd, g.err, s=5, alpha=.3); ax[1].set_xlabel("ensemble SD (5 nets)"); ax[1].set_ylabel("|error|"); ax[1].set_title(f"Ensemble SD vs error (scaffold, r={pearsonr(g.sd, g.err)[0]:.2f})")
plt.tight_layout(); plt.savefig(f"{O}/Fig_applicability_domain.png", dpi=1200); plt.savefig(f"{O}/Fig_applicability_domain.pdf")
# ---------- (3) reference inhibitors, one method for all
refs = {"Tubastatin A": ("CN1CCc2c(c3ccccc3n2Cc2ccc(C(=O)NO)cc2)C1", "CHEMBL2018302", 15.0), "Ricolinostat (ACY-1215)": ("O=C(CCCCCCNC(=O)c1cnc(N(c2ccccc2)c2ccccc2)nc1)NO", "CHEMBL2364628", 4.7),
        "ACY-738": ("O=C(NO)c1cnc(NC2(c3ccccc3)CC2)nc1", "CHEMBL3655950", 1.7), "Bavarostat (19F analogue)": ("CN(Cc1ccc(C(=O)NO)cc1F)CC12CC3CC(CC(C3)C1)C2", "CHEMBL4165724", 60.0),
        "Citarinostat (ACY-241)": ("O=C(CCCCCCNC(=O)c1cnc(N(c2ccccc2)c2ccccc2Cl)nc1)NO", "CHEMBL3693786", 2.6), "Vorinostat (SAHA)": ("O=C(CCCCCCC(=O)Nc1ccccc1)NO", "CHEMBL98", np.nan)}
rr = []
for k, (s, cid, nm) in refs.items():
    m = Chem.MolFromSmiles(s); tp = R.CalcTPSA(m); lp = Crippen.MolLogP(m); mw = Descriptors.MolWt(m); hbd = R.CalcNumHBD(m)
    inside = (1 < lp < 4) and (tp < 70)
    rr.append(dict(compound=k, ChEMBL=cid, MW=round(mw, 1), cLogP_Crippen=round(lp, 2), TPSA=round(tp, 1), HBD=hbd, RotB=R.CalcNumRotatableBonds(m), LogBB_Clark=round(.152 * lp - .0148 * tp + .139, 2), inside_paper_sweet_spot=inside,
                   HDAC6_IC50_nM_ChEMBL_mode=nm, pIC50_exp=round(9 - np.log10(nm), 2) if nm == nm else np.nan))
pd.DataFrame(rr).to_csv(f"{O}/reference_inhibitors_consistent.csv", index=False); print(pd.DataFrame(rr).to_string(index=False))
