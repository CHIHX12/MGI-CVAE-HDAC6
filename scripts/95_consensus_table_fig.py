import os
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); R = pd.read_csv(f"{P}/results/metrics_ensemble_chemprop.csv"); R["kind"] = R.split.str[:3]
ms = lambda x: f"{x.mean():.3f} ± {x.std():.3f}"
names = {"ECFP6-MLP": "ECFP6-MLP", "D-MPNN": "D-MPNN (Chemprop, from scratch)", "CheMeleon": "CheMeleon (fine-tuned)", "CheMeleon+D-MPNN+MLP": "Consensus (mean of the three)"}
lines = ["Model\tSplit\tEvaluation set\tR2\tMAE\tRMSE\tPearson r"]
for m in ["ECFP6-MLP", "D-MPNN", "CheMeleon", "CheMeleon+D-MPNN+MLP"]:
    for k, kn in (("ran", "Random 80/20"), ("sca", "Scaffold 80/20")):
        for s, sn in (("test", "Test (n = 1,162)"), ("ext", "External BindingDB (n = 1,425)")):
            g = R[(R.model == m) & (R.kind == k) & (R.subset == s)]; lines.append("\t".join([names[m], kn, sn, ms(g.R2), ms(g.MAE), ms(g.RMSE), f"{g.Pearson.mean():.3f}"]))
open(f"{P}/response/table2_neural_models.txt", "w").write("\n".join(lines)); print("\n".join(lines))
# parity figure for the consensus (one representative split each)
d = pd.read_csv(f"{P}/data/processed/HDAC6_clean_with_splits82.csv"); e = pd.read_csv(f"{P}/data/processed/HDAC6_external_with_scaffold.csv"); y = d.pIC50.values; ye = e.pIC50.values
Pr = pd.read_csv(f"{P}/results/predictions_tuned_v2_ecfp6_cnt.csv.gz"); Pr = Pr[(~Pr.y_shuffled) & (Pr.model == "Ens5")]
W = os.environ.get("CHP_RUNS", "")  # set to the chemprop run directory
def load(var, sp):
    od = f"{W}/{var}_{sp}/out"; T = np.mean([pd.read_csv(f"{od}/replicate_{k}/model_0/test_predictions.csv").pIC50.values for k in range(5)], 0); E = np.mean([pd.read_csv(f"{W}/{var}_{sp}/ext_pred_{k}.csv").iloc[:, -1].values for k in range(5)], 0); return T, E
fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))
for a, (sp, sub, title) in zip(ax, [("random82_s0", "test", "Random split (test)"), ("scaffold82_s0", "test", "Scaffold split (test)"), ("scaffold82_s0", "ext", "External BindingDB set (n=1,425)")]):
    te = np.where(d[sp] == "test")[0]; cmT, cmE = load("chemeleon", sp); dmT, dmE = load("dmpnn", sp)
    q = Pr[(Pr.split == sp) & (Pr.subset == "test")].set_index("idx").loc[te].y_pred.values; qe = Pr[(Pr.split == sp) & (Pr.subset == "ext")].sort_values("idx").y_pred.values
    yt, pp = (y[te], (cmT + dmT + q) / 3) if sub == "test" else (ye, (cmE + dmE + qe) / 3)
    a.scatter(yt, pp, s=7, alpha=.4, c="#1f6feb"); a.plot([3, 11.5], [3, 11.5], "k--", lw=1); a.set_xlim(3, 11.5); a.set_ylim(3, 11.5)
    a.set_title(f"{title}\nR²={r2_score(yt, pp):.2f}  MAE={mean_absolute_error(yt, pp):.2f}  RMSE={mean_squared_error(yt, pp)**.5:.2f}", fontsize=10); a.set_xlabel("experimental pIC50"); a.set_ylabel("predicted pIC50 (consensus)")
plt.tight_layout(); plt.savefig(f"{P}/response/Fig2_consensus_parity.png", dpi=1200); plt.savefig(f"{P}/response/Fig2_consensus_parity.pdf"); import shutil; shutil.copy(f"{P}/response/Fig2_consensus_parity.png", f"{P}/文章/supplement/Fig2_consensus_parity.png")
