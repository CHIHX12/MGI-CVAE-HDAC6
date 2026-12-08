"""Supplementary figures S1-S6, rebuilt in the style of the main figures (1200 dpi PNG + vector PDF, panel letters outside the axes).
  S1  applicability domain: error versus similarity to the training set, and ensemble spread versus error
  S2  predicted versus measured isoform selectivity (scaffold split)
  S3  the iterative 'move the worst test compound into training' loop that produced the earlier R2 of 0.986
  S4  all model families compared on the same splits (test and external R2)
  S5  label noise and assay offsets: replicate agreement, and what per-assay offsets do to prediction
  S6  do the bilinear-attention models use the protein sequence? ablation and leave-one-isoform-out
Output: 文章/submission_package/supplementary_figures/FigS*.{png,pdf}"""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys; sys.path.insert(0, '<PROJECT_ROOT>/scripts')
from figlegend import bottom_legend
P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); R = f"{P}/response"; OUT = f"{P}/文章/submission_package/supplementary_figures"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "legend.fontsize": 7, "legend.frameon": False,
                     "savefig.bbox": "tight", "pdf.fonttype": 42})
def lab(ax, letter):
    ax.annotate(letter, xy=(0, 1), xycoords="axes fraction", xytext=(-2, 14), textcoords="offset points",
                fontsize=11, fontweight="bold", va="bottom", ha="left", annotation_clip=False)
def botlegend(fig, ax, ncol=2, y=None, fs=7):
    axs = ax if isinstance(ax, list) else [ax]
    bottom_legend(fig, axs, ncol=ncol, fontsize=fs)
def save(fig, stem):
    for ext, kw in ((".png", dict(dpi=1200)), (".pdf", {})): fig.savefig(f"{OUT}/{stem}{ext}", **kw)
    plt.close(fig); print("wrote", stem)

# ---------------------------------------------------------------- S1 applicability domain
ad = pd.read_csv(f"{R}/applicability_domain.csv")
fig, axes = plt.subplots(1, 2, figsize=(7.09, 2.7))
for ax, (kind, title) in zip(axes, [("scaffold", "Scaffold-split test set"), ("external_scaffold", "External BindingDB set")]):
    g = ad[ad.kind == kind]
    if g.empty: g = ad[ad.kind == ad.kind.unique()[0]]
    x = np.arange(len(g))
    ax.bar(x, g.RMSE, color="#5b8ff9", ec="k", lw=0.5, label="RMSE")
    ax.plot(x, g.MAE, "o-", c="#c0392b", ms=4, lw=1.2, label="MAE")
    ax.set_xticks(x); ax.set_xticklabels(g.bin, rotation=35, ha="right")
    ax.set_xlabel("Max. Tanimoto similarity to the training set"); ax.set_title(title, fontsize=8, pad=4)
    for xi, n in zip(x, g.n): ax.annotate(f"n={n:.0f}", (xi, 0.03), fontsize=5.8, ha="center", color="0.3")
axes[0].set_ylabel("Error (log units)")
lab(axes[0], "a"); lab(axes[1], "b")
fig.tight_layout(w_pad=2.0); botlegend(fig, list(axes), 2); save(fig, "FigS1_applicability_domain")

# ---------------------------------------------------------------- S2 selectivity
se = pd.read_csv(f"{P}/results/selectivity_mt.csv"); se = se[se.kind == "scaffold"]
g = se.groupby("isoform").agg(pearson=("pearson", "mean"), auc=("auc", "mean"), n=("n", "mean")).reset_index()
order = ["HDAC1", "HDAC2", "HDAC3", "HDAC8", "HDAC10"]; g = g.set_index("isoform").reindex([o for o in order if o in set(g.isoform)]).reset_index()
fig, ax = plt.subplots(figsize=(3.46, 2.6))
x = np.arange(len(g)); w = 0.38
ax.bar(x - w / 2, g.pearson, w, color="#5b8ff9", ec="k", lw=0.5, label="Pearson $r$ of $\\Delta$p$IC_{50}$")
ax.bar(x + w / 2, g.auc, w, color="#f0a05a", ec="k", lw=0.5, label="ROC-AUC, $\\geq$ 10-fold preference")
ax.set_xticks(x); ax.set_xticklabels(g.isoform, rotation=20, ha="right"); ax.set_ylim(0, 1.05)
ax.set_ylabel("Agreement with measurement"); ax.axhline(0.5, ls=":", lw=0.7, c="0.4")
for xi, n in zip(x, g.n): ax.annotate(f"n={n:.0f}", (xi, 0.03), fontsize=6, ha="center", color="0.3")
botlegend(fig, ax, 2, None, 6.8); save(fig, "FigS2_selectivity")

# ---------------------------------------------------------------- S3 the leakage loop
lp = pd.read_csv(f"{R}/hard_example_loop_step8.csv"); lp["moved"] = lp.iteration * 8
fig, ax = plt.subplots(figsize=(3.46, 2.7))
ax.plot(lp.moved, lp.test_R2, lw=1.4, c="#c0392b", label='"test" set, shrinking')
ax.plot(lp.moved, lp.holdout_R2, lw=1.4, c="#1e8449", label="untouched hold-out")
ax.plot(lp.moved, lp.ext_R2, lw=1.4, c="#2f6db5", label="external set")
ax.axhline(0, ls=":", lw=0.7, c="0.5")
ax.annotate("0.986", xy=(lp.moved.iloc[-1], lp.test_R2.iloc[-1]), xytext=(-30, 6), textcoords="offset points", fontsize=7, color="#c0392b")
ax.set_xlabel("Compounds moved from the test set into training"); ax.set_ylabel("$R^2$")
ax.set_ylim(-2.5, 1.05); ax.grid(ls=":", lw=0.4, c="0.85")
botlegend(fig, ax, 3, None, 6.6); save(fig, "FigS3_leakage_loop")

# ---------------------------------------------------------------- S4 all model families
sp = pd.read_csv(f"{P}/results/summary_pretrained.csv")
ens = pd.read_csv(f"{P}/results/metrics_ensemble_chemprop.csv"); ens["kind"] = ens.split.str[:3]
rows = []
for m, lbl in [("ECFP6-MLP", "ECFP6-MLP"), ("D-MPNN", "D-MPNN"), ("CheMeleon", "CheMeleon"), ("CheMeleon+D-MPNN+MLP", "Consensus")]:
    for k, kn in (("ran", "random"), ("sca", "scaffold")):
        for sub in ("test", "ext"):
            g = ens[(ens.model == m) & (ens.kind == k) & (ens.subset == sub)]
            rows.append(dict(model=lbl, kind=kn, subset=sub, R2=g.R2.mean()))
for m, lbl in [("MiniMol+MLP", "MiniMol"), ("TabPFN_v2.5 [desc+minimol]", "TabPFN v2.5")]:
    for k in ("random", "scaffold"):
        for sub in ("test", "ext"):
            g = sp[(sp.model == m) & (sp.split == k) & (sp.subset == sub)]
            if len(g): rows.append(dict(model=lbl, kind=k, subset=sub, R2=float(g.R2.iloc[0])))
db = pd.concat([pd.read_csv(f"{P}/results/metrics_drugban_adapted_ep100_{v}.csv") for v in "ABCD"])
for v, lbl in [("A_GCN", "DrugBAN (GCN)"), ("C_CheMeleon", "DrugBAN (CheMeleon)")]:
    for k in ("random", "scaffold"):
        g = db[(db.variant == v) & (db.split.str.startswith(k))]
        if len(g):
            rows.append(dict(model=lbl, kind=k, subset="test", R2=float(g.R2.iloc[0])))
            rows.append(dict(model=lbl, kind=k, subset="ext", R2=float(g.ext_R2.iloc[0])))
M = pd.DataFrame(rows)
names = ["ECFP6-MLP", "D-MPNN", "CheMeleon", "MiniMol", "TabPFN v2.5", "DrugBAN (GCN)", "DrugBAN (CheMeleon)", "Consensus"]
fig, axes = plt.subplots(1, 2, figsize=(7.09, 2.9))
for ax, sub, ttl in zip(axes, ("test", "ext"), ("Held-out test compounds", "External BindingDB set")):
    x = np.arange(len(names)); w = 0.38
    for off, k, c in ((-w / 2, "random", "#5b8ff9"), (w / 2, "scaffold", "#f0a05a")):
        v = [M[(M.model == n) & (M.kind == k) & (M.subset == sub)].R2.mean() for n in names]
        ax.bar(x + off, v, w, color=c, ec="k", lw=0.5, label=f"{k} split")
    ax.axhline(0, c="k", lw=0.7); ax.set_xticks(x); ax.set_xticklabels(names, rotation=38, ha="right", fontsize=6.6)
    ax.set_title(ttl, fontsize=8, pad=4); ax.grid(axis="y", ls=":", lw=0.4, c="0.85"); ax.set_axisbelow(True)
axes[0].set_ylabel("$R^2$"); axes[0].set_ylim(0, 0.8); axes[1].set_ylim(-1.45, 0.25)
lab(axes[0], "a"); lab(axes[1], "b")
fig.tight_layout(w_pad=2.0); botlegend(fig, list(axes), 2); save(fig, "FigS4_model_comparison")

# ---------------------------------------------------------------- S5 label noise and assay offsets
a1 = pd.read_csv(f"{P}/results/metrics_assay_offsets.csv"); a2 = pd.read_csv(f"{P}/results/metrics_assay_offsets_2stage.csv")
aa = pd.concat([a1, a2[a2.variant == "B3"]]); aa["kind"] = aa.split.str.extract(r"^(random|scaffold)")[0]
lbl = {"B0": "curated label\n(reference)", "B1": "record level,\nno offsets", "B2": "joint model\n$f(x)+b_{assay}$", "B3": "two-stage\nlabel correction"}
g = aa.groupby(["kind", "variant"]).R2.mean().unstack()
fig, axes = plt.subplots(1, 2, figsize=(7.09, 2.8))
x = np.arange(len(lbl)); w = 0.38
for off, k, c in ((-w / 2, "random", "#5b8ff9"), (w / 2, "scaffold", "#f0a05a")):
    axes[0].bar(x + off, [g.loc[k, v] for v in lbl], w, color=c, ec="k", lw=0.5, label=f"{k} split")
axes[0].set_xticks(x); axes[0].set_xticklabels(lbl.values(), fontsize=6.4)
axes[0].set_ylabel("Test $R^2$"); axes[0].set_ylim(0.5, 0.72)
axes[0].set_title("Modelling per-assay offsets does not help", fontsize=8, pad=4)
bars = [("compound effects\nonly", 0.310), ("compound + assay\neffects", 0.270)]
axes[1].bar([0, 1], [b[1] for b in bars], 0.5, color=["#9ec5e8", "#1e8449"], ec="k", lw=0.5)
axes[1].set_xticks([0, 1]); axes[1].set_xticklabels([b[0] for b in bars], fontsize=6.8)
axes[1].set_ylabel("Held-out record RMSE (log units)"); axes[1].set_ylim(0, 0.36)
for xi, (_, v) in zip([0, 1], bars): axes[1].annotate(f"{v:.3f}", (xi, v + 0.008), ha="center", fontsize=7)
axes[1].set_title("but the offsets are real (SD 0.26)", fontsize=8, pad=4)
lab(axes[0], "a"); lab(axes[1], "b")
fig.tight_layout(w_pad=2.2); botlegend(fig, list(axes), 2); save(fig, "FigS5_label_noise")

# ---------------------------------------------------------------- S6 does the model use the protein sequence
ab = pd.concat([pd.read_csv(f"{P}/results/protein_use_ablation_c_{t}.csv") for t in ("nomask", "mask")])
ab = ab[ab.variant.str.contains("mask")]
lo = pd.concat([pd.read_csv(f"{P}/results/metrics_loio_c_{t}.csv") for t in ("nomask", "mask")])
lo = lo[lo.variant.str.contains("mask")]
fig, axes = plt.subplots(1, 2, figsize=(7.09, 2.8))
tests = ["intact", "shuffle_residues", "swap_cyclic", "mean_protein"]
tl = ["intact", "residues\nshuffled", "protein\nswapped", "mean\nprotein"]
x = np.arange(len(tests)); w = 0.38
v1 = [ab[ab.test == t].pair_order_acc.mean() for t in tests]
v2 = [ab[ab.test == t].sel_pearson.mean() for t in tests]
axes[0].bar(x - w / 2, v1, w, color="#5b8ff9", ec="k", lw=0.5, label="pair-order accuracy")
axes[0].bar(x + w / 2, v2, w, color="#f0a05a", ec="k", lw=0.5, label="selectivity Pearson $r$")
axes[0].set_xticks(x); axes[0].set_xticklabels(tl, fontsize=6.8); axes[0].axhline(0, c="k", lw=0.7)
axes[0].set_ylabel("Ranking performance")
axes[0].set_title("Test-time ablation of the protein input", fontsize=8, pad=4)
meth = ["BAN_sequence_only", "protein_blind_mean_of_others", "nearest_sequence(HDAC6)", "constant_train_mean"]
ml = ["BAN, from\nsequence", "protein-blind\nbaseline", "nearest\nsequence", "constant"]
vals = [lo[lo.method == m].R2.mean() for m in meth]
cols = ["#2f6db5", "#1e8449", "#c0392b", "0.6"]
axes[1].bar(np.arange(len(meth)), vals, 0.55, color=cols, ec="k", lw=0.5)
axes[1].set_xticks(np.arange(len(meth))); axes[1].set_xticklabels(ml, fontsize=6.8)
axes[1].axhline(0, c="k", lw=0.7); axes[1].set_ylabel("$R^2$ on the held-out isoform")
axes[1].set_title("Leave-one-isoform-out (HDAC10, $n$ = 383)", fontsize=8, pad=4)
axes[1].set_ylim(-0.33, 0.33)
for xi, v in enumerate(vals): axes[1].annotate(f"{v:+.2f}", (xi, v + (0.012 if v > 0 else -0.035)), ha="center", fontsize=6.5)
lab(axes[0], "a"); lab(axes[1], "b")
fig.tight_layout(w_pad=2.2); botlegend(fig, list(axes), 2); save(fig, "FigS6_protein_use")
