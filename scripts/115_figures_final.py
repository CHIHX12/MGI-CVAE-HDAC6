"""Final manuscript figures at 1200 dpi (PNG + vector PDF), journal styling, panel labels a/b/c.
  Fig. 2  parity plots of the consensus predictor: (a) random-split test, (b) scaffold-split test, (c) external BindingDB set
  Fig. 4  LogP-TPSA plane: CNS window, reference inhibitors (one calculation method), the two leads; marker area proportional to computed LogBB
Usage: python scripts/115_figures_final.py            [env LIB=<generated library csv>]
"""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

import sys; sys.path.insert(0, '<PROJECT_ROOT>/scripts')
from figlegend import bottom_legend
P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); OUT = f"{P}/response"; W = os.environ.get("CHP_RUNS", "")  # set to the chemprop run directory
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.linewidth": 0.8, "axes.labelsize": 9,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5, "legend.frameon": False,
                     "xtick.direction": "out", "ytick.direction": "out", "savefig.bbox": "tight", "pdf.fonttype": 42})
def panel(ax, letter):
    ax.annotate(letter, xy=(0, 1), xycoords="axes fraction", xytext=(-2, 16), textcoords="offset points",
                fontsize=11, fontweight="bold", va="bottom", ha="left", annotation_clip=False)
def save(fig, stem):
    for ext, kw in ((".png", dict(dpi=1200)), (".pdf", {})): fig.savefig(f"{OUT}/{stem}{ext}", **kw)
    plt.close(fig); print("wrote", stem)

# ----------------------------------------------------------------- Fig. 2
d = pd.read_csv(f"{P}/data/processed/HDAC6_clean_with_splits82.csv"); e = pd.read_csv(f"{P}/data/processed/HDAC6_external_with_scaffold.csv")
y, ye = d.pIC50.values, e.pIC50.values
Pr = pd.read_csv(f"{P}/results/predictions_tuned_v2_ecfp6_cnt.csv.gz"); Pr = Pr[(~Pr.y_shuffled) & (Pr.model == "Ens5")]
def load(var, sp):
    od = f"{W}/{var}_{sp}/out"
    T = np.mean([pd.read_csv(f"{od}/replicate_{k}/model_0/test_predictions.csv").pIC50.values for k in range(5)], 0)
    E = np.mean([pd.read_csv(f"{W}/{var}_{sp}/ext_pred_{k}.csv").iloc[:, -1].values for k in range(5)], 0)
    return T, E
fig, axes = plt.subplots(1, 3, figsize=(7.09, 2.55))          # 180 mm double-column width
for ax, letter, (sp, sub, title) in zip(axes, "abc", [("random82_s0", "test", "Random split, test"),
                                                      ("scaffold82_s0", "test", "Scaffold split, test"),
                                                      ("scaffold82_s0", "ext", "External BindingDB set")]):
    te = np.where(d[sp] == "test")[0]; cmT, cmE = load("chemeleon", sp); dmT, dmE = load("dmpnn", sp)
    q = Pr[(Pr.split == sp) & (Pr.subset == "test")].set_index("idx").loc[te].y_pred.values
    qe = Pr[(Pr.split == sp) & (Pr.subset == "ext")].sort_values("idx").y_pred.values
    yt, pp = (y[te], (cmT + dmT + q) / 3) if sub == "test" else (ye, (cmE + dmE + qe) / 3)
    ax.plot([3.5, 11.5], [3.5, 11.5], ls="--", lw=0.8, c="0.35", zorder=1)
    ax.scatter(yt, pp, s=3.5, alpha=0.35, c="#1f6feb", lw=0, zorder=2, rasterized=True)
    ax.set_xlim(3.5, 11.5); ax.set_ylim(3.5, 11.5); ax.set_aspect("equal"); ax.set_xticks(range(4, 12, 2)); ax.set_yticks(range(4, 12, 2))
    ax.set_title(title, loc="center", fontsize=8, pad=4)
    ax.text(0.04, 0.955, f"$R^2$ = {r2_score(yt, pp):.2f}\nMAE = {mean_absolute_error(yt, pp):.2f}\nRMSE = {mean_squared_error(yt, pp) ** .5:.2f}",
            transform=ax.transAxes, va="top", ha="left", fontsize=7.5)
    ax.set_xlabel("Experimental p$\\mathrm{IC_{50}}$"); panel(ax, letter)
axes[0].set_ylabel("Predicted p$\\mathrm{IC_{50}}$ (consensus)")
fig.subplots_adjust(wspace=0.28); save(fig, "Fig2_consensus_parity")

# Fig. 3b is built by scripts/121_generated_library.py (needs the recovered generated library)

# ----------------------------------------------------------------- Fig. 4
ref = pd.read_csv(f"{OUT}/reference_inhibitors_consistent.csv")
cand = pd.read_csv(f"{P}/candidates/my_scored.csv"); cand = cand[cand.name.isin(["New Molecule 1", "New Molecule 2"])]
OFF = {"Tubastatin A": (0, -15), "Ricolinostat": (-4, 12), "Citarinostat": (4, -16), "ACY-738": (0, -15),
       "Bavarostat": (14, -13), "Vorinostat": (17, 7), "NM1": (12, 10), "NM2": (-13, 9)}
fig, ax = plt.subplots(figsize=(3.46, 3.1))
ax.add_patch(Rectangle((1, 0), 3, 70, fc="#cfe2f7", ec="#2f6db5", lw=0.8, alpha=0.5, zorder=0))
ax.text(3.93, 68.2, "CNS window", fontsize=6.6, color="#1b4f86", va="top", ha="right")
area = lambda lb: 26 + 165 * np.clip(lb + 1.05, 0.05, None)
for _, r in ref.iterrows():
    nm = r.compound.split(" (")[0]
    ax.scatter(r.cLogP_Crippen, r.TPSA, s=area(r.LogBB_Clark), marker="o",
               c="#1e8449" if r.inside_paper_sweet_spot else "#c0392b", ec="k", lw=0.6, alpha=0.92, zorder=3)
    dx, dy = OFF.get(nm, (0, -14))
    ax.annotate(nm, (r.cLogP_Crippen, r.TPSA), xytext=(dx, dy), textcoords="offset points",
                fontsize=6.4, ha="center", va="center")
for _, r in cand.iterrows():
    nm = r["name"].replace("New Molecule ", "NM")
    ax.scatter(r.cLogP, r.TPSA, s=area(r.LogBB) * 1.15, marker="*", c="#f39c12", ec="k", lw=0.6, zorder=4)
    dx, dy = OFF[nm]
    ax.annotate(nm, (r.cLogP, r.TPSA), xytext=(dx, dy), textcoords="offset points",
                fontsize=7, ha="center", va="center", fontweight="bold")
h = [plt.Line2D([], [], marker="*", ls="", mfc="#f39c12", mec="k", ms=9, label="Generated leads"),
     plt.Line2D([], [], marker="o", ls="", mfc="#1e8449", mec="k", ms=5.5, label="Reference, inside window"),
     plt.Line2D([], [], marker="o", ls="", mfc="#c0392b", mec="k", ms=5.5, label="Reference, outside window")]
bottom_legend(fig, ax, h, [x.get_label() for x in h], ncol=3, fontsize=6.6)
ax.set_xlabel("cLogP (Crippen, RDKit)"); ax.set_ylabel("TPSA ($\\mathrm{\\AA^2}$, RDKit)")
ax.set_xlim(0.8, 5.6); ax.set_ylim(30, 125); ax.grid(ls=":", lw=0.4, c="0.85", zorder=0); ax.set_axisbelow(True)
save(fig, "Fig4_window_references")
