"""Fig. 1 (simplified three-block schematic) and Fig. 4 (LogP-TPSA window with consistently computed reference inhibitors; optional candidates from a scored CSV)."""
import sys, os, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); OUT = f"{P}/文章/submission_package"
# ---------------- Fig 1
fig, ax = plt.subplots(figsize=(13, 6.2)); ax.set_xlim(0, 13); ax.set_ylim(0, 6.2); ax.axis("off")
cols = {"data": ("#dbe8f7", "#2f6db5"), "model": ("#e3f1e4", "#3d8b40"), "phys": ("#fdebd3", "#d9822b"), "filt": ("#eeeeee", "#666666")}
def box(x, y, w, h, text, kind, fs=9, bold=False):
    f, e = cols[kind]; ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.08", fc=f, ec=e, lw=1.4)); ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", wrap=True)
def arrow(x1, y1, x2, y2): ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14, lw=1.3, color="#444"))
for x, t in ((0.2, "A  Data and features\n(data-driven)"), (4.5, "B  MGI-CVAE\n(interaction-aware)"), (8.8, "C  Post-generation optimisation and screening\n(physics-guided)")):
    ax.text(x + 1.9 if x < 8 else x + 1.9, 5.85, t, ha="center", va="center", fontsize=11, fontweight="bold")
box(0.2, 4.2, 3.8, 0.95, "HDAC6 inhibitors (ChEMBL, PubChem)\ncurated; split at parent level before augmentation", "data")
box(0.2, 3.0, 3.8, 0.95, "100,000 COCONUT natural products\npseudo-labelled (model predictions)", "data")
box(0.2, 1.8, 3.8, 0.95, "2D graph tensor (G)\natom features + adjacency", "data")
box(0.2, 0.6, 3.8, 0.95, "Docking, PDB 5EDU (AutoDock Vina)\ninteraction fingerprint I  (E_HB, E_vdW)", "data")
box(4.5, 3.4, 3.8, 1.7, "Encoder q(z | G, I, C)  ->  z  ->  Decoder p(G | z, C)\nobjective: ELBO + adversarial critic + pIC50 regression\nNo physics term in the loss;\ndecoder not constrained by Zn2+ geometry", "model", fs=9)
box(4.5, 1.7, 3.8, 1.3, "Bioactivity predictor f(G, I) -> pIC50\n(re-evaluated: leakage-controlled splits,\nscaffold split, external set; applicability domain)", "model", fs=9)
box(4.5, 0.6, 3.8, 0.8, "Generated scaffolds", "model")
box(8.8, 4.2, 4.0, 0.95, "ZBG substitution: N / O / S donor atoms\n(HSAB-guided; qualitative design heuristic)", "phys")
box(8.8, 3.0, 4.0, 0.95, "Filters: predicted pIC50 (earlier predictor > 9.0;\nfinal candidates re-scored), LogBB > -1.08, SAS, CNS criteria", "filt")
box(8.8, 1.8, 4.0, 0.95, "Isoform profile (HDAC1/2/3/8/10, predicted)\nand applicability-domain flags", "filt")
box(8.8, 0.6, 4.0, 0.95, "Redocking: geometric plausibility only\n-> candidate hypotheses (not validated)", "phys")
for a, b in (((4.0, 4.7), (4.5, 4.4)), ((4.0, 3.45), (4.5, 4.0)), ((4.0, 2.3), (4.5, 3.8)), ((4.0, 1.1), (4.5, 3.6)), ((8.3, 1.1), (8.8, 4.5)), ((8.8, 4.2), (8.8, 3.95)), ((10.8, 3.0), (10.8, 2.75)), ((10.8, 1.8), (10.8, 1.55))): arrow(*a, *b)
arrow(6.4, 3.4, 6.4, 3.0); arrow(6.4, 1.7, 6.4, 1.4)
for k, (lab, kind) in enumerate((("data-driven input / training data", "data"), ("model component", "model"), ("physics-guided step", "phys"), ("filter / analysis", "filt"))):
    f, e = cols[kind]; ax.add_patch(Rectangle((0.2 + k * 3.2, 0.05), 0.25, 0.22, fc=f, ec=e)); ax.text(0.55 + k * 3.2, 0.16, lab, fontsize=8.5, va="center")
plt.tight_layout(); plt.savefig(f"{OUT}/Fig1_schematic_simplified.png", dpi=1200); plt.savefig(f"{OUT}/Fig1_schematic_simplified.pdf"); plt.close()
# ---------------- Fig 4
ref = pd.read_csv(f"{P}/response/reference_inhibitors_consistent.csv"); fig, ax = plt.subplots(figsize=(7.2, 5.2))
ax.add_patch(Rectangle((1, 0), 3, 70, fc="#cfe2f7", ec="#2f6db5", alpha=.55, label="CNS window (1 < LogP < 4; TPSA < 70 A$^2$)"))
for _, r in ref.iterrows():
    ax.scatter(r.cLogP_Crippen, r.TPSA, s=120, marker="D", c="#c0392b" if not r.inside_paper_sweet_spot else "#1e8449", edgecolor="k", zorder=3); ax.annotate(r.compound.split(" (")[0], (r.cLogP_Crippen, r.TPSA), xytext=(6, 6), textcoords="offset points", fontsize=8.5)
cand = sys.argv[1] if len(sys.argv) > 1 else None
if cand and os.path.exists(cand):
    c = pd.read_csv(cand); ax.scatter(c.cLogP, c.TPSA, s=140, marker="*", c="#f39c12", edgecolor="k", zorder=4, label="candidates")
    for _, r in c.iterrows(): ax.annotate(str(r["name"]), (r.cLogP, r.TPSA), xytext=(6, -12), textcoords="offset points", fontsize=8)
ax.set_xlabel("cLogP (RDKit Crippen)"); ax.set_ylabel("TPSA (A$^2$, RDKit)"); ax.set_xlim(-0.5, 6); ax.set_ylim(0, 140); ax.grid(ls=":", lw=.5)
ax.set_title("Reference HDAC6 inhibitors, one calculation method\n(green: inside window; red: outside)", fontsize=10); ax.legend(loc="upper right", fontsize=8); plt.tight_layout(); plt.savefig(f"{OUT}/Fig4_window_references.png", dpi=1200); plt.savefig(f"{OUT}/Fig4_window_references.pdf"); print("ok")
