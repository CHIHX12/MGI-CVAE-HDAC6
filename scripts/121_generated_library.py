"""ZBG composition of the GENERATED library (recovered from the author's CVAE output files) versus the curated training data -> Fig. 3b.
Library source: /home/nfsshare_12T/CWH/cvae_final_cocotest/IC50_train_9/  (molecules sampled from the trained CVAE conditioned on pIC50 9 and 10,
8,000 samples per checkpoint, checkpoints at epochs 300-1800).  Molecules are deduplicated, validity-checked with RDKit, and classified with the
same ZBG SMARTS used for the training data (Supplementary Table S2).
Outputs: data/processed/generated_library_zbg.csv, response/Fig3b_zbg_composition.{png,pdf}"""
import glob, os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
import sys; sys.path.insert(0, '<PROJECT_ROOT>/scripts')
from figlegend import bottom_legend
P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); OUT = f"{P}/response"
LIBDIR = os.environ.get("LIBDIR", "/home/nfsshare_12T/CWH/cvae_final_cocotest/IC50_train_9")
PAT = [("hydroxamic acid", "[CX3](=O)[NX3;H1,H0][OX2H1]"), ("o-aminoanilide", "[NH2]c1ccccc1NC(=O)"),
       ("hydrazide", "C(=O)N[NH2]"), ("thiol/thioester", "[SX2;H1,$(S[CX3]=O)]"), ("other N-OH", "[NX3][OX2H1]")]
PATC = [(n, Chem.MolFromSmarts(s)) for n, s in PAT]
def zbg(m):
    for n, q in PATC:
        if m.HasSubstructMatch(q): return n
    return "other / none"

rows = []
for f in sorted(glob.glob(f"{LIBDIR}/*.csv")):
    d = pd.read_csv(f)
    col = "SMILES" if "SMILES" in d.columns else d.columns[0]
    tag = os.path.basename(f).replace(".csv", "")
    cond = 10 if "train_10" in tag else (9 if "train_9" in tag else np.nan)
    for s in d[col].astype(str):
        rows.append(dict(source=tag, condition_pIC50=cond, smiles=s.strip()))
lib = pd.DataFrame(rows).drop_duplicates("smiles")
mols = [Chem.MolFromSmiles(s) for s in lib.smiles]
lib["valid"] = [m is not None for m in mols]
lib = lib[lib.valid].copy(); mols = [m for m in mols if m is not None]
lib["zbg"] = [zbg(m) for m in mols]
lib["n_heavy"] = [m.GetNumHeavyAtoms() for m in mols]
lib.to_csv(f"{P}/data/processed/generated_library_zbg.csv", index=False)
print(f"generated library: {len(rows)} rows -> {len(lib)} unique valid molecules from {lib.source.nunique()} checkpoints")
print(lib.zbg.value_counts().to_string())
print(lib.groupby('condition_pIC50').size().to_string())

train = pd.read_csv(f"{P}/data/processed/HDAC6_zbg_class.csv")
order = [n for n, _ in PAT] + ["other / none"]
tr = train.zbg.value_counts().reindex(order).fillna(0)
ge = lib.zbg.value_counts().reindex(order).fillna(0)
trp, gep = 100 * tr / tr.sum(), 100 * ge / ge.sum()

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "legend.fontsize": 7, "legend.frameon": False, "savefig.bbox": "tight", "pdf.fonttype": 42})
# ---------------- panel (a): the post-generation substitution scheme, drawn from real fragments
from rdkit.Chem.Draw import rdMolDraw2D
from matplotlib import image as mpimg
FRAG = [("hydroxamate\n(parent ZBG)", "CC(=O)NO"), ("thiol /\nthioester", "CC(=O)S"),
        ("hydrazide", "CC(=O)NN"), ("thio-\nhydroxamate", "CC(=O)SO")]
def frag_png(smi, path, size=(330, 230)):
    m = Chem.MolFromSmiles(smi); d = rdMolDraw2D.MolDraw2DCairo(*size)
    d.drawOptions().addStereoAnnotation = False; d.drawOptions().bondLineWidth = 2
    hit = m.GetSubstructMatch(Chem.MolFromSmarts("C(=O)[N,S,O]"))
    rdMolDraw2D.PrepareAndDrawMolecule(d, m, highlightAtoms=list(hit),
                                       highlightAtomColors={i: (1.0, 0.86, 0.5) for i in hit})
    d.FinishDrawing(); open(path, "wb").write(d.GetDrawingText())
import tempfile
TMP = tempfile.mkdtemp()
fig = plt.figure(figsize=(7.09, 3.05))
gs = fig.add_gridspec(1, 2, width_ratios=[1.18, 1.0], wspace=0.28, left=0.03, right=0.985, top=0.90, bottom=0.14)
gsa = gs[0, 0].subgridspec(2, 3, height_ratios=[1, 1], hspace=0.05, wspace=0.05)
axp = fig.add_subplot(gsa[0, 0]); frag_png(FRAG[0][1], f"{TMP}/f0.png")
axp.imshow(mpimg.imread(f"{TMP}/f0.png")); axp.axis("off"); axp.set_title(FRAG[0][0], fontsize=6.6, pad=1)
axar = fig.add_subplot(gsa[0, 1]); axar.axis("off")
axar.annotate("", xy=(0.95, 0.5), xytext=(0.05, 0.5), xycoords="axes fraction",
              arrowprops=dict(arrowstyle="-|>", lw=1.3, color="#d9822b"))
axar.text(0.5, 0.60, "HSAB-guided\nN / O / S substitution", ha="center", va="bottom", fontsize=6.2, color="#b5661d")
for k, (lab, smi) in enumerate(FRAG[1:]):
    r, c = (0, 2) if k == 0 else (1, k)
    a = fig.add_subplot(gsa[r, c]); frag_png(smi, f"{TMP}/f{k+1}.png")
    a.imshow(mpimg.imread(f"{TMP}/f{k+1}.png")); a.axis("off"); a.set_title(lab, fontsize=6.6, pad=1)
fig.text(0.012, 0.975, "a", fontsize=11, fontweight="bold", va="top")
fig.text(0.545, 0.975, "b", fontsize=11, fontweight="bold", va="top")
ax = fig.add_subplot(gs[0, 1])
y = np.arange(len(order))[::-1]; h = 0.38
ax.barh(y + h / 2, trp.values, height=h, color="#9ec5e8", ec="k", lw=0.5, label=f"Training data ($n$ = {int(tr.sum()):,})")
ax.barh(y - h / 2, gep.values, height=h, color="#f0a05a", ec="k", lw=0.5, label=f"Generated library ($n$ = {int(ge.sum()):,})")
for yy, v in zip(y + h / 2, trp.values):
    if v > 0: ax.text(v + 1.2, yy, f"{v:.1f}%", va="center", fontsize=6.2)
for yy, v in zip(y - h / 2, gep.values):
    if v > 0: ax.text(v + 1.2, yy, f"{v:.1f}%", va="center", fontsize=6.2)
ax.set_yticks(y); ax.set_yticklabels([o.replace("hydroxamic acid", "hydroxamate").replace(" / ", "/") for o in order])
ax.set_xlabel("Share of compounds (%)"); ax.set_xlim(0, 108)
bottom_legend(fig, ax, ncol=2, fontsize=6.8); ax.grid(axis="x", ls=":", lw=0.4, c="0.85"); ax.set_axisbelow(True)
for ext, kw in ((".png", dict(dpi=1200)), (".pdf", {})): fig.savefig(f"{OUT}/Fig3_zbg{ext}", **kw)
print("wrote Fig3_zbg")
