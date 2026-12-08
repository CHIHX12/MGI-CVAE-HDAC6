"""Figures 5 and 6 of the manuscript, rebuilt from a reproducible redocking of the two leads and their hydroxamate parents
(same receptor, box and exhaustiveness as the TSA redocking validation; 20 poses, seed 1).
  Fig. 5  (a,b) 2D structures with the ZBG highlighted; (c) Zn-donor distance of every ranked pose; (d) docked pose of each lead in the catalytic pocket
  Fig. 6  residue-resolved interaction energies (Eqs 1-2) of the best-scoring pose and, for leads whose best pose is not zinc-bound, of the best zinc-bound pose
Outputs: response/Fig5_leads.{png,pdf}, response/Fig6_interaction_profile.{png,pdf}, results/lead_pose_table.csv
Usage: python scripts/118_figures_leads.py"""
import os, json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import image as mpimg
import gemmi
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Draw
from rdkit.Chem.Draw import rdMolDraw2D
from meeko import MoleculePreparation, PDBQTWriterLegacy, PDBQTMolecule, RDKitMolCreate
from vina import Vina
RDLogger.DisableLog("rdApp.*")
import sys; sys.path.insert(0, '<PROJECT_ROOT>/scripts')
from figlegend import bottom_legend
P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); D = f"{P}/docking"; OUT = f"{P}/response"; W = f"{D}/leads_poses"; os.makedirs(W, exist_ok=True)
REC = os.environ.get("USER_REC_ZN0", "docking/receptor/rec_Zn0.pdbqt"); CENTER, BOX = [17.2, -44.6, 101.7], [16, 24, 20]
_z = gemmi.read_structure(f"{D}/receptor/A_zn.pdb")[0]["A"][0][0].pos; ZN = np.array([_z.x, _z.y, _z.z])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 9, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "legend.fontsize": 7, "legend.frameon": False, "savefig.bbox": "tight", "pdf.fonttype": 42})
LIG = {"NM1": ("New Molecule 1 (thio-based)", "CC(C)(Nc1ncc(C(=O)SO)cc1F)c1ccccc1", "C(=O)[SX2]"),
       "NM2": ("New Molecule 2 (hydrazide)", "CN1CCc2c(n(Cc3ccc(C(=O)NN)cc3)c3ccccc23)C1", "C(=O)[NX3][NX3]"),
       "NM1p": ("Hydroxamate parent of NM 1", "CC(C)(Nc1ncc(C(=O)NO)cc1F)c1ccccc1", "C(=O)[NX3][OX2]"),
       "TubA": ("Tubastatin A (parent of NM 2)", "CN1CCc2c(n(Cc3ccc(C(=O)NO)cc3)c3ccccc23)C1", "C(=O)[NX3][OX2]")}
# ------------------------------------------------------------------ receptor atoms for Eqs (1)-(2)
st = gemmi.read_structure(f"{D}/receptor/A_protein_H.pdb"); st.remove_alternative_conformations()
rat = [(r.name, r.seqid.num, a.name, a.element.name.upper(), np.array([a.pos.x, a.pos.y, a.pos.z])) for ch in st[0] for r in ch for a in r]
RX = np.array([a[4] for a in rat]); RE = np.array([a[3] for a in rat]); RLAB = np.array([f"{a[0]}{a[1]}" for a in rat])
LJ = {"C": (1.908, 0.1094), "N": (1.824, 0.1700), "O": (1.6612, 0.2100), "S": (2.0, 0.25), "F": (1.75, 0.061), "CL": (1.948, 0.265), "ZN": (1.10, 0.0125), "K": (1.705, 0.00328)}
POLAR = {"N", "O", "S"}; EPS_HB, R0_HB = 4.0, 2.9
def residue_energies(lx, le, mol):
    hb, vdw = {}, {}
    for i, e in enumerate(le):
        if e == "H": continue
        d = np.linalg.norm(RX - lx[i], axis=1); r_i, e_i = LJ.get(e, LJ["C"])
        for j in np.where(d < 8.0)[0]:
            if RE[j] == "H": continue
            r_j, e_j = LJ.get(RE[j], LJ["C"]); sig = (r_i + r_j) / 2 ** (1 / 6); eps = np.sqrt(e_i * e_j); r = max(d[j], 1.0)
            vdw[RLAB[j]] = vdw.get(RLAB[j], 0.0) + 4 * eps * ((sig / r) ** 12 - (sig / r) ** 6)
            if e in POLAR and RE[j] in POLAR and d[j] < 3.6:
                nb = [n.GetIdx() for n in mol.GetAtomWithIdx(i).GetNeighbors()]
                v1 = RX[j] - lx[i]; v2 = (lx[nb[0]] - lx[i]) if nb else v1
                cos = abs(float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)))
                hb[RLAB[j]] = hb.get(RLAB[j], 0.0) + EPS_HB * (5 * (R0_HB / r) ** 12 - 6 * (R0_HB / r) ** 10) * cos ** 2
    return hb, vdw
# ------------------------------------------------------------------ dock, collect poses
rows, prof, poses = [], {}, {}
for tag, (label, smi, _) in LIG.items():
    m = Chem.AddHs(Chem.MolFromSmiles(smi)); AllChem.EmbedMolecule(m, AllChem.ETKDGv3()); AllChem.MMFFOptimizeMolecule(m, maxIters=2000)
    s = MoleculePreparation().prepare(m)[0]; pq, ok, err = PDBQTWriterLegacy.write_string(s); assert ok, err
    v = Vina(sf_name="vina", cpu=16, seed=1, verbosity=0); v.set_receptor(REC); v.set_ligand_from_string(pq)
    v.compute_vina_maps(center=CENTER, box_size=BOX); v.dock(exhaustiveness=20, n_poses=20)
    en = v.energies(n_poses=20); mol = RDKitMolCreate.from_pdbqt_mol(PDBQTMolecule(v.poses(n_poses=20), is_dlg=False, skip_typing=True))[0]
    el = [a.GetSymbol().upper() for a in mol.GetAtoms()]; don = [i for i, e in enumerate(el) if e in POLAR]
    dz = []
    for c in range(mol.GetNumConformers()):
        X = mol.GetConformer(c).GetPositions(); dmin, at = min((float(np.linalg.norm(X[i] - ZN)), el[i]) for i in don)
        dz.append(dmin); rows.append(dict(ligand=tag, label=label, rank=c + 1, vina=round(float(en[c][0]), 2), zn_dist=round(dmin, 2), zn_atom=at))
    dz = np.array(dz); prof[tag] = (np.array([float(e[0]) for e in en]), dz)
    zb = int(np.argmin(np.where(dz < 3.0, np.arange(len(dz)), 999)))if (dz < 3.0).any() else None
    for which, cid in (("top", 0), ("zinc_bound", zb)):
        if cid is None: continue
        X = mol.GetConformer(cid).GetPositions(); hb, vdw = residue_energies(X, el, mol)
        poses[(tag, which)] = dict(rank=cid + 1, vina=float(en[cid][0]), zn=float(dz[cid]), hb=hb, vdw=vdw)
        mm = Chem.Mol(mol); mm.RemoveAllConformers(); mm.AddConformer(Chem.Conformer(mol.GetConformer(cid)), assignId=True)
        Chem.MolToPDBFile(mm, f"{W}/{tag}_{which}.pdb")
pd.DataFrame(rows).to_csv(f"{P}/results/lead_pose_table.csv", index=False)
# ------------------------------------------------------------------ PyMOL renders
def render(tag, which, png):
    import pymol
    from pymol import cmd
    pymol.finish_launching(["pymol", "-qck"]); cmd.reinitialize()
    cmd.load(f"{D}/receptor/receptor_final.pdb", "rec"); cmd.load(f"{W}/{tag}_{which}.pdb", "lig")
    cmd.hide("everything"); cmd.bg_color("white")
    cmd.show("cartoon", "rec"); cmd.color("grey85", "rec"); cmd.set("cartoon_transparency", 0.65)
    cmd.select("pocket", "rec within 5 of lig"); cmd.show("sticks", "pocket and not (name C+N+O and polymer)")
    cmd.color("palecyan", "pocket and elem C")
    cmd.select("zn", "rec and elem Zn"); cmd.show("spheres", "zn"); cmd.set("sphere_scale", 0.45, "zn"); cmd.color("grey40", "zn")
    cmd.show("sticks", "lig"); cmd.color("orange", "lig and elem C"); cmd.util.cnc("lig")
    cmd.distance("dzn", "lig and (elem N+O+S)", "zn", 3.6, mode=0); cmd.color("black", "dzn"); cmd.set("dash_width", 2.0); cmd.hide("labels", "dzn")
    cmd.orient("lig"); cmd.zoom("lig", 4.0); cmd.set("ray_opaque_background", 1); cmd.set("antialias", 2)
    cmd.ray(1920, 1080); cmd.png(png, dpi=1200)
    cmd.delete("all")
for tag, which in (("NM1", "top"), ("NM1", "zinc_bound"), ("NM2", "top")):
    if not os.path.exists(f"{W}/{tag}_{which}.png"):
        try: render(tag, which, f"{W}/{tag}_{which}.png")
        except Exception as e: print("pymol render failed", tag, e)
    else: print("using existing render", tag, which)
# ------------------------------------------------------------------ Fig. 5
def draw2d(smi, patt, png, size=(900, 620)):
    m = Chem.MolFromSmiles(smi); AllChem.Compute2DCoords(m)
    hit = m.GetSubstructMatch(Chem.MolFromSmarts(patt))
    d = rdMolDraw2D.MolDraw2DCairo(*size); d.drawOptions().addStereoAnnotation = False
    rdMolDraw2D.PrepareAndDrawMolecule(d, m, highlightAtoms=list(hit), highlightAtomColors={i: (1.0, 0.85, 0.45) for i in hit})
    d.FinishDrawing(); open(png, "wb").write(d.GetDrawingText())
for tag in ("NM1", "NM2"): draw2d(LIG[tag][1], LIG[tag][2], f"{W}/{tag}_2d.png")
fig = plt.figure(figsize=(7.09, 4.9))
gs = fig.add_gridspec(2, 3, width_ratios=[0.92, 1.28, 1.18], height_ratios=[1, 1], wspace=0.40, hspace=0.42,
                      left=0.055, right=0.985, top=0.90, bottom=0.10)
def lab(ax, letter):
    """bold panel letter just outside the top-left corner of the axes, never on top of the title"""
    ax.annotate(letter, xy=(0, 1), xycoords="axes fraction", xytext=(-2, 16), textcoords="offset points",
                fontsize=11, fontweight="bold", va="bottom", ha="left", annotation_clip=False)
for k, tag in enumerate(("NM1", "NM2")):
    ax = fig.add_subplot(gs[k, 0]); ax.imshow(mpimg.imread(f"{W}/{tag}_2d.png")); ax.axis("off")
    ax.set_title(("New Molecule 1" if tag == "NM1" else "New Molecule 2"), loc="center", fontsize=7.5, pad=4); lab(ax, "ab"[k])
    ax2 = fig.add_subplot(gs[k, 1])
    img = f"{W}/{tag}_top.png"
    if os.path.exists(img): ax2.imshow(mpimg.imread(img))
    else: ax2.text(.5, .5, "pose render unavailable", ha="center", va="center")
    ax2.axis("off")
    ax2.set_title("Best pose: no Zn contact" if tag == "NM1" else "Best pose: Zn-bound",
                  loc="center", fontsize=7.5, pad=4)
    lab(ax2, "cd"[k])
ax = fig.add_subplot(gs[:, 2])
cols = {"NM1": "#e67e22", "NM2": "#2980b9", "NM1p": "#c0392b", "TubA": "#27ae60"}
mk = {"NM1": "o", "NM2": "s", "NM1p": "^", "TubA": "D"}
for tag, (sc, dz) in prof.items():
    ax.scatter(np.arange(1, len(dz) + 1), dz, s=16, c=cols[tag], marker=mk[tag], label=LIG[tag][0].split(" (")[0], zorder=3, ec="k", lw=0.3, alpha=0.9)
ax.axhspan(0, 3.0, color="#dff0d8", zorder=0)
ax.text(20.4, 0.45, "zinc-coordinating (< 3 \u00c5)", fontsize=6.5, ha="right", color="#1e6b2f")
ax.set_xlabel("Pose rank (by Vina score)"); ax.set_ylabel("Shortest ligand N/O/S\u2013Zn$^{2+}$ distance (\u00c5)", labelpad=2)
ax.set_xlim(0.3, 20.7); ax.set_ylim(0, 13); _h, _l = ax.get_legend_handles_labels()
bottom_legend(fig, list(fig.axes), _h, _l, ncol=4, fontsize=7)
ax.grid(ls=":", lw=0.4, c="0.85"); lab(ax, "e")
for ext, kw in ((".png", dict(dpi=1200)), (".pdf", {})): fig.savefig(f"{OUT}/Fig5_leads{ext}", **kw)
plt.close(fig); print("wrote Fig5_leads")
# ------------------------------------------------------------------ Fig. 6
sel = [("NM1", "top"), ("NM1", "zinc_bound"), ("NM2", "top")]
sel = [s for s in sel if s in poses]
fig, axes = plt.subplots(1, len(sel), figsize=(2.55 * len(sel), 3.3), sharey=False)
axes = np.atleast_1d(axes)
for ax, (tag, which), letter in zip(axes, sel, "abcd"):
    p = poses[(tag, which)]; keys = sorted(set(p["hb"]) | set(p["vdw"]), key=lambda k: p["hb"].get(k, 0) + p["vdw"].get(k, 0))[:8][::-1]
    yy = np.arange(len(keys))
    ax.barh(yy, [p["vdw"].get(k, 0) for k in keys], color="#5b8ff9", ec="k", lw=0.4, label="$E_\\mathrm{vdW}$ (Eq. 2)")
    ax.barh(yy, [p["hb"].get(k, 0) for k in keys], left=[p["vdw"].get(k, 0) for k in keys], color="#e8684a", ec="k", lw=0.4, label="$E_\\mathrm{HB}$ (Eq. 1)")
    ax.set_yticks(yy); ax.set_yticklabels(keys, fontsize=7)
    short = ("New Molecule 1" if tag == "NM1" else "New Molecule 2") + ("\nbest-scoring pose" if which == "top" else "\nbest zinc-bound pose")
    ax.set_title(short, loc="center", fontsize=7.4, pad=4); lab(ax, letter)
    ax.text(0.03, 0.03, f"rank {p['rank']}/20\nVina {p['vina']:.2f} kcal mol$^{{-1}}$\nZn–donor {p['zn']:.2f} Å",
            transform=ax.transAxes, fontsize=6.3, va="bottom", ha="left")
    ax.axvline(0, c="k", lw=0.6); ax.set_xlabel("Interaction energy (kcal mol$^{-1}$)")
bottom_legend(fig, list(axes), ncol=2, fontsize=7)
fig.tight_layout(w_pad=1.6)
for ext, kw in ((".png", dict(dpi=1200)), (".pdf", {})): fig.savefig(f"{OUT}/Fig6_interaction_profile{ext}", **kw)
plt.close(fig); print("wrote Fig6_interaction_profile")
print(pd.DataFrame([dict(ligand=t, pose=w, rank=p["rank"], vina=round(p["vina"], 2), zn=round(p["zn"], 2)) for (t, w), p in poses.items()]).to_string(index=False))
