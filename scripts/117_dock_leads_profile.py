"""Dock the two generated leads (and their hydroxamate parents) with the protocol of the manuscript and produce the numbers that Figs 5 and 6 need:
top-pose Vina score, Zn-donor distances and coordination mode, and a residue-resolved interaction-energy profile computed with Eqs (1)-(2) of the manuscript
(directional hydrogen-bond term and Lennard-Jones 12-6 van der Waals term, AMBER ff14SB-type radii/well depths).
Receptor: the same prepared 5EDU chain A receptor used for the redocking validation; box 16 x 24 x 20 A centred at (17.2, -44.6, 101.7) A, exhaustiveness 20, 20 poses, 5 seeds.
Outputs: docking/leads_poses/<tag>_pose1.pdb (and .sdf), results/lead_docking_profile.json, results/lead_residue_energies.csv
Usage: python scripts/117_dock_leads_profile.py"""
import json, os, numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from meeko import MoleculePreparation, PDBQTWriterLegacy, PDBQTMolecule, RDKitMolCreate
from vina import Vina
import gemmi
RDLogger.DisableLog("rdApp.*")
P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); D = f"{P}/docking"; OUTD = f"{D}/leads_poses"; os.makedirs(OUTD, exist_ok=True)
REC = os.environ.get("USER_REC_ZN0", "docking/receptor/rec_Zn0.pdbqt")                      # receptor of the study protocol (Zn partial charge 0.0)
CENTER, BOX, EXH, NPOSE, SEEDS = [17.2, -44.6, 101.7], [16, 24, 20], 20, 20, [1, 2, 3, 4, 5]
LIG = {"NM1": ("New Molecule 1", "CC(C)(Nc1ncc(C(=O)SO)cc1F)c1ccccc1"),
       "NM2": ("New Molecule 2", "CN1CCc2c(n(Cc3ccc(C(=O)NN)cc3)c3ccccc23)C1"),
       "NM1_parent": ("Hydroxamate parent of NM1", "CC(C)(Nc1ncc(C(=O)NO)cc1F)c1ccccc1"),
       "NM2_parent": ("Tubastatin A (parent of NM2)", "CN1CCc2c(n(Cc3ccc(C(=O)NO)cc3)c3ccccc23)C1")}

# ---------------------------------------------------------------- receptor atoms (with hydrogens) for the energy decomposition
st = gemmi.read_structure(f"{D}/receptor/A_protein_H.pdb"); st.remove_alternative_conformations()
rat = []                                                            # (resname, resseq, atomname, element, xyz)
for ch in st[0]:
    for res in ch:
        for a in res:
            rat.append((res.name, res.seqid.num, a.name, a.element.name.upper(), np.array([a.pos.x, a.pos.y, a.pos.z])))
RX = np.array([a[4] for a in rat]); RE = np.array([a[3] for a in rat]); RLAB = np.array([f"{a[0]}{a[1]}" for a in rat]); RNAME = np.array([a[2] for a in rat])
_z = gemmi.read_structure(f"{D}/receptor/A_zn.pdb")[0]["A"][0][0].pos; ZN = np.array([_z.x, _z.y, _z.z])
LJ = {"C": (1.908, 0.1094), "N": (1.824, 0.1700), "O": (1.6612, 0.2100), "S": (2.0000, 0.2500), "F": (1.75, 0.061),
      "CL": (1.948, 0.265), "BR": (2.22, 0.320), "H": (1.387, 0.0157), "ZN": (1.10, 0.0125), "K": (1.705, 0.00328)}
EPS_HB, R0_HB = 4.0, 2.9                                            # donor...acceptor reference distance (A) of Eq. (1)
POLAR = {"N", "O", "S"}

def residue_energies(lx, le, lmol):
    """Eqs (1)-(2) of the manuscript, ligand heavy atoms vs receptor atoms within 8 A, summed per residue."""
    hb = {}; vdw = {}
    heavy = [i for i, e in enumerate(le) if e != "H"]
    for i in heavy:
        d = np.linalg.norm(RX - lx[i], axis=1); near = np.where(d < 8.0)[0]
        e_i, r_i = LJ.get(le[i], LJ["C"])
        for j in near:
            if RE[j] == "H": continue
            e_j, r_j = LJ.get(RE[j], LJ["C"])
            sig = (e_i + e_j); eps = np.sqrt(r_i * r_j); r = max(d[j], 1.0)
            vdw[RLAB[j]] = vdw.get(RLAB[j], 0.0) + 4 * eps * ((sig / 2 ** (1 / 6) / r) ** 12 - (sig / 2 ** (1 / 6) / r) ** 6)
            if le[i] in POLAR and RE[j] in POLAR and d[j] < 3.6:    # directional H-bond term, angle taken at the acceptor->donor vector vs the C-X bond
                nb = [n.GetIdx() for n in lmol.GetAtomWithIdx(i).GetNeighbors()]
                v1 = RX[j] - lx[i]; v2 = (lx[nb[0]] - lx[i]) if nb else v1
                cos = abs(float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)))
                hb[RLAB[j]] = hb.get(RLAB[j], 0.0) + EPS_HB * (5 * (R0_HB / r) ** 12 - 6 * (R0_HB / r) ** 10) * cos ** 2
    return hb, vdw

res_all, rows = [], []
for tag, (label, smi) in LIG.items():
    m = Chem.AddHs(Chem.MolFromSmiles(smi)); AllChem.EmbedMolecule(m, AllChem.ETKDGv3()); AllChem.MMFFOptimizeMolecule(m, maxIters=2000)
    setup = MoleculePreparation().prepare(m)[0]; pdbqt, ok, err = PDBQTWriterLegacy.write_string(setup); assert ok, err
    per_seed = []
    for sd in SEEDS:
        v = Vina(sf_name="vina", cpu=16, seed=sd); v.set_receptor(REC); v.set_ligand_from_string(pdbqt)
        v.compute_vina_maps(center=CENTER, box_size=BOX); v.dock(exhaustiveness=EXH, n_poses=NPOSE)
        en = v.energies(n_poses=NPOSE); pm = PDBQTMolecule(v.poses(n_poses=NPOSE), is_dlg=False, skip_typing=True)
        mol = RDKitMolCreate.from_pdbqt_mol(pm)[0]
        X = mol.GetConformer(0).GetPositions(); el = [a.GetSymbol().upper() for a in mol.GetAtoms()]
        don = [i for i, e in enumerate(el) if e in POLAR]
        dz = sorted((float(np.linalg.norm(X[i] - ZN)), el[i]) for i in don)
        per_seed.append(dict(seed=sd, score=float(en[0][0]), zn_min=dz[0][0], zn_min_atom=dz[0][1], zn_second=dz[1][0], zn_second_atom=dz[1][1]))
        if sd == SEEDS[0]:
            Chem.MolToPDBFile(mol, f"{OUTD}/{tag}_pose1.pdb", confId=0); Chem.MolToMolFile(mol, f"{OUTD}/{tag}_pose1.sdf", confId=0)
            hb, vdw = residue_energies(X, el, mol)
            for r in sorted(set(hb) | set(vdw), key=lambda k: hb.get(k, 0) + vdw.get(k, 0)):
                rows.append(dict(ligand=tag, residue=r, E_HB=round(hb.get(r, 0.0), 3), E_vdW=round(vdw.get(r, 0.0), 3), E_total=round(hb.get(r, 0.0) + vdw.get(r, 0.0), 3)))
    s = pd.DataFrame(per_seed)
    rec = dict(tag=tag, label=label, smiles=smi, score_mean=round(s.score.mean(), 2), score_sd=round(s.score.std(), 2), score_best=round(s.score.min(), 2),
               zn_min_mean=round(s.zn_min.mean(), 2), zn_min_sd=round(s.zn_min.sd if False else s.zn_min.std(), 2),
               zn_min_atom=s.zn_min_atom.mode()[0], zn_second_mean=round(s.zn_second.mean(), 2), zn_second_atom=s.zn_second_atom.mode()[0],
               bidentate_like=bool((s.zn_second < 3.0).mean() >= 0.5), per_seed=per_seed)
    res_all.append(rec)
    print(f"{label:30s} Vina {rec['score_mean']:+.2f} +/- {rec['score_sd']:.2f} | Zn-{rec['zn_min_atom']} {rec['zn_min_mean']:.2f} +/- {rec['zn_min_sd']:.2f} A | 2nd donor {rec['zn_second_atom']} {rec['zn_second_mean']:.2f} A | bidentate-like {rec['bidentate_like']}", flush=True)
json.dump(res_all, open(f"{P}/results/lead_docking_profile.json", "w"), indent=1)
pd.DataFrame(rows).to_csv(f"{P}/results/lead_residue_energies.csv", index=False)
print("poses written to", OUTD)
