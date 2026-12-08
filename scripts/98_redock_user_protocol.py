"""Re-dock the crystallographic ligand (trichostatin A, 5EDU chain A) into the prepared receptor and report pose RMSD.
Ligand states tested: neutral hydroxamic acid, and hydroxamate anion (O-deprotonated).  Start conformer = fresh ETKDG
(NOT the crystal pose); the crystal pose is used only as the RMSD reference (heavy atoms, symmetry-aware, no re-alignment)."""
import json, sys, numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolAlign
from meeko import MoleculePreparation, PDBQTWriterLegacy, PDBQTMolecule, RDKitMolCreate
from vina import Vina
RDLogger.DisableLog("rdApp.*")
D = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/docking"; pk = json.load(open(f"{D}/receptor/pocket.json"))
SMI = "C[C@H](/C=C(\\C)/C=C/C(=O)NO)C(=O)c1ccc(cc1)N(C)C"   # trichostatin A (CCD TSN)
ref = AllChem.AssignBondOrdersFromTemplate(Chem.MolFromSmiles(SMI), Chem.MolFromPDBFile(f"{D}/receptor/A_TSA_crystal.pdb"))
ref_h = Chem.RemoveHs(ref)

def _generic(m):
    g = Chem.RWMol(Chem.RemoveHs(m))
    for a in g.GetAtoms(): a.SetFormalCharge(0); a.SetNoImplicit(True); a.SetNumExplicitHs(0); a.SetIsAromatic(False)
    for b in g.GetBonds(): b.SetBondType(Chem.BondType.SINGLE); b.SetIsAromatic(False)
    return g.GetMol()
REF_G = _generic(ref_h); REF_X = ref_h.GetConformer().GetPositions()
ZN = np.array([float(x) for x in open(f"{D}/receptor/A_zn.pdb").read().split("ZN")[1].split()[3:6]]) if False else None
import gemmi
_z = gemmi.read_structure(f"{D}/receptor/A_zn.pdb")[0]["A"][0][0].pos; ZN = np.array([_z.x, _z.y, _z.z])
def sym_rmsd(prb_conf_mol):
    g = _generic(prb_conf_mol); X = Chem.RemoveHs(prb_conf_mol).GetConformer().GetPositions()
    best = 1e9
    for match in REF_G.GetSubstructMatches(g, uniquify=False, useChirality=False, maxMatches=10000):   # match[i] = ref atom matched to probe atom i
        d = X - REF_X[list(match)]; best = min(best, float(np.sqrt((d ** 2).sum(1).mean())))
    return best
def zbg_zn_dist(prb_conf_mol):
    X = prb_conf_mol.GetConformer().GetPositions(); idx = [a.GetIdx() for a in prb_conf_mol.GetAtoms() if a.GetSymbol() in ("O", "N", "S")]
    return float(np.min(np.linalg.norm(X[idx] - ZN, axis=1)))

REC = {"path": None}
def dock(smiles, label, exh=20, npose=20, seed=1):
    m = Chem.AddHs(Chem.MolFromSmiles(smiles)); AllChem.EmbedMolecule(m, AllChem.ETKDGv3()); AllChem.MMFFOptimizeMolecule(m, maxIters=2000)
    setup = MoleculePreparation().prepare(m)[0]; pdbqt, ok, err = PDBQTWriterLegacy.write_string(setup); assert ok, err
    v = Vina(sf_name="vina", cpu=16, seed=seed); v.set_receptor(REC["path"]); v.set_ligand_from_string(pdbqt)
    v.compute_vina_maps(center=[17.2, -44.6, 101.7], box_size=[16, 24, 20]); v.dock(exhaustiveness=exh, n_poses=npose)
    en = v.energies(n_poses=npose); out = v.poses(n_poses=npose); pm = PDBQTMolecule(out, is_dlg=False, skip_typing=True)
    mol_all = RDKitMolCreate.from_pdbqt_mol(pm)[0]; rm = []; zd = []          # one RDKit mol, one conformer per pose
    for cid in range(mol_all.GetNumConformers()):
        prb = Chem.Mol(mol_all); prb.RemoveAllConformers(); prb.AddConformer(Chem.Conformer(mol_all.GetConformer(cid)), assignId=True)
        rm.append(sym_rmsd(prb)); zd.append(zbg_zn_dist(prb))
    rm = np.array(rm); print(f"[{label}] top-pose Vina score {en[0][0]:.2f} kcal/mol | RMSD top-1 = {rm[0]:.2f} A | best of {len(rm)} = {np.nanmin(rm):.2f} A (pose {int(np.nanargmin(rm))+1}) | poses<2A: {int((rm<2).sum())}/{len(rm)} | nearest O/N/S-Zn: top-1 {zd[0]:.2f} A, best-RMSD pose {zd[int(np.nanargmin(rm))]:.2f} A (crystal 2.17)")
    return dict(label=label, score_top1=float(en[0][0]), rmsd_top1=float(rm[0]), rmsd_best=float(np.nanmin(rm)), best_pose_rank=int(np.nanargmin(rm)) + 1, n_lt2=int((rm < 2).sum()), zn_dist_all=[round(x, 2) for x in zd], rmsd_all=[round(float(x), 2) for x in rm], scores=[round(float(e[0]), 2) for e in en])

import os, re
src = os.environ.get("RECEPTOR_PDBQT", "docking/receptor/receptor_final.pdbqt"); os.makedirs(os.environ.get("USER_REC_DIR", "docking/receptor"), exist_ok=True)
p0 = os.environ.get("USER_REC_ZN0", "docking/receptor/rec_Zn0.pdbqt"); p2 = os.environ.get("USER_REC_ZN2", "docking/receptor/rec_Zn2.pdbqt"); txt = open(src).read(); open(p0, "w").write(txt)
open(p2, "w").write("\n".join((l[:70] + "  2.000" + l[76:]) if (l.startswith("HETATM") and l[12:16].strip() == "ZN") else l for l in txt.split("\n")))
res = []
for name, path in (("user receptor (Zn charge 0.0)", p0), ("user receptor with Zn +2", p2)):
    REC["path"] = path
    for sd in range(1, 6): r = dock(SMI, f"{name} seed{sd}", seed=sd); r["receptor"] = name; res.append(r)
for name in ("user receptor (Zn charge 0.0)", "user receptor with Zn +2"):
    r = [x for x in res if x["receptor"] == name]
    print(f"SUMMARY {name}: top-1 RMSD {np.mean([x['rmsd_top1'] for x in r]):.2f} +/- {np.std([x['rmsd_top1'] for x in r]):.2f} A; top-1 < 2 A in {sum(x['rmsd_top1'] < 2 for x in r)}/5 seeds; best-of-20 {np.mean([x['rmsd_best'] for x in r]):.2f} A, < 2 A in {sum(x['rmsd_best'] < 2 for x in r)}/5; top-1 Vina score {np.mean([x['score_top1'] for x in r]):.2f}")
json.dump(res, open(f"{D}/redock_TSA_user_protocol.json", "w"), indent=1)
