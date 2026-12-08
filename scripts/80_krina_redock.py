"""Re-dock crystal trichostatin A (5EDU chain A) with the KRINA GPU engine into the strictly prepared receptor.
Compares the metal-coordination term ON (--weight_metal -0.6, engine default) vs OFF (0 = stock Vina) over 3 seeds and 2 ligand protonation states.
RMSD is heavy-atom, symmetry-aware, no re-alignment (poses are in the crystal frame).  KRINA's own pass criterion for a re-dock check is RMSD <= 1.0 A (top-ranked)."""
import json, os, subprocess, shutil, numpy as np, gemmi
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from meeko import MoleculePreparation, PDBQTWriterLegacy, PDBQTMolecule, RDKitMolCreate
RDLogger.DisableLog("rdApp.*")
D = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/docking"; W = os.environ.get("KRINA_WORK", "/tmp/krina_hdac6"); ENG = os.environ.get("VINA_GPU_DIR", "")  # set to your AutoDock-Vina-GPU build; pk = json.load(open(f"{D}/receptor/pocket.json"))
SMI = "C[C@H](/C=C(\\C)/C=C/C(=O)NO)C(=O)c1ccc(cc1)N(C)C"
ref = Chem.RemoveHs(AllChem.AssignBondOrdersFromTemplate(Chem.MolFromSmiles(SMI), Chem.MolFromPDBFile(f"{D}/receptor/A_TSA_crystal.pdb")))
def generic(m):
    g = Chem.RWMol(Chem.RemoveHs(m))
    for a in g.GetAtoms(): a.SetFormalCharge(0); a.SetNoImplicit(True); a.SetNumExplicitHs(0); a.SetIsAromatic(False)
    for b in g.GetBonds(): b.SetBondType(Chem.BondType.SINGLE); b.SetIsAromatic(False)
    return g.GetMol()
REFG, REFX = generic(ref), ref.GetConformer().GetPositions(); _z = gemmi.read_structure(f"{D}/receptor/A_zn.pdb")[0]["A"][0][0].pos; ZN = np.array([_z.x, _z.y, _z.z])
def rmsd(m):
    g = generic(m); X = Chem.RemoveHs(m).GetConformer().GetPositions(); best = 1e9
    for mt in REFG.GetSubstructMatches(g, uniquify=False, useChirality=False, maxMatches=10000): best = min(best, float(np.sqrt(((X - REFX[list(mt)]) ** 2).sum(1).mean())))
    return best
def prep(smiles, name):
    m = Chem.AddHs(Chem.MolFromSmiles(smiles)); AllChem.EmbedMolecule(m, AllChem.ETKDGv3(), ); AllChem.MMFFOptimizeMolecule(m, maxIters=2000)
    s, ok, err = PDBQTWriterLegacy.write_string(MoleculePreparation().prepare(m)[0]); assert ok, err
    d = f"{W}/redock_in/{name}"; os.makedirs(d, exist_ok=True); open(f"{d}/{name}.pdbqt", "w").write(s); return d
states = {"neutral": SMI, "anion": SMI.replace("C(=O)NO)", "C(=O)N[O-])")}; res = []
for st, smi in states.items():
    ind = prep(smi, f"TSA_{st}")
    for wm in ("-0.6", "0"):
        for seed in (42, 7, 1234):
            out = f"{W}/redock_out/{st}_wm{wm}_s{seed}"; shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
            cmd = [f"{ENG}/krina-engine", "--receptor", f"{D}/receptor/receptor.pdbqt", "--ligand_directory", ind, "--output_directory", out, "--center_x", str(pk["center"][0]), "--center_y", str(pk["center"][1]),
                   "--center_z", str(pk["center"][2]), "--size_x", "26", "--size_y", "26", "--size_z", "26", "--thread", "8000", "--seed", str(seed), "--weight_metal", wm]
            r = subprocess.run(cmd, cwd=ENG, capture_output=True, text=True); f = [x for x in os.listdir(out) if x.endswith(".pdbqt")]
            if not f: print("FAIL", st, wm, seed, r.stdout[-300:], r.stderr[-300:]); continue
            txt = open(f"{out}/{f[0]}").read(); pm = PDBQTMolecule(txt, is_dlg=False, skip_typing=True); mol = RDKitMolCreate.from_pdbqt_mol(pm)[0]; rm, zd = [], []
            for cid in range(mol.GetNumConformers()):
                p = Chem.Mol(mol); p.RemoveAllConformers(); p.AddConformer(Chem.Conformer(mol.GetConformer(cid)), assignId=True); rm.append(rmsd(p))
                X = p.GetConformer().GetPositions(); idx = [a.GetIdx() for a in p.GetAtoms() if a.GetSymbol() in ("O", "N", "S")]; zd.append(float(np.min(np.linalg.norm(X[idx] - ZN, axis=1))))
            sc = [float(l.split()[3]) for l in txt.splitlines() if l.startswith("REMARK VINA RESULT")]
            res.append(dict(state=st, weight_metal=wm, seed=seed, n_poses=len(rm), top1_rmsd=rm[0], best_rmsd=float(np.min(rm)), best_rank=int(np.argmin(rm)) + 1, n_lt2=int(sum(x < 2 for x in rm)), top1_zn=zd[0], top1_score=sc[0] if sc else None))
json.dump(res, open(f"{D}/redock_TSA_krina.json", "w"), indent=1)
import pandas as pd; R = pd.DataFrame(res); pd.set_option("display.width", 200)
print(R.groupby(["state", "weight_metal"]).agg(top1_rmsd=("top1_rmsd", "mean"), top1_sd=("top1_rmsd", "std"), top1_lt1A=("top1_rmsd", lambda x: int((x < 1).sum())), top1_lt2A=("top1_rmsd", lambda x: int((x < 2).sum())), best_rmsd=("best_rmsd", "mean"), best_lt2A=("best_rmsd", lambda x: int((x < 2).sum())), top1_Zn_dist=("top1_zn", "mean"), n=("seed", "size")).round(2).to_string())
print(R[["state", "weight_metal", "seed", "n_poses", "top1_rmsd", "best_rmsd", "best_rank", "top1_zn", "top1_score"]].round(2).to_string(index=False))
