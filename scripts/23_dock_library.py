"""Dock every curated ligand (5,810 ChEMBL + 1,425 external) into the prepared 5EDU receptor and extract an
interaction-ENERGY fingerprint from the docked pose.  Resumable (docking/out/dock_features.jsonl).

Ligand preparation (strict):
  1. standardised neutral parent SMILES (02_clean.py)  ->  ionisation state at pH 7.4 with Dimorphite-DL (first variant; hydroxamic acid stays neutral)
  2. unspecified stereocentres enumerated (<= 4 isomers, seeded); each isomer docked, best Vina score kept
  3. Hs added, ETKDGv3 conformer + MMFF94 minimisation; Meeko PDBQT (Gasteiger charges)
Docking: AutoDock Vina 1.2.7 (vina scoring), 26 A cubic box on the crystal-TSA centroid, exhaustiveness 8, 8 poses, seed 1.
Pose features (top-1 pose unless stated):
  vdw_R*, ele_R*  : per-residue AutoDock-type 12-6 vdW and Coulomb (Mehler-Solmajer distance-dependent dielectric) energy to each of the 24 pocket residues
  cnt_R*          : number of ligand atoms within 4.5 A of each pocket residue
  hb_*            : ligand-receptor H-bond counts (H...acceptor <= 2.5 A): total + to His610/His611/Asp649/Asp742/Tyr782
  arom_F620/F680  : aromatic ligand carbons within 4.5 A of Phe620/Phe680 ring atoms
  zn_*            : nearest ligand O/N/S to Zn, n donor atoms < 2.6 A, Zn-ligand Coulomb, best Zn distance over top-5 poses
  vina_*          : top-1 score, mean top-3 score, best score among top-5 poses that coordinate Zn (<2.8 A)
Usage: python 23_dock_library.py [N_LIGANDS_FOR_PILOT]
"""
import sys, os, json, time, hashlib, numpy as np, pandas as pd
from multiprocessing import Pool
P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); D = f"{P}/docking"; OUTF = f"{D}/out/dock_features.jsonl"
POCKET = json.load(open(f"{D}/receptor/pocket.json")); BOX = (POCKET["center"], POCKET["size"])
PRES = [(int(''.join(c for c in r if c.isdigit())), ''.join(c for c in r if c.isalpha())) for r in POCKET["pocket_residues"]]
KEYRES = {610: "H610", 611: "H611", 649: "D649", 742: "D742", 782: "Y782"}
# AutoDock4 radii (Rii) and well depths (eps) by atom type
RII = dict(C=4.0, A=4.0, N=3.5, NA=3.5, OA=3.2, SA=4.0, S=4.0, HD=2.0, H=2.0, F=3.09, Cl=4.09, Br=4.33, I=4.72, P=4.2, Zn=1.48, B=3.84, Si=4.1, Se=4.0, NS=3.5, OS=3.2)
EPS = dict(C=.15, A=.15, N=.16, NA=.16, OA=.2, SA=.2, S=.2, HD=.02, H=.02, F=.08, Cl=.276, Br=.389, I=.55, P=.2, Zn=.55, B=.15, Si=.2, Se=.29, NS=.16, OS=.2)
ACC = {"OA", "NA", "SA", "OS", "NS"}; DONH = {"HD"}


def parse_pdbqt_atoms(lines):
    out = []
    for ln in lines:
        if ln.startswith(("ATOM", "HETATM")):
            out.append(dict(name=ln[12:16].strip(), res=ln[17:20].strip(), num=int(ln[22:26]), xyz=(float(ln[30:38]), float(ln[38:46]), float(ln[46:54])), q=float(ln[70:76]), t=ln[77:79].strip()))
    return out

_REC = None
def receptor():
    global _REC
    if _REC is None:
        a = parse_pdbqt_atoms(open(f"{D}/receptor/receptor.pdbqt").read().splitlines())
        X = np.array([x["xyz"] for x in a]); q = np.array([x["q"] for x in a]); t = [x["t"] for x in a]
        rid = np.array([x["num"] for x in a]); rname = np.array([x["res"] for x in a])
        zi = [i for i, x in enumerate(a) if x["t"] == "Zn"][0]
        near = np.where(np.linalg.norm(X - np.array(BOX[0]), axis=1) < 22)[0]   # speed: only atoms near the pocket
        _REC = dict(X=X[near], q=q[near], t=[t[i] for i in near], rid=rid[near], rname=rname[near], Zn=X[zi], zq=q[zi],
                    rii=np.array([RII.get(t[i], 4.0) for i in near]), eps=np.array([EPS.get(t[i], .15) for i in near]),
                    is_acc=np.array([t[i] in ACC for i in near]), is_hd=np.array([t[i] == "HD" for i in near]),
                    atom_names=[a[i]["name"] for i in near])
    return _REC


def eps_r(r):    # Mehler-Solmajer sigmoidal dielectric (as in AutoDock4)
    A, B, lam, k = -8.5525, 78.4 + 8.5525, 0.003627, 7.7839
    return A + B / (1 + k * np.exp(-lam * B * r))


def pose_features(lines, ligtypes_hint=None):
    R = receptor(); at = parse_pdbqt_atoms(lines); L = np.array([x["xyz"] for x in at]); q = np.array([x["q"] for x in at]); t = [x["t"] for x in at]
    d = np.linalg.norm(L[:, None, :] - R["X"][None, :, :], axis=2)                       # ligand x receptor distances
    rl = np.array([RII.get(x, 4.0) for x in t]); el = np.array([EPS.get(x, .15) for x in t])
    Rij = (rl[:, None] + R["rii"][None, :]) / 2; Eij = np.sqrt(el[:, None] * R["eps"][None, :]); rr = np.maximum(d, 0.5)
    vdw = np.where(d < 8, np.clip(Eij * ((Rij / rr) ** 12 - 2 * (Rij / rr) ** 6), -5, 5), 0.0)
    ele = np.where(d < 8, 332.0 * q[:, None] * R["q"][None, :] / (eps_r(rr) * rr), 0.0)
    f = {}
    for n, nm in PRES:
        m = R["rid"] == n
        f[f"vdw_{nm}{n}"] = float(vdw[:, m].sum()); f[f"ele_{nm}{n}"] = float(ele[:, m].sum()); f[f"cnt_{nm}{n}"] = float((d[:, m] < 4.5).any(axis=1).sum())
    f["vdw_total"] = float(vdw.sum()); f["ele_total"] = float(ele.sum())
    # H-bonds: ligand HD ... receptor acceptor, receptor HD ... ligand acceptor (H...A <= 2.5 A)
    lh = np.array([x == "HD" for x in t]); la = np.array([x in ACC for x in t])
    hb = (d[lh][:, R["is_acc"]] <= 2.5) if lh.any() else np.zeros((0, R["is_acc"].sum()), bool)
    hb2 = (d[la][:, R["is_hd"]] <= 2.5) if la.any() else np.zeros((0, R["is_hd"].sum()), bool)
    rid_acc, rid_hd = R["rid"][R["is_acc"]], R["rid"][R["is_hd"]]
    f["hb_total"] = float(hb.sum() + hb2.sum())
    for n, nm in KEYRES.items(): f[f"hb_{nm}"] = float(hb[:, rid_acc == n].sum() + hb2[:, rid_hd == n].sum()) if hb.size or hb2.size else 0.0
    # aromatic stacking contacts with Phe620 / Phe680 (ligand aromatic C 'A' near ring atoms)
    lar = np.array([x == "A" for x in t])
    for n, nm in ((620, "F620"), (680, "F680")):
        ring = np.array([(i in range(len(R["X"]))) and R["rid"][i] == n and R["atom_names"][i] in ("CG", "CD1", "CD2", "CE1", "CE2", "CZ") for i in range(len(R["X"]))])
        f[f"arom_{nm}"] = float((d[lar][:, ring] < 4.5).any(axis=1).sum()) if lar.any() and ring.any() else 0.0
    # zinc geometry
    dz = np.linalg.norm(L - R["Zn"], axis=1); don = np.array([x in ("OA", "NA", "SA", "N", "S") for x in t])
    f["zn_min_dist"] = float(dz[don].min()) if don.any() else 9.9
    f["zn_n_donors_lt26"] = float((dz[don] < 2.6).sum()) if don.any() else 0.0
    f["zn_n_atoms_lt35"] = float((dz < 3.5).sum()); f["zn_elec"] = float((332.0 * q * R["zq"] / (eps_r(np.maximum(dz, .5)) * np.maximum(dz, .5))).sum())
    f["n_lig_atoms"] = float(len(at)); f["n_contact_atoms_4A"] = float((d < 4.0).any(axis=1).sum())
    return f


def dock_one(args):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem
    from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions
    from meeko import MoleculePreparation, PDBQTWriterLegacy
    from vina import Vina
    import dimorphite_dl
    RDLogger.DisableLog("rdApp.*"); lid, smi = args; res = dict(id=lid, status="fail", smiles_in=smi)
    try:
        try: prot = dimorphite_dl.protonate_smiles(smi, ph_min=7.4, ph_max=7.4, precision=0.5, max_variants=4)[0]
        except Exception: prot = smi
        res["smiles_pH74"] = prot; m0 = Chem.MolFromSmiles(prot)
        opts = StereoEnumerationOptions(onlyUnassigned=True, unique=True, maxIsomers=int(os.environ.get("MAXISO", "4")), rand=int(hashlib.md5(lid.encode()).hexdigest()[:6], 16), tryEmbedding=False)
        isos = list(EnumerateStereoisomers(m0, options=opts)) or [m0]; res["n_isomers"] = len(isos); best = None
        v = Vina(sf_name="vina", cpu=1, seed=1, verbosity=0); v.set_receptor(f"{D}/receptor/receptor.pdbqt"); v.compute_vina_maps(center=BOX[0], box_size=BOX[1])
        for k, iso in enumerate(isos):
            mh = Chem.AddHs(iso)
            if AllChem.EmbedMolecule(mh, AllChem.ETKDGv3(), ) != 0 and AllChem.EmbedMolecule(mh, useRandomCoords=True, randomSeed=7) != 0: continue
            try: AllChem.MMFFOptimizeMolecule(mh, maxIters=2000)
            except Exception: pass
            setups = MoleculePreparation().prepare(mh); pdbqt, ok, err = PDBQTWriterLegacy.write_string(setups[0])
            if not ok: continue
            v.set_ligand_from_string(pdbqt); v.dock(exhaustiveness=int(os.environ.get("EXH", "8")), n_poses=8); en = v.energies(n_poses=8)[:, 0]; poses = v.poses(n_poses=8)
            if best is None or en[0] < best[0][0]: best = (en, poses, k)
        if best is None: res["status"] = "no_3d_or_prep_fail"; return res
        en, poses, k = best; blocks = [b for b in poses.split("ENDMDL") if "ATOM" in b or "HETATM" in b]
        feats = [pose_features(b.splitlines()) for b in blocks[:5]]
        f = dict(feats[0]); f["vina_top1"] = float(en[0]); f["vina_mean_top3"] = float(np.mean(en[:3])); f["vina_gap_1_2"] = float(en[1] - en[0]) if len(en) > 1 else 0.0
        zc = [(en[i], feats[i]["zn_min_dist"]) for i in range(len(feats)) if feats[i]["zn_min_dist"] < 2.8]
        f["vina_best_zn_coord"] = float(min(e for e, _ in zc)) if zc else float("nan"); f["n_zn_coord_poses_top5"] = float(len(zc))
        f["zn_min_dist_top5"] = float(min(x["zn_min_dist"] for x in feats)); f["chosen_isomer"] = k
        res.update(status="ok", feat=f, pose_top1=blocks[0][:6000])
    except Exception as e:
        res["status"] = f"error:{type(e).__name__}:{str(e)[:80]}"
    return res


if __name__ == "__main__":
    nlim = int(sys.argv[1]) if len(sys.argv) > 1 else None
    d = pd.read_csv(f"{P}/data/processed/HDAC6_clean_with_splits82.csv"); e = pd.read_csv(f"{P}/data/processed/HDAC6_external_with_scaffold.csv")
    jobs = [(f"c{i}", s) for i, s in enumerate(d.smiles)] + [(f"e{i}", s) for i, s in enumerate(e.smiles)]
    if nlim: rng = np.random.RandomState(0); jobs = [jobs[i] for i in rng.choice(len(jobs), nlim, replace=False)]
    done = set()
    if os.path.exists(OUTF): done = {json.loads(l)["id"] for l in open(OUTF)}
    todo = [j for j in jobs if j[0] not in done]; print(f"{len(jobs)} ligands, {len(done)} done, {len(todo)} to do", flush=True)
    t0 = time.time(); n = 0
    with Pool(int(os.environ.get("NPROC", "24"))) as pool, open(OUTF, "a") as fo:
        for r in pool.imap_unordered(dock_one, todo, chunksize=1):
            fo.write(json.dumps(r) + "\n"); fo.flush(); n += 1
            if n % 50 == 0: print(f"{n}/{len(todo)}  {time.time()-t0:.0f}s  ({(time.time()-t0)/n:.1f}s per ligand wall)", flush=True)
    print("finished", time.time() - t0)
