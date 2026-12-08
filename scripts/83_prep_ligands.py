"""Strict ligand preparation for the KRINA GPU screen (one PDBQT per ligand-isomer, written to local disk $KRINA_WORK/ligs).
 standardised neutral parent -> ionisation at pH 7.4 (Dimorphite-DL; hydroxamic acid stays neutral) -> unspecified stereocentres enumerated (<=2 isomers, seeded)
 -> Hs, ETKDGv3 + MMFF94 -> Meeko PDBQT (Gasteiger).   Names: c<i>_i<k> (ChEMBL curated table row i), e<i>_i<k> (external set row i)."""
import os, sys, hashlib, json, numpy as np, pandas as pd
from multiprocessing import Pool
P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); OUT = os.environ.get("KRINA_WORK", "/tmp/krina_hdac6") + "/ligs"; os.makedirs(OUT, exist_ok=True)
def work(a):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem
    from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions
    from meeko import MoleculePreparation, PDBQTWriterLegacy
    import dimorphite_dl
    RDLogger.DisableLog("rdApp.*"); lid, smi = a; rec = dict(id=lid, n=0, smiles_in=smi)
    try:
        try: prot = dimorphite_dl.protonate_smiles(smi, ph_min=7.4, ph_max=7.4, precision=0.5, max_variants=4)[0]
        except Exception: prot = smi
        rec["smiles_pH74"] = prot; m0 = Chem.MolFromSmiles(prot)
        opts = StereoEnumerationOptions(onlyUnassigned=True, unique=True, maxIsomers=2, rand=int(hashlib.md5(lid.encode()).hexdigest()[:6], 16), tryEmbedding=False)
        for k, iso in enumerate(list(EnumerateStereoisomers(m0, options=opts)) or [m0]):
            mh = Chem.AddHs(iso)
            if AllChem.EmbedMolecule(mh, AllChem.ETKDGv3()) != 0 and AllChem.EmbedMolecule(mh, useRandomCoords=True, randomSeed=7) != 0: continue
            try: AllChem.MMFFOptimizeMolecule(mh, maxIters=2000)
            except Exception: pass
            s, ok, err = PDBQTWriterLegacy.write_string(MoleculePreparation().prepare(mh)[0])
            if ok: open(f"{OUT}/{lid}_i{k}.pdbqt", "w").write(s); rec["n"] += 1
    except Exception as e: rec["err"] = f"{type(e).__name__}:{str(e)[:80]}"
    return rec
if __name__ == "__main__":
    d = pd.read_csv(f"{P}/data/processed/HDAC6_clean_with_splits82.csv"); e = pd.read_csv(f"{P}/data/processed/HDAC6_external_with_scaffold.csv")
    jobs = [(f"c{i}", s) for i, s in enumerate(d.smiles)] + [(f"e{i}", s) for i, s in enumerate(e.smiles)]
    with Pool(28) as pool: res = pool.map(work, jobs, chunksize=20)
    json.dump(res, open(os.environ.get("KRINA_WORK", "/tmp/krina_hdac6") + "/prep_report.json", "w")); n = np.array([r["n"] for r in res])
    print("ligands", len(res), "| with >=1 PDBQT", int((n > 0).sum()), "| PDBQT files", int(n.sum()), "| failed", int((n == 0).sum()), "| errors", sum("err" in r for r in res))
