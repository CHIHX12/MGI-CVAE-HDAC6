"""Additional 2D representations for the feature bake-off (HDAC6 curated table + external set).
 ecfp6c : Morgan r=3 count 2048 (already used)      fcfp4c : Morgan r=2 FEATURE-invariant count 2048 (pharmacophoric atom types)
 ap     : atom-pair count 2048                       tt     : topological-torsion count 2048
 maccs  : MACCS keys (167 bits)                      avalon : Avalon count 1024
 erg    : extended reduced graph (315 floats; pharmacophore-node graph)      desc : RDKit 2D descriptors (from HDAC6_features.npz)"""
import os
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator as G, MACCSkeys, rdReducedGraphs
from rdkit.Avalon import pyAvalonTools
RDLogger.DisableLog("rdApp.*")
P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); d = pd.read_csv(f"{P}/data/processed/HDAC6_clean_with_splits82.csv"); e = pd.read_csv(f"{P}/data/processed/HDAC6_external_with_scaffold.csv")
F = np.load(f"{P}/data/processed/HDAC6_features.npz")
gens = dict(ecfp6c=G.GetMorganGenerator(radius=3, fpSize=2048), fcfp4c=G.GetMorganGenerator(radius=2, fpSize=2048, atomInvariantsGenerator=G.GetMorganFeatureAtomInvGen()),
            ap=G.GetAtomPairGenerator(fpSize=2048), tt=G.GetTopologicalTorsionGenerator(fpSize=2048))
def build(smiles):
    out = {k: [] for k in ("ecfp6c", "fcfp4c", "ap", "tt", "maccs", "avalon", "erg")}
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        for k, g in gens.items(): out[k].append(np.minimum(g.GetCountFingerprintAsNumPy(m), 255).astype(np.uint8))
        out["maccs"].append(np.array(list(MACCSkeys.GenMACCSKeys(m)), dtype=np.uint8))
        out["avalon"].append(np.minimum(np.array(list(pyAvalonTools.GetAvalonCountFP(m, nBits=1024)), dtype=np.int32), 255).astype(np.uint8))
        out["erg"].append(np.array(rdReducedGraphs.GetErGFingerprint(m), dtype=np.float32))
    return {k: np.array(v) for k, v in out.items()}
A, B = build(d.smiles), build(e.smiles)
np.savez_compressed(f"{P}/data/processed/HDAC6_features_extra.npz", **{k: v for k, v in A.items()}, **{k + "_ext": v for k, v in B.items()}, desc=F["D"], desc_ext=F["De"], desc_names=F["desc_names"])
print({k: v.shape for k, v in A.items()}, "desc", F["D"].shape)
