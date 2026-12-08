"""Features for the UNLABELLED pool used by self-training: compounds that have an isoform label but no HDAC6 label (same set/order as in 31_multitask_82.py).
All feature blocks are built exactly as for the HDAC6 table (descriptor imputation/clipping statistics are taken from the HDAC6 table, label-free)."""
import os
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator as G, MACCSkeys, rdReducedGraphs
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Avalon import pyAvalonTools
RDLogger.DisableLog("rdApp.*")
P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); PR = f"{P}/data/processed"
h6 = pd.read_csv(f"{PR}/HDAC6_clean_with_splits82.csv"); iso = {n: pd.read_csv(f"{PR}/{n}_clean.csv") for n in ["HDAC1", "HDAC2", "HDAC3", "HDAC8", "HDAC10"]}
ext = pd.read_csv(f"{PR}/HDAC6_external_bindingdb_clean.csv")
pool = pd.concat([d[["parent", "smiles", "year"]] for d in iso.values()]).sort_values("year").drop_duplicates("parent")
pool = pool[~pool.parent.isin(set(h6.parent)) & ~pool.parent.isin(set(ext.parent))].copy()
yr = pd.concat([d[["parent", "year"]] for d in iso.values()]).groupby("parent").year.min(); pool["year"] = pool.parent.map(yr)
pool["scaffold"] = [MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(s), includeChirality=False) for s in pool.smiles]; pool = pool.reset_index(drop=True)
FX = np.load(f"{PR}/HDAC6_features.npz", allow_pickle=True); names_keep = list(FX["desc_names"]); allnames = [n for n, _ in Descriptors.descList]
def raw_desc(smiles):
    out = []
    for s in smiles:
        m = Chem.MolFromSmiles(s); r = []
        for n, f in Descriptors.descList:
            try: r.append(f(m))
            except Exception: r.append(np.nan)
        out.append(r)
    D = np.array(out, float); D[~np.isfinite(D)] = np.nan; return D
Dh = raw_desc(h6.smiles); med = np.nanmedian(Dh, 0); Dh = np.where(np.isnan(Dh), med, Dh); lo, hi = np.percentile(Dh, 0.5, 0), np.percentile(Dh, 99.5, 0)
cols = [allnames.index(n) for n in names_keep]
Dp = raw_desc(pool.smiles); Dp = np.clip(np.where(np.isnan(Dp), med, Dp), lo, hi)[:, cols]
chk = np.clip(Dh, lo, hi)[:, cols]; print("descriptor pipeline reproduces stored HDAC6 block:", bool(np.allclose(chk, FX["D"], atol=1e-4, rtol=1e-4)), chk.shape, FX["D"].shape)
gens = dict(ecfp6c=G.GetMorganGenerator(radius=3, fpSize=2048), fcfp4c=G.GetMorganGenerator(radius=2, fpSize=2048, atomInvariantsGenerator=G.GetMorganFeatureAtomInvGen()),
            ap=G.GetAtomPairGenerator(fpSize=2048), tt=G.GetTopologicalTorsionGenerator(fpSize=2048))
out = {k: [] for k in ("ecfp6c", "fcfp4c", "ap", "tt", "maccs", "avalon", "erg")}
for s in pool.smiles:
    m = Chem.MolFromSmiles(s)
    for k, g in gens.items(): out[k].append(np.minimum(g.GetCountFingerprintAsNumPy(m), 255).astype(np.uint8))
    out["maccs"].append(np.array(list(MACCSkeys.GenMACCSKeys(m)), dtype=np.uint8)); out["avalon"].append(np.minimum(np.array(list(pyAvalonTools.GetAvalonCountFP(m, nBits=1024)), dtype=np.int32), 255).astype(np.uint8))
    out["erg"].append(np.array(rdReducedGraphs.GetErGFingerprint(m), dtype=np.float32))
np.savez_compressed(f"{PR}/HDAC6_pool_features.npz", desc=Dp, **{k: np.array(v) for k, v in out.items()}); pool.to_csv(f"{PR}/HDAC6_pool.csv", index=False)
print("pool compounds:", len(pool), "| year range", int(pool.year.min()), int(pool.year.max()), "| unique scaffolds", pool.scaffold.nunique())
