"""MiniMol (graphcore-research, GINE, 10 M parameters, pre-trained on >3,300 biological/quantum tasks, ~6 M molecules): 512-d fingerprints for the HDAC6 set, external set and unlabeled pool.
No HDAC label information is used (frozen).  Run with /root/mm_venv/bin/python."""
import os
import numpy as np, pandas as pd, torch
from minimol import Minimol
P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/data/processed"; m = Minimol()
def emb(smiles):
    out = m(list(smiles)); assert len(out) == len(smiles)
    return np.stack([o.cpu().numpy() if o is not None else np.full(512, np.nan, np.float32) for o in out]).astype(np.float32)
d = pd.read_csv(f"{P}/HDAC6_clean_with_splits82.csv"); e = pd.read_csv(f"{P}/HDAC6_external_with_scaffold.csv")
A, B = emb(d.smiles.values), emb(e.smiles.values); print("nan rows:", int(np.isnan(A).any(1).sum()), int(np.isnan(B).any(1).sum()), A.shape, B.shape)
np.savez_compressed(f"{P}/HDAC6_features_minimol.npz", minimol=A, minimol_ext=B)
