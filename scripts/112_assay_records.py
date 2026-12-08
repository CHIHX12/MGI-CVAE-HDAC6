"""Step 1 of the assay-bias study: rebuild the RECORD-level HDAC6 table (one row per assay x parent, same filters / standardisation / parent key as 02_clean.py), keep parents of the curated 5,810 set,
and test whether per-assay systematic offsets exist: held-out-record prediction with parent effects only vs parent + assay effects (ridge, 5-fold over records of multi-assay parents)."""
import os
import sys, json, numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0, os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/scripts"); import importlib.util
spec = importlib.util.spec_from_file_location("clean", os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/scripts/02_clean.py"); cl = importlib.util.module_from_spec(spec); spec.loader.exec_module(cl)
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); df = pd.read_csv(f"{P}/data/raw/chembl_HDAC6_CHEMBL1865_activities_raw.csv", low_memory=False)
df = df[(df.standard_type == "IC50") & (df.standard_relation == "=") & (df.standard_units == "nM")]; df = df.assign(standard_value=pd.to_numeric(df.standard_value, errors="coerce")); df = df[(df.standard_value > 0) & (df.standard_value <= 1e6)]
df = df[(df.assay_type == "B") & (df.potential_duplicate.fillna(0).astype(int) == 0) & df.data_validity_comment.isna() & (df.target_organism == "Homo sapiens") & df.canonical_smiles.notna()]
cache = {s: cl.standardise(s) for s in df.canonical_smiles.unique()}; res = df.canonical_smiles.map(cache); df = df.assign(parent=[r[2] for r in res], rej=[r[3] for r in res]); df = df[df.rej.isna()].copy()
df["pIC50"] = 9 - np.log10(df.standard_value); df = df.drop_duplicates(["assay_chembl_id", "parent", "standard_value"])
cur = pd.read_csv(f"{P}/data/processed/HDAC6_clean.csv"); df = df[df.parent.isin(set(cur.parent))]
rec = df[["parent", "assay_chembl_id", "document_chembl_id", "pIC50"]].rename(columns={"assay_chembl_id": "assay", "document_chembl_id": "doc"}); rec = rec.groupby(["parent", "assay"], as_index=False).agg(doc=("doc", "first"), pIC50=("pIC50", "median"))
rec.to_csv(f"{P}/data/processed/HDAC6_records.csv", index=False)
chk = rec.groupby("parent").pIC50.median().reindex(cur.parent).values; print("records", len(rec), "parents", rec.parent.nunique(), "of curated", len(cur), "assays", rec.assay.nunique(), "docs", rec.doc.nunique(), "| max |median(records)-curated| = %.3f" % np.nanmax(np.abs(chk - cur.pIC50.values)))
print("records per assay: median", int(rec.groupby("assay").size().median()), "max", int(rec.groupby("assay").size().max()), "; assays with >=20 records:", int((rec.groupby("assay").size() >= 20).sum()))
mp = rec[rec.groupby("parent").assay.transform("nunique") >= 2].reset_index(drop=True); print("multi-assay parents", mp.parent.nunique(), "records", len(mp))
pi = pd.factorize(mp.parent)[0]; ai = pd.factorize(mp.assay)[0]; n = len(mp); y = mp.pIC50.values
def design(rows, use_assay):
    P_ = sp.csr_matrix((np.ones(len(rows)), (np.arange(len(rows)), pi[rows])), shape=(len(rows), pi.max() + 1)); 
    if not use_assay: return P_
    A_ = sp.csr_matrix((np.ones(len(rows)), (np.arange(len(rows)), ai[rows])), shape=(len(rows), ai.max() + 1)); return sp.hstack([P_, A_]).tocsr()
for lam_a in [None, 0.3, 1, 3, 10]:
    errs = []
    for tr, te in KFold(5, shuffle=True, random_state=0).split(np.arange(n)):
        te = te[np.isin(pi[te], pi[tr])]                                      # parent must still have a training record
        if lam_a is None: Xtr, Xte = design(tr, False), design(te, False); m = Ridge(alpha=0.01, fit_intercept=True).fit(Xtr, y[tr])
        else:
            Xtr, Xte = design(tr, True), design(te, True); sc = np.r_[np.ones(pi.max() + 1), np.full(ai.max() + 1, 1 / np.sqrt(lam_a))]; m = Ridge(alpha=0.01, fit_intercept=True).fit(Xtr.multiply(sc).tocsr(), y[tr]); Xte = Xte.multiply(sc).tocsr()
        errs.append((y[te] - m.predict(Xte)) ** 2)
    print("parent-only" if lam_a is None else f"parent + assay offsets (ridge prior sd^2 ratio {lam_a})", "held-out record RMSE %.3f" % np.sqrt(np.concatenate(errs).mean()))
