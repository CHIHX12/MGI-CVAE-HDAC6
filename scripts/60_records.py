"""Record-level HDAC6 IC50 table with assay-protocol families (no aggregation, no conflict filter).
Same record filters as 02_clean.py (IC50, '=', nM, 0<v<=1e6, assay type B, not potential duplicate, no validity flag, human, valid structure); parent key = InChIKey14 of the standardised flat structure.
Assay-protocol family = normalised assay_description (lower-case, digits->#, first 110 chars); the 24 most frequent families keep their own id, the rest are grouped by readout keyword."""
import os
import importlib.util, re, numpy as np, pandas as pd
s = importlib.util.spec_from_file_location("c", os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/scripts/02_clean.py"); c = importlib.util.module_from_spec(s); s.loader.exec_module(c)
P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); d = pd.read_csv(f"{P}/data/raw/chembl_HDAC6_CHEMBL1865_activities_raw.csv", low_memory=False)
d = d[(d.standard_type == "IC50") & (d.standard_relation == "=") & (d.standard_units == "nM") & (d.assay_type == "B") & (d.potential_duplicate.fillna(0).astype(int) == 0) & d.data_validity_comment.isna() & (d.target_organism == "Homo sapiens")]
d = d[(d.standard_value > 0) & (d.standard_value <= 1e6) & d.canonical_smiles.notna()].copy()
cache = {x: c.standardise(x) for x in d.canonical_smiles.unique()}; d["parent"] = d.canonical_smiles.map(lambda x: cache[x][2]); d = d[d.parent.notna()].copy()
d["pIC50"] = 9 - np.log10(d.standard_value); desc = d.assay_description.fillna("").str.lower()
norm = desc.map(lambda x: re.sub(r"\d+", "#", re.sub(r"\s+", " ", x)).strip()[:110]); top = norm.value_counts().head(24).index.tolist()
def other(x):
    if re.search(r"hplc|uhplc|lc-ms|mass spec|ms/ms", x): return "other_hplc_ms"
    if re.search(r"glo|luminesc", x): return "other_luminescence"
    if re.search(r"fluor|amc|fluorogenic|fluor de lys", x): return "other_fluorogenic"
    return "other_unspecified"
d["family"] = [n if n in top else other(x) for n, x in zip(norm, desc)]
fam = d.family.value_counts(); ids = {f: i for i, f in enumerate(fam.index)}; d["family_id"] = d.family.map(ids)
d[["parent", "assay_chembl_id", "document_chembl_id", "family_id", "family", "pIC50", "molecule_chembl_id", "document_year"]].to_csv(f"{P}/data/processed/HDAC6_records.csv", index=False)
pd.DataFrame({"family_id": range(len(fam)), "family": fam.index, "n_records": fam.values}).to_csv(f"{P}/data/processed/HDAC6_assay_families.csv", index=False)
print("records", len(d), "| parents", d.parent.nunique(), "| families", len(fam)); print(fam.head(12).to_string())
