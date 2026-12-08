"""Build an INDEPENDENT external HDAC6 IC50 set from non-ChEMBL PubChem assays (BindingDB patents, etc.)
Same standardisation as the ChEMBL pipeline.  Any parent already present in the ChEMBL curated table OR in the raw
ChEMBL IC50 table (even if later filtered) is removed so that the external set is strictly parent-disjoint."""
import os
import sys, importlib.util, numpy as np, pandas as pd, json
spec = importlib.util.spec_from_file_location("clean", os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/scripts/02_clean.py")
c = importlib.util.module_from_spec(spec); spec.loader.exec_module(c)
P=os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
d = pd.read_csv(f"{P}/data/raw/pubchem_HDAC6_Q9UBN7_nonChEMBL_raw.csv", low_memory=False)
log={"raw_rows":len(d)}
d = d[d["Target Accession(s)"].astype(str).str.contains("Q9UBN7")]; log["HDAC6_rows"]=len(d)
d = d[d["Standard Type"]=="IC50"]; log["IC50_rows"]=len(d)
d = d[d["Standard Relation"].isna() & d["IC50 Qualifier"].isna()]; log["exact_value"]=len(d)
d = d.assign(ic50=pd.to_numeric(d["IC50"],errors="coerce")); d=d[(d.ic50>0)&(d.ic50<=1e6)]; log["valid_range"]=len(d)
std = {s:c.standardise(s) for s in d.PUBCHEM_EXT_DATASOURCE_SMILES.dropna().unique()}
r = d.PUBCHEM_EXT_DATASOURCE_SMILES.map(std)
d = d.assign(smiles=[x[1] if x else None for x in r], parent=[x[2] if x else None for x in r], rej=[x[3] if x else "nosmi" for x in r])
d = d[d.rej.isna()].copy(); log["after_structure_std"]=len(d)
d["pIC50"]=9-np.log10(d.ic50)
g=d.groupby("parent").agg(pIC50=("pIC50","median"),spread=("pIC50",lambda x:x.max()-x.min()),n_meas=("pIC50","size"),
    smiles=("smiles","first"),AID=("AID","first"),pubmed=("Reference (PubMed ID)","first")).reset_index()
log["unique_parents"]=len(g); g=g[g.spread<=1.0]; log["after_conflict_filter"]=len(g)
chembl = pd.read_csv(f"{P}/data/processed/HDAC6_clean.csv")
# also every parent in the raw ChEMBL IC50 table (strict)
raw = pd.read_csv(f"{P}/data/raw/chembl_HDAC6_CHEMBL1865_activities_raw.csv", usecols=["canonical_smiles"], low_memory=False)
rawp = {c.standardise(s)[2] for s in raw.canonical_smiles.dropna().unique()}
ov = g.parent.isin(set(chembl.parent)|rawp); log["overlap_with_ChEMBL_removed"]=int(ov.sum())
g = g[~ov]; log["external_final"]=len(g)
log["pIC50_summary"]=g.pIC50.describe().round(3).to_dict()
g.to_csv(f"{P}/data/processed/HDAC6_external_bindingdb_clean.csv",index=False)
json.dump(log,open(f"{P}/results/curation_log_external.json","w"),indent=2,default=str); print(json.dumps(log,default=str,indent=1))
