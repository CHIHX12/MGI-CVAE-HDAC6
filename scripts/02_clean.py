"""Curate raw ChEMBL HDAC activity dumps into one-row-per-parent-compound pIC50 tables.

Every filtering step is counted and written to results/curation_log_<ISOFORM>.json so the
data-flow is fully reportable (answers: how structures/activities were standardised and
de-duplicated, whether assay types were merged, etc.).

Policy
------
Activity   : standard_type == IC50, relation '=', units nM, value in (0, 1e6] nM,
             assay_type 'B' (biochemical / cell-free enzyme assay only; cell-based 'F' and ADME
             are excluded because they are not target-level potency), potential_duplicate == 0,
             data_validity_comment empty, human target, confidence_score >= 8.
Structure  : RDKit cleanup -> largest organic fragment (salt strip) -> neutralise ->
             reject non-organic / unparsable / MW outside 100-900 / <6 heavy atoms.
             Tautomers are NOT canonicalised (it alters hydroxamate drawing); a flat (2D)
             InChIKey connectivity layer is the parent identity.
Parent key : first 14 chars of InChIKey of the stereo-stripped molecule (2D parent).
             Stereoisomers / salts / drawings of the same parent therefore collapse to ONE row,
             hence cannot straddle train/test.
Aggregation: per parent, median pIC50 over all measurements; parents whose measurements span
             > 1.0 log unit (or are from different documents with a big disagreement) are
             removed as unreliable (conflict filter).  Spread / n are kept as columns.
"""
import sys, json, glob, os
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog("rdApp.*")

RAW = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/data/raw"
OUT = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/data/processed"
RES = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/results"
ORGANIC = {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 34, 35, 53}  # H B C N O F Si P S Cl Se Br I
SPREAD_MAX = 1.0

_cleaner = rdMolStandardize.CleanupParameters()
_lfc = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)
_unch = rdMolStandardize.Uncharger()


def standardise(smi):
    """returns (isomeric_smiles, flat_smiles, flat_inchikey14, reason_if_rejected)"""
    if not isinstance(smi, str) or not smi.strip():
        return None, None, None, "no_smiles"
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None, None, None, "unparsable"
    try:
        m = rdMolStandardize.Cleanup(m, _cleaner)
        m = _lfc.choose(m)
        m = _unch.uncharge(m)
        Chem.SanitizeMol(m)
    except Exception:
        return None, None, None, "standardise_fail"
    if any(a.GetAtomicNum() not in ORGANIC for a in m.GetAtoms()):
        return None, None, None, "non_organic"
    ha = m.GetNumHeavyAtoms()
    mw = Descriptors.MolWt(m)
    if ha < 6 or not (100 <= mw <= 900):
        return None, None, None, "size_filter"
    iso = Chem.MolToSmiles(m)
    flat = Chem.Mol(m)
    Chem.RemoveStereochemistry(flat)
    flat_smi = Chem.MolToSmiles(flat)
    ik = Chem.MolToInchiKey(flat)
    if not ik:
        return None, None, None, "no_inchikey"
    return iso, flat_smi, ik[:14], None


def curate(path, name):
    log = {}
    df = pd.read_csv(path, low_memory=False)
    log["raw_records"] = len(df)
    log["raw_unique_molecules"] = int(df.molecule_chembl_id.nunique())
    log["raw_standard_type_top"] = df.standard_type.value_counts().head(8).to_dict()
    df = df[df.standard_type == "IC50"]; log["IC50_records"] = len(df)
    df = df[df.standard_relation == "="]; log["relation_eq"] = len(df)
    df = df[df.standard_units == "nM"]; log["units_nM"] = len(df)
    df = df.assign(standard_value=pd.to_numeric(df.standard_value, errors="coerce"))
    df = df[(df.standard_value > 0) & (df.standard_value <= 1e6) & np.isfinite(df.standard_value)]
    log["value_in_(0,1e6]nM"] = len(df)
    log["assay_type_counts_before_B_filter"] = df.assay_type.value_counts().to_dict()
    df = df[df.assay_type == "B"]; log["assay_type_B"] = len(df)
    df = df[df.potential_duplicate.fillna(0).astype(int) == 0]; log["not_potential_duplicate"] = len(df)
    df = df[df.data_validity_comment.isna()]; log["no_validity_flag"] = len(df)
    df = df[pd.to_numeric(df.target_organism.map(lambda x: 1 if x == "Homo sapiens" else 0)) == 1]
    log["human"] = len(df)
    df = df[pd.to_numeric(df.confidence_score if "confidence_score" in df else 9, errors="coerce").fillna(9) >= 8] \
        if "confidence_score" in df else df
    df = df[df.canonical_smiles.notna()]; log["has_smiles"] = len(df)

    # structure standardisation (cached per unique input smiles)
    uniq = df.canonical_smiles.unique()
    cache = {s: standardise(s) for s in uniq}
    res = df.canonical_smiles.map(cache)
    df = df.assign(smiles_iso=[r[0] for r in res], smiles_flat=[r[1] for r in res],
                   parent=[r[2] for r in res], rej=[r[3] for r in res])
    log["structure_rejections"] = df.rej.value_counts().to_dict()
    df = df[df.rej.isna()].copy(); log["after_structure_std"] = len(df)
    df["pIC50"] = 9.0 - np.log10(df.standard_value)

    # drop exact repeats of the same (assay, parent) pair; keep as one measurement
    df = df.drop_duplicates(["assay_chembl_id", "parent", "standard_value"])
    log["after_exact_dup_removal"] = len(df)
    df["doc_year"] = pd.to_numeric(df.document_year, errors="coerce")

    g = df.groupby("parent")
    agg = g.agg(pIC50=("pIC50", "median"), n_meas=("pIC50", "size"),
                pIC50_min=("pIC50", "min"), pIC50_max=("pIC50", "max"),
                n_assays=("assay_chembl_id", "nunique"), n_docs=("document_chembl_id", "nunique"),
                year=("doc_year", "min"), chembl_id=("molecule_chembl_id", "first"),
                smiles=("smiles_flat", "first")).reset_index()
    # representative isomeric smiles = from record of first occurrence (kept for reference only)
    agg["spread"] = agg.pIC50_max - agg.pIC50_min
    log["unique_parents_before_conflict_filter"] = len(agg)
    log["parents_with_replicates"] = int((agg.n_meas > 1).sum())
    log["replicate_spread_median"] = float(agg.loc[agg.n_meas > 1, "spread"].median()) if (agg.n_meas > 1).any() else None
    log["replicate_spread_gt_1"] = int((agg.spread > SPREAD_MAX).sum())
    agg = agg[agg.spread <= SPREAD_MAX].copy()
    log["unique_parents_final"] = len(agg)
    log["pIC50_summary"] = agg.pIC50.describe().round(3).to_dict()
    agg.drop(columns=["pIC50_min", "pIC50_max"]).to_csv(f"{OUT}/{name}_clean.csv", index=False)
    json.dump(log, open(f"{RES}/curation_log_{name}.json", "w"), indent=2, default=str)
    print(name, json.dumps({k: v for k, v in log.items() if not isinstance(v, dict)}, default=str))
    return agg


if __name__ == "__main__":
    for p in sorted(glob.glob(f"{RAW}/chembl_*_activities_raw.csv")):
        name = os.path.basename(p).split("_")[1]
        curate(p, name)
