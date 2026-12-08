"""Build the two main-text tables from one consistent calculation, so that Table 1, Table 2, Fig. 4 and the text can never disagree.
  Table 1 (predictor performance)  <- results/metrics_ensemble_chemprop.csv   (mean +/- s.d. over 5 splits)
  Table 2 (physicochemical profile) <- RDKit Crippen LogP / Ertl TPSA / heavy atoms for every reference inhibitor and both leads,
          Clark LogBB with the published intercept 0.139 (Clark 1999, J. Pharm. Sci. 88, 815-821), experimental HDAC6 pIC50 from the curated ChEMBL table.
Writes response/table1_predictors.tsv and response/table2_physchem.tsv (tab-separated, ready to paste) and prints both."""
import os
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors
RDLogger.DisableLog("rdApp.*")
P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CLARK_C = 0.139                                              # verified against Clark (1999); the previous manuscript used 0.136

# ---------------------------------------------------------------- Table 1
R = pd.read_csv(f"{P}/results/metrics_ensemble_chemprop.csv"); R["kind"] = R.split.str[:3]
ms = lambda x: f"{x.mean():.3f} +/- {x.std():.3f}"
names = {"ECFP6-MLP": "ECFP6-MLP", "D-MPNN": "D-MPNN (Chemprop, trained from scratch)",
         "CheMeleon": "CheMeleon (fine-tuned)", "CheMeleon+D-MPNN+MLP": "Consensus (unweighted mean of the three)"}
rows = ["Model\tSplit\tEvaluation set\tR2\tMAE\tRMSE\tPearson r"]
for m in names:
    for k, kn in (("ran", "Random 80/20"), ("sca", "Scaffold 80/20")):
        for s, sn in (("test", "Test (n = 1,162)"), ("ext", "External BindingDB (n = 1,425)")):
            g = R[(R.model == m) & (R.kind == k) & (R.subset == s)]
            rows.append("\t".join([names[m], kn, sn, ms(g.R2), ms(g.MAE), ms(g.RMSE), f"{g.Pearson.mean():.3f}"]))
open(f"{P}/response/table1_predictors.tsv", "w").write("\n".join(rows))
print("TABLE 1\n" + "\n".join(rows) + "\n")

# ---------------------------------------------------------------- Table 2
# structures and ChEMBL HDAC6 IC50 (nM, modal reported value) as used in response/reference_inhibitors_consistent.csv
SM = {"Tubastatin A": ("CN1CCc2c(c3ccccc3n2Cc2ccc(C(=O)NO)cc2)C1", "CHEMBL2018302", 15.0),
      "Ricolinostat (ACY-1215)": ("O=C(CCCCCCNC(=O)c1cnc(N(c2ccccc2)c2ccccc2)nc1)NO", "CHEMBL2364628", 4.7),
      "Citarinostat (ACY-241)": ("O=C(CCCCCCNC(=O)c1cnc(N(c2ccccc2)c2ccccc2Cl)nc1)NO", "CHEMBL3693786", 2.6),
      "ACY-738": ("O=C(NO)c1cnc(NC2(c3ccccc3)CC2)nc1", "CHEMBL3655950", 1.7),
      "Bavarostat (19F analogue)": ("CN(Cc1ccc(C(=O)NO)cc1F)CC12CC3CC(CC(C3)C1)C2", "CHEMBL4165724", 60.0),
      "Vorinostat (SAHA)": ("O=C(CCCCCCC(=O)Nc1ccccc1)NO", "CHEMBL98", np.nan)}
ZBG = {k: "Hydroxamate" for k in SM}
# experimental pIC50 = median of ALL curated ChEMBL binding-assay IC50 records of that parent compound (reproducible; replaces the single modal value)
import importlib.util
_s = importlib.util.spec_from_file_location("clean", f"{P}/scripts/02_clean.py"); _cl = importlib.util.module_from_spec(_s); _s.loader.exec_module(_cl)
_d = pd.read_csv(f"{P}/data/raw/chembl_HDAC6_CHEMBL1865_activities_raw.csv", low_memory=False)
_d = _d[(_d.standard_type == "IC50") & (_d.standard_relation == "=") & (_d.standard_units == "nM") & (_d.assay_type == "B")]
_d = _d.assign(standard_value=pd.to_numeric(_d.standard_value, errors="coerce"))
_d = _d[(_d.standard_value > 0) & (_d.standard_value <= 1e6) & _d.data_validity_comment.isna() & _d.canonical_smiles.notna()]
_c = {s: _cl.standardise(s) for s in _d.canonical_smiles.unique()}; _r = _d.canonical_smiles.map(_c)
_d = _d.assign(parent=[x[2] for x in _r]); _d = _d[_d.parent.notna()]; _d["y"] = 9 - np.log10(_d.standard_value)
exp = {}
for n, (smi, cid, _ic) in SM.items():
    g = _d[_d.parent == _cl.standardise(smi)[2]]
    exp[n] = (float(g.y.median()), len(g), float(g.y.min()), float(g.y.max())) if len(g) else (np.nan, 0, np.nan, np.nan)
    print(f"  {n:26s} n={exp[n][1]:4d}  median pIC50 {exp[n][0]:.2f}  range {exp[n][2]:.2f}-{exp[n][3]:.2f}")
cand = pd.read_csv(f"{P}/candidates/my_scored.csv").set_index("name")
LEADS = {"New Molecule 1": ("Thio-based (acyl thiohydroxamate)", cand.loc["New Molecule 1"]),
         "New Molecule 2": ("Hydrazide", cand.loc["New Molecule 2"])}
def prof(smi):
    m = Chem.MolFromSmiles(smi); lp = Crippen.MolLogP(m); tp = rdMolDescriptors.CalcTPSA(m)
    return dict(MW=Descriptors.MolWt(m), logp=lp, tpsa=tp, hbd=rdMolDescriptors.CalcNumHBD(m), hba=rdMolDescriptors.CalcNumHBA(m),
                rotb=rdMolDescriptors.CalcNumRotatableBonds(m), ha=m.GetNumHeavyAtoms(), logbb=0.152 * lp - 0.0148 * tp + CLARK_C)
out = ["Compound\tZBG type\tpIC50\tMW\tcLogP\tTPSA (A2)\tHBD\tHBA\tRotB\tLogBB (Eq. 6)\tCNS six criteria\tIn CNS window\tLLE\tLE"]
def fmt(name, zbg, pic, pic_s, p):
    six = sum([p["MW"] <= 450, p["logp"] <= 5, p["tpsa"] <= 90, p["hbd"] <= 3, p["hba"] <= 7, p["rotb"] <= 8])
    win = (1.0 < p["logp"] < 4.0) and (p["tpsa"] < 70)
    lle = pic - p["logp"]; le = 1.364 * pic / p["ha"]
    return "\t".join([name, zbg, pic_s, f"{p['MW']:.1f}", f"{p['logp']:.2f}", f"{p['tpsa']:.1f}", str(p["hbd"]), str(p["hba"]), str(p["rotb"]),
                      f"{p['logbb']:.2f}", f"{six}/6", "Yes" if win else "No", f"{lle:.2f}", f"{le:.2f}"])
for n, (zbg, r) in LEADS.items():
    p = prof(r.std_smiles); sd = max(float(r.sd_between_models), 0.6)
    out.append(fmt(n, zbg, float(r.pIC50_consensus), f"{float(r.pIC50_consensus):.2f} (pred. +/- {sd:.1f})", p))
for n, (smi, cid, ic) in SM.items():
    pic, nrec, lo, hi = exp[n]
    out.append(fmt(n, ZBG[n], pic, "n.a." if np.isnan(pic) else f"{pic:.2f} (exp., n = {nrec})", prof(smi)))
open(f"{P}/response/table2_physchem.tsv", "w").write("\n".join(out))
print("TABLE 2\n" + "\n".join(out))
print("\nClark intercept used:", CLARK_C)
