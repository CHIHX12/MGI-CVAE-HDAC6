"""Re-score candidate molecules with the validated consensus predictor + isoform model + applicability-domain flags + physicochemical descriptors computed ONE way for everything.
Usage:  python 97_score_candidates.py candidates.csv [out_prefix]      candidates.csv needs columns: name,smiles   (optional: zbg_note)
Outputs: <out_prefix>_scored.csv, <out_prefix>_table1.txt
Prerequisite: 96_train_final_models.py has been run."""
import os, sys, json, glob, subprocess, numpy as np, pandas as pd, torch
sys.path.insert(0, os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/scripts"); import importlib
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Crippen, Descriptors, rdMolDescriptors as R
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog("rdApp.*")
P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); W = os.environ.get("CHP_FINAL", os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/results/final_models"); CP = os.environ.get("CHEMPROP_BIN", "chemprop")
inp = sys.argv[1]; pre = sys.argv[2] if len(sys.argv) > 2 else os.path.splitext(inp)[0]
C = pd.read_csv(inp); assert {"name", "smiles"} <= set(C.columns)
def std(s):
    m = Chem.MolFromSmiles(s); m = rdMolStandardize.LargestFragmentChooser().choose(m); m = rdMolStandardize.Uncharger().uncharge(m); return Chem.MolToSmiles(m)
C["std_smiles"] = [std(s) for s in C.smiles]; os.makedirs(f"{W}/cand", exist_ok=True); C[["std_smiles"]].rename(columns={"std_smiles": "smiles"}).to_csv(f"{W}/cand/in.csv", index=False)
# --- Chemprop members
res = {}
for v in ("dmpnn", "chemeleon"):
    preds = []
    for k in range(5):
        mp = f"{W}/{v}/replicate_{k}/model_0/best.pt"; out = f"{W}/cand/{v}_{k}.csv"
        subprocess.run(f"{CP} predict -i {W}/cand/in.csv --smiles-columns smiles --model-paths {mp} --preds-path {out} --accelerator gpu --devices 1 --num-workers 0", shell=True, capture_output=True, text=True); preds.append(pd.read_csv(out).iloc[:, -1].values)
    res[v] = np.array(preds)
# --- MLP (HDAC6) and multitask
_argv = sys.argv; sys.argv = [_argv[0], "ecfp6_cnt"]; M = importlib.import_module("31_multitask_82"); sys.argv = _argv; dev = M.dev
X = M.fp(C.std_smiles.values)
def run(path):
    ck = torch.load(path, weights_only=False); outs = []
    for sd_, mu, sd in ck["models"]:
        m = M.MT(ck["cfg"]["drop"], ck["cfg"]["in_drop"]).to(dev); m.load_state_dict(sd_); m.eval()
        with torch.no_grad(): outs.append(m(X).cpu().numpy() * sd + mu)
    return np.array(outs)                       # (5, n, 6)
mlp = run(f"{P}/results/final_models/mlp_ens5.pt")[:, :, 0]; mt = run(f"{P}/results/final_models/mt_ens5.pt")
res["mlp"] = mlp
means = np.array([res["chemeleon"].mean(0), res["dmpnn"].mean(0), res["mlp"].mean(0)]); allm = np.vstack([res["chemeleon"], res["dmpnn"], res["mlp"]])
C["pIC50_consensus"] = means.mean(0); C["sd_between_models"] = means.std(0); C["sd_all_15_members"] = allm.std(0)
for k, n in (("chemeleon", "pIC50_CheMeleon"), ("dmpnn", "pIC50_DMPNN"), ("mlp", "pIC50_ECFP6MLP")): C[n] = res[k].mean(0)
iso = ["HDAC1", "HDAC2", "HDAC3", "HDAC8", "HDAC10"]
for t, n in enumerate(M.TASKS):
    if t == 0: continue
    C[f"pred_{n}"] = mt[:, :, t].mean(0); dlt = mt[:, :, 0] - mt[:, :, t]; C[f"delta_HDAC6_minus_{n}"] = dlt.mean(0); C[f"P(>=10fold vs {n})"] = (dlt >= 1).mean(0)
# --- applicability domain
d = pd.read_csv(f"{P}/data/processed/HDAC6_zbg_class.csv"); tf = lambda s: AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, 2048); TF = [tf(s) for s in d.smiles]
ad = pd.read_csv(f"{P}/response/applicability_domain.csv"); ad = ad[ad.kind == "scaffold"].set_index("bin")
def bin_of(x): return "<0.3" if x < .3 else "0.3-0.4" if x < .4 else "0.4-0.5" if x < .5 else "0.5-0.6" if x < .6 else "0.6-0.7" if x < .7 else "0.7-0.8" if x < .8 else ">=0.8"
PAT = [("hydroxamic acid", "[CX3](=O)[NX3;H1,H0][OX2H1]"), ("o-aminoanilide", "[NH2]c1ccccc1NC(=O)"), ("hydrazide", "C(=O)N[NH2]"), ("thiol/thioester", "[SX2;H1,$(S[CX3]=O)]"), ("other N-OH", "[NX3][OX2H1]")]
def zbg(m):
    for n, s in PAT:
        if m.HasSubstructMatch(Chem.MolFromSmarts(s)): return n
    return "other / none"
rows = []
for s, pic in zip(C.std_smiles, C.pIC50_consensus):
    m = Chem.MolFromSmiles(s); sims = np.array(DataStructs.BulkTanimotoSimilarity(tf(s), TF)); mx = sims.max(); z = zbg(m); g = d[d.zbg == z]; b = bin_of(mx)
    lp = Crippen.MolLogP(m); tp = R.CalcTPSA(m); ha = m.GetNumHeavyAtoms(); mw = Descriptors.MolWt(m); hbd = R.CalcNumHBD(m); hba = R.CalcNumHBA(m); rb = R.CalcNumRotatableBonds(m)
    crit = [mw <= 450, lp <= 5, tp <= 90, hbd <= 3, hba <= 7, rb <= 8]
    rows.append(dict(max_tanimoto_train=round(mx, 3), nearest_train_pIC50=round(float(d.pIC50[sims.argmax()]), 2), AD_bin=b, expected_RMSE_for_bin=float(ad.loc[b, "RMSE"]), ZBG_class=z, n_train_in_ZBG_class=len(g), max_pIC50_in_ZBG_class=round(float(g.pIC50.max()), 2) if len(g) else np.nan,
                     pred_exceeds_class_max=bool(len(g) == 0 or pic > g.pIC50.max()), MW=round(mw, 1), cLogP=round(lp, 2), TPSA=round(tp, 1), HBD=hbd, HBA=hba, RotB=rb, heavy_atoms=ha, LogBB=round(.152 * lp - .0148 * tp + .136, 2), LLE=round(pic - lp, 2), LE=round(1.364 * pic / ha, 2),
                     CNS_six_criteria_passed=int(sum(crit)), in_window=bool(1 < lp < 4 and tp < 70)))
C = pd.concat([C, pd.DataFrame(rows)], axis=1); C.to_csv(f"{pre}_scored.csv", index=False)
cols = ["name", "ZBG_class", "pIC50_consensus", "sd_between_models", "max_tanimoto_train", "expected_RMSE_for_bin", "cLogP", "TPSA", "LogBB", "LLE", "LE", "CNS_six_criteria_passed", "in_window"]
open(f"{pre}_table1.txt", "w").write(C[cols].round(3).to_csv(sep="\t", index=False)); print(C[cols].round(3).to_string(index=False)); print("\nisoform delta:\n", C[["name"] + [c for c in C.columns if c.startswith("delta_")]].round(2).to_string(index=False))
