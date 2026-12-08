"""After 97_score_candidates.py: fill the 'New Molecule 1/2' rows (and ACY-775 if present) of Table 1 in the manuscript and print the numbers needed for the text.
Usage: python 100_fill_table1.py candidates/my_scored.csv [manuscript.txt] [--dry]   (rows are matched by the 'name' column: 'New Molecule 1', 'New Molecule 2', 'ACY-775')"""
import os
import sys, re, pandas as pd
sc = pd.read_csv(sys.argv[1]); ms = next((a for a in sys.argv[2:] if a.endswith(".txt")), os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/文章/physic4li_v2.txt"); dry = "--dry" in sys.argv
txt = open(ms, encoding="utf-8").read().split("\n"); zbg = {"New Molecule 1": "Thio-based", "New Molecule 2": "Hydrazide", "ACY-775": "Hydroxamate"}
for nm in ("New Molecule 1", "New Molecule 2", "ACY-775"):
    r = sc[sc.name.str.strip() == nm]
    if r.empty: print("not found:", nm); continue
    r = r.iloc[0]; pic = f"{r.pIC50_consensus:.2f} (pred., +/-{max(r.sd_between_models, 0.6):.1f})" if nm != "ACY-775" else f"{r.pIC50_consensus:.2f} (pred.; exp. [verify])"
    line = "\t".join([nm, zbg[nm], pic, f"{r.cLogP:.2f}", f"{r.TPSA:.1f}", f"{r.LogBB:.2f}", "Yes" if r.CNS_six_criteria_passed == 6 else f"No ({int(r.CNS_six_criteria_passed)}/6)", "Yes" if r.in_window else "No", f"{r.LLE:.2f}", f"{r.LE:.2f}"])
    k = [i for i, l in enumerate(txt) if l.startswith(nm + "\t")]
    if k: txt[k[0]] = line
    print(f"{nm}: pIC50 {r.pIC50_consensus:.2f} (models {r.pIC50_CheMeleon:.2f}/{r.pIC50_DMPNN:.2f}/{r.pIC50_ECFP6MLP:.2f}), max Tanimoto {r.max_tanimoto_train:.2f} (expected RMSE {r.expected_RMSE_for_bin:.2f}), ZBG {r.ZBG_class} (n={int(r.n_train_in_ZBG_class)}, max train pIC50 {r.max_pIC50_in_ZBG_class}), exceeds class max: {r.pred_exceeds_class_max}")
    print("   isoform delta (HDAC6 - isoform):", {c.replace('delta_HDAC6_minus_', ''): round(r[c], 2) for c in sc.columns if c.startswith('delta_')})
if not dry: open(ms, "w", encoding="utf-8").write("\n".join(txt)); print("manuscript updated:", ms)
else: print("(dry run, manuscript not modified)")
