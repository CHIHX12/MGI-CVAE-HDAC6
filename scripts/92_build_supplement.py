import os
import pandas as pd, numpy as np, json
P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); R = f"{P}/response"; O = f"{P}/文章/Supplementary_Information.txt"
out = []; w = out.append
def tab(df, floatfmt=3):
    df = df.copy()
    for c in df.columns:
        if df[c].dtype.kind == "f": df[c] = df[c].map(lambda v: "" if pd.isna(v) else f"{v:.{floatfmt}f}")
    w("\t".join(map(str, df.columns)))
    for _, r in df.iterrows(): w("\t".join(map(str, r.values)))
    w("")
cl = json.load(open(f"{P}/results/curation_log_HDAC6.json")); ex = json.load(open(f"{P}/results/curation_log_external.json"))
w("SUPPLEMENTARY INFORMATION (draft, tab-separated tables)\nInteraction-Aware Deep Generative Design with Physics-Guided Zinc-Binding-Group Substitution for Putative CNS-Penetrant HDAC6 Inhibitors\n")
w("="*100 + "\nSUPPLEMENTARY METHODS\n" + "="*100)
w(f"""
SM1. Data curation (HDAC6, ChEMBL target CHEMBL1865; PubChem UniProt Q9UBN7)
Raw ChEMBL records: {cl['raw_records']:,} ({cl['raw_unique_molecules']:,} unique molecules). Records of type IC50: {cl['IC50_records']:,}; with relation '=': {cl['relation_eq']:,}; unit nM and 0 < IC50 <= 1e6 nM: {cl['value_in_(0,1e6]nM']:,}; assay type B (binding): {cl['assay_type_B']:,}; not flagged as potential duplicate: {cl['not_potential_duplicate']:,}; no validity flag: {cl['no_validity_flag']:,}; human: {cl['human']:,}; with structure: {cl['has_smiles']:,}.
Structure standardization (RDKit): largest fragment, neutralization, organic atoms only, molecular weight 100-900 (rejected by size filter: 69) -> {cl['after_structure_std']:,} records; exact duplicate removal -> {cl['after_exact_dup_removal']:,}; parents identified by the first block of the InChIKey of the stereochemistry-stripped structure -> {cl['unique_parents_before_conflict_filter']:,} unique parents.
{cl['parents_with_replicates']:,} parents had replicate measurements (median spread {cl['replicate_spread_median']:.2f} log units); {cl['replicate_spread_gt_1']} parents with spread > 1 log unit were removed. Replicates were aggregated by the median pIC50 (pIC50 = 9 - log10 IC50[nM]). Final: {cl['unique_parents_final']:,} unique parent compounds (pIC50 mean {cl['pIC50_summary']['mean']:.2f}, s.d. {cl['pIC50_summary']['std']:.2f}, range {cl['pIC50_summary']['min']:.1f}-{cl['pIC50_summary']['max']:.1f}).
External set: BindingDB patent assays reachable through PubChem and absent from ChEMBL, curated with the same rules -> 1,425 compounds (no parent in common with the training set).
Isoform sets (ChEMBL CHEMBL325 HDAC1, CHEMBL1937 HDAC2, CHEMBL1829 HDAC3, CHEMBL3192 HDAC8, CHEMBL5103 HDAC10) were curated identically.

SM2. Data splits
Random 80/20 (5 seeds) and Bemis-Murcko scaffold 80/20 (5 seeds; scaffolds assigned as whole groups, balanced) at the parent level; temporal split by first publication year. Acyclic compounds (n = 5) have an empty scaffold and fall on the same side in every scaffold split. All splitting precedes any augmentation or feature construction. Features that need training statistics (descriptor z-scores) use training rows only.

SM3. Model and model selection
Fingerprint MLP (ECFP6 counts, log1p; 3 hidden GELU layers 512-256-128; input-bit and hidden dropout; AdamW). No validation set was taken from the test set: the configuration (4-point grid over learning rate, weight decay, dropout) and the stopping epoch (<= 300) were selected by 3-fold cross-validation inside the training part (KFold for random splits, GroupKFold by scaffold for scaffold/temporal splits). Final predictor = mean of 5 independently seeded networks trained on the whole training part. Test and external sets were scored once.
Variants: label-noise-aware training (V3: out-of-fold residual-based down-weighting, robust sigma = 1.4826*MAD, weight = clip((2 sigma/|r|)^2, 0.05, 1), 2 rounds); docking-derived interaction features (six residue-resolved terms H, V, I, E, P, M of the KRINA interaction-pattern scorer, 284 features after sparse selection); multi-task learning with isoform labels (leakage controls: all labels of every HDAC6 test compound removed from training; for scaffold splits isoform-only compounds sharing a scaffold with a test compound removed; for the temporal split labels published after the training cut-off removed; the external set removed).

SM3b. Neural predictors compared (Supplementary Tables S12-S13)
ECFP6-MLP (above); Chemprop v2.3.1 D-MPNN from scratch (message hidden 300, depth 3, FFN 2 x 300, dropout 0.2, 60 epochs, warm-up 3); CheMeleon (Chemprop foundation model: D-MPNN, 2048-d messages, depth 6, pre-trained on 1 M PubChem molecules to predict 1,613 Mordred descriptors; fine-tuned 30 epochs, warm-up 2); MiniMol (10 M-parameter GINE pre-trained on >3,300 tasks, 512-d frozen embedding + MLP); TabPFN v2 and v2.5 (in-context regression on RDKit descriptors, MiniMol embedding or both; library defaults). For Chemprop models each of 5 ensemble members used a different inner 10% validation set carved from the training part only (random or scaffold-grouped), best-validation-loss checkpoint. The consensus is the unweighted mean of CheMeleon, D-MPNN and ECFP6-MLP ensembles (no weights tuned). Test and external sets were scored once.

SM4. Docking protocol and validation
Receptor: PDB 5EDU chain A (catalytic domain 2, residues >= 479); waters and TSA removed; no crystallographic water within 5 A of Zn2+; Zn2+ (coordinated by Asp649 OD1, His651 ND1, Asp742 OD2 and by the TSA hydroxamate in a bidentate mode) kept as +2. Hydrogens/charges: PDB2PQR + PROPKA at pH 7.4, then manual correction because PROPKA was run without Zn2+ (His651 initially assigned HIP with a flipped ring): His651 -> HIE with the crystallographic ring orientation restored, His610 -> HID, His611 -> HIE. Receptor PDBQT by Meeko (Zn +2).
Ligands: Dimorphite-DL (pH 7.4) ionization states; up to two stereoisomers; ETKDG + MMFF94; 7,146 compounds (9,413 ligand/isomer files; 89 failed preparation; two compounds with > 32 rotatable-bond torsions were not docked).
Pocket: centre (17.164, -44.559, 102.759) A, 26 A cube.
Validation (TSA redocking): see Supplementary Table S8.
""")
w("="*100 + "\nSUPPLEMENTARY TABLES\n" + "="*100)
w("\nTable S1 | Performance of the single-task ECFP6-MLP (5-network ensemble) for every split; external = 1,425 BindingDB compounds")
p = pd.read_csv(f"{R}/performance_by_split.csv").drop(columns="kind"); tab(p)
w("Table S2 | Training-set composition by zinc-binding-group (ZBG) class (SMARTS classification; 5,810 compounds) and test performance by class (5 splits pooled)")
z = pd.read_csv(f"{P}/data/processed/HDAC6_zbg_class.csv"); g = z.groupby("zbg").pIC50.agg(["count", "mean", "max"]).round(2).reset_index(); g["n_pIC50_gt_9"] = z.groupby("zbg").pIC50.apply(lambda x: int((x > 9).sum())).values; g.columns = ["ZBG class", "n", "mean pIC50", "max pIC50", "n pIC50>9"]; tab(g)
zc = pd.read_csv(f"{R}/performance_by_ZBG_class.csv"); tab(zc)
w("Table S3 | Applicability domain: error vs maximum Tanimoto similarity (ECFP4) to the training set (n = average number of compounds per split)")
tab(pd.read_csv(f"{R}/applicability_domain.csv"))
w("Table S4 | Reference inhibitors: one consistent calculation (RDKit Crippen logP, Ertl TPSA; Clark LogBB with constant 0.139; the manuscript Eq. 5 uses 0.136, a 0.003 difference) and experimental HDAC6 IC50 from ChEMBL")
tab(pd.read_csv(f"{R}/reference_inhibitors_consistent.csv"))
w("Table S5 | Order of augmentation and splitting (ECFP6-MLP, mean over splits). A = split compounds first, augment training only (5 random + 5 scaffold splits); B = augment every compound x5 first, then split rows 80/20 (5 seeds; ~100% of test rows have a sibling copy in the training rows)")
aug = pd.read_csv(f"{R}/augmentation_study.csv"); aug["kind"] = aug.split.str.extract(r"^(random|scaffold|rowsplit)")[0]; aug["order"] = aug.order.str.replace(r"\(rows;.*", "", regex=True)
a = aug.groupby(["order", "kind", "aug"])[["R2", "MAE", "RMSE"]].mean().reset_index(); tab(a)
w("Table S6 | Reproduction of the iterative 'move the worst-predicted test compound into the training set' loop (8 compounds per iteration; 10% untouched hold-out and external set scored at every iteration)")
lp = pd.read_csv(f"{R}/hard_example_loop_step8.csv"); lp["moved_to_train"] = lp.iteration * 8; tab(lp.iloc[::12][["iteration", "moved_to_train", "n_train", "n_test", "test_R2", "train_R2", "holdout_R2", "ext_R2"]].tail(12).append(lp.iloc[[-1]]) if hasattr(pd.DataFrame, "append") else pd.concat([lp.iloc[::12][["iteration", "moved_to_train", "n_train", "n_test", "test_R2", "train_R2", "holdout_R2", "ext_R2"]], lp.iloc[[-1]][["iteration", "moved_to_train", "n_train", "n_test", "test_R2", "train_R2", "holdout_R2", "ext_R2"]]]))
w("Table S7 | Model variants (mean over 5 splits; paired differences vs baseline on the external set for scaffold-split models). Source scripts 41, 50-55")
tab(pd.DataFrame([
 ["1 baseline (all fingerprints + descriptors)", 0.705, 0.631, -0.67, -0.86, 0.625, 0.655, 0.28, 0.25, "-", "-"],
 ["2 + label-noise-aware (V3)", 0.705, 0.628, -0.51, -0.56, 0.601, 0.606, 0.30, 0.28, "+0.298 (5/5)", 0.005],
 ["3 + docking interaction features", 0.700, 0.623, -0.55, -0.64, 0.604, 0.619, 0.31, 0.29, "+0.223 (4/5)", 0.026],
 ["4 + docking features + V3", 0.699, 0.624, -0.45, -0.48, 0.584, 0.588, 0.32, 0.31, "+0.383 (5/5)", 0.009],
 ["5 multi-task + V3", 0.703, 0.623, -0.42, -0.50, 0.582, 0.597, 0.32, 0.28, "+0.361 (5/5)", 0.021]],
 columns=["variant", "test R2 random", "test R2 scaffold", "ext R2 random-trained", "ext R2 scaffold-trained", "ext MAE random", "ext MAE scaffold", "ext Pearson random", "ext Pearson scaffold", "paired dR2 ext (scaffold; wins)", "p"]))
w("Comparisons were not corrected for multiple testing (more than 20 comparisons were made); constant-predictor MAE on the external set = 0.485.")
w("Table S8 | TSA redocking into 5EDU (RMSD to crystal pose, heavy atoms, symmetry-aware)")
tab(pd.DataFrame([["AutoDock Vina (CPU), top-ranked pose", "2.28", "-", "-"], ["AutoDock Vina (CPU), best of 20 poses", "1.24", "-", "-"], ["Vina, study protocol (user receptor, Zn 0.0, box 16x24x20, exh. 20), top-ranked pose, 5 seeds", "2.26 +/- 0.03", "2.23-2.36", "0/5 seeds < 2 A"], ["Vina, study protocol, best of 20 poses", "1.20", "-", "5/5 seeds < 2 A"], ["Vina, study protocol with Zn +2, top-ranked / best of 20", "2.25 / 1.18", "2.23-2.31", "no effect of Zn charge"], ["GPU engine without metal term, best pose", "1.44", "2.37", "-"], ["GPU engine with metal term (weight -0.6), best pose", "0.93", "2.03", "-"], ["GPU engine with metal term, top-ranked pose", "about 2.2", "about 2.03", "3 seeds"]], columns=["protocol", "RMSD (A)", "Zn-ligand distance of top pose (A)", "note"]))
w("Table S9 | Isoform tasks of the multi-task model on held-out HDAC6-test compounds that carry a measured isoform value (R2; mean over 5 splits)")
tab(pd.DataFrame([["HDAC1", 0.772, 0.618], ["HDAC2", 0.709, 0.583], ["HDAC3", 0.738, 0.616], ["HDAC8", 0.556, 0.484], ["HDAC10", 0.592, 0.462]], columns=["isoform", "R2 random", "R2 scaffold"]))
w("Table S10 | Predicted vs measured selectivity (delta pIC50 = HDAC6 - isoform) on held-out test compounds with both measurements")
se = pd.read_csv(f"{P}/results/selectivity_mt.csv"); s = se.groupby(["kind", "isoform"]).agg(n=("n", "mean"), frac_selective=("frac_selective", "mean"), pearson=("pearson", "mean"), spearman=("spearman", "mean"), MAE_delta=("MAE_delta", "mean"), AUC_10fold=("auc", "mean")).reset_index(); tab(s)
w("Table S11 | Negative results: other approaches (mean over 5 splits; baseline = CV-tuned ECFP6-MLP Ens5: test R2 0.687 random / 0.606 scaffold; ext R2 -0.459 / -0.541)")
tab(pd.DataFrame([["Set-Transformer (self-attention over ECFP6 bits)", 0.685, 0.585, -0.618, -0.492, "no gain"], ["ChemBERTa-77M-MTR full fine-tuning", 0.568, 0.462, -0.869, -0.851, "worse (0/5 splits better)"], ["Isoform pre-training -> HDAC6 fine-tuning", 0.691, 0.611, -0.355, -0.397, "ext better (random 4/5, scaffold 5/5; p 0.079 / 0.003)"], ["Self-training on 5,186 unlabeled compounds", None, None, None, None, "no test gain"], ["Data augmentation, split first (best variant 'exact x5')", 0.671, 0.585, None, None, "no gain (all variants <= baseline)"]],
 columns=["approach", "test R2 random", "test R2 scaffold", "ext R2 random", "ext R2 scaffold", "outcome"]))
w("Table S12 | All neural predictors vs the ECFP6-MLP baseline (mean over 5 splits; wins = number of splits with higher R2; paired t-test; not corrected for multiple comparisons)")
tab(pd.read_csv(f"{P}/results/summary_pretrained.csv"))
w("Table S13 | Consensus of CheMeleon + D-MPNN (+ ECFP6-MLP), unweighted mean of the five-network ensembles")
tab(pd.read_csv(f"{P}/results/summary_ensemble_chemprop.csv"))
w("Table S14 | Re-scoring of the candidate molecules (consensus of CheMeleon, D-MPNN and ECFP6-MLP, five-network ensembles trained on all 5,810 curated compounds). SMILES: New Molecules 1 and 2 as given in the thesis text with valences completed (C(=O)S-OH and C(=O)NN); the 'as written' rows keep the radical atoms of the generator output.")
cs = pd.read_csv(f"{P}/candidates/my_scored.csv"); keep = ["name", "std_smiles", "pIC50_CheMeleon", "pIC50_DMPNN", "pIC50_ECFP6MLP", "pIC50_consensus", "sd_between_models", "max_tanimoto_train", "nearest_train_pIC50", "expected_RMSE_for_bin", "ZBG_class", "cLogP", "TPSA", "LogBB", "LLE", "LE", "CNS_six_criteria_passed", "in_window"] + [c for c in cs.columns if c.startswith("delta_HDAC6_minus_")]
tab(cs[keep])
w("Table S15 | Practical utility of the consensus predictor (mean over 5 splits): ranking metrics and Golbraikh-Tropsha (G-T) criteria. G-T: r2 > 0.6; slope k or k' within 0.85-1.15; (r2 - r0^2)/r2 < 0.1; |r0^2 - r0'^2| < 0.3; n_pass = number of splits meeting all criteria")
rk = pd.read_csv(f"{R}/ranking_metrics_consensus.csv"); gtt = pd.read_csv(f"{R}/golbraikh_tropsha_consensus.csv"); tab(rk.merge(gtt, on=["split", "subset"]))
w("Table S16a | DrugBAN-type protein-ligand models over the HDAC family (original DrugBAN BANLayer + MLP decoder; BiLSTM protein encoder; GCN or frozen CheMeleon ligand encoder; 100 epochs, AdamW lr 5e-5; one seed per split; HDAC6 test compounds withheld with all their isoform labels). B and D add the same-compound/different-protein ranking loss")
db = pd.concat([pd.read_csv(f"{P}/results/metrics_drugban_adapted_ep100_{v}.csv") for v in "ABCD"]).drop(columns=["secs"]); tab(db)
w("Table S16b | Dual-head regression/classification/ranking and mixture-of-experts variants (multi-task ECFP6 network, mean over seeds; V0 = regression only, V3 = + classification + ranking loss, V4 = MoE regression, V5 = MoE + classification + ranking)")
dr = pd.read_csv(f"{P}/results/metrics_dual_rank.csv"); dr["kind"] = dr.split.str.extract(r"^(random|scaffold)")[0]; tab(dr.groupby(["kind", "variant"])[["R2", "MAE", "AUC_cls_100nM_vs_10uM", "ext_R2", "kendall_tau", "pair_order_acc", "sel_pearson"]].mean().reset_index())
w("Table S16c | Does the DrugBAN-type model use the protein sequence? Test-time ablation of the trained CheMeleon-ligand model (random split s0): protein replaced by the next protein's sequence (swap), residues shuffled within each sequence, or all proteins replaced by the mean representation. mask = padded atoms/residues zeroed inside the BAN layer (not in the original DrugBAN); gelu = GELU instead of ReLU")
ab = pd.concat([pd.read_csv(f"{P}/results/protein_use_ablation_c_{t}.csv") for t in ("nomask", "mask", "mask_gelu")]).drop(columns=["split"]); tab(ab)
w("Table S16d | Leave-one-isoform-out (HDAC10; 383 novel compounds with measured HDAC10 values, removed from training together with all HDAC10 labels). BAN_sequence_only = prediction for the unseen protein from its sequence; protein_blind = mean of the model's predictions for the trained proteins; nearest_sequence = prediction of the most similar trained protein (3-mer Jaccard); constant = training mean")
lo = pd.concat([pd.read_csv(f"{P}/results/metrics_loio_c_{t}.csv") for t in ("nomask", "mask")]); tab(lo)
w("The sequence-based prediction for the unseen isoform was worse than the protein-blind baseline, and shuffling the residues changed predictions only slightly: no evidence that the model used residue-level protein information. Differences in R2 below ~0.03 between repeated trainings of the same configuration (0.655 vs 0.623) are within run-to-run variation.")
w("Table S17 | Remedies for tail shrinkage and label noise tested on the ECFP6-count MLP (3 seeds x 10 splits, mean; base = MSE; W = density-weighted MSE; H = heteroscedastic Gaussian NLL; C = out-of-fold linear re-calibration; WC = W + C). R2/MAE = test compounds, ext = BindingDB set; the 10 splits are 5 random and 5 scaffold splits averaged together")
tn = pd.read_csv(f"{P}/results/metrics_tail_noise_fixes.csv"); tab(tn.groupby("variant")[["R2", "MAE", "RMSE_tails", "RMSE_center", "ext_R2", "ext_MAE", "calib_slope"]].mean().reset_index())
w("H improved external R2 (about -0.25 versus -0.60 for MSE) without changing test R2; re-calibration and density weighting did not help (calibration slope ~0.97: the tail shrinkage is not a simple scale error). H was tested on the MLP component only and is not part of the consensus predictor reported in Table 2.")
w("Table S18 | Modelling systematic per-assay offsets (ECFP6-count MLP, fixed configuration, 3 seeds x 5 random + 5 scaffold splits, mean). B0 = curated label per parent (reference); B1 = record-level training (one row per assay x parent, weight 1/n_records); B2 = joint model y = f(x) + b_assay with ridge-shrunk offsets (gamma chosen on inner validation; learned offset SD 0.02); B3 = two-stage: offsets estimated by ridge with free parent effects on parents measured in >= 2 assays (training parents only; identified-offset SD 0.26 pIC50), training labels corrected, same MLP. Evaluation against the curated test labels; predictions use f(x) only")
a1 = pd.read_csv(f"{P}/results/metrics_assay_offsets.csv"); a2 = pd.read_csv(f"{P}/results/metrics_assay_offsets_2stage.csv"); aa = pd.concat([a1, a2[a2.variant == "B3"]]); aa["kind"] = aa.split.str.extract(r"^(random|scaffold)")[0]
tab(aa.groupby(["kind", "variant"])[["R2", "MAE", "ext_R2", "ext_MAE"]].mean().reset_index())
w("Record-level diagnostic (806 records of 388 parents measured in >= 2 assays, 5-fold over records): held-out record RMSE 0.310 with parent effects only and 0.270 with parent + assay effects, i.e. assay offsets exist; but they are identifiable for only 34% of records, and correcting the training labels did not improve (B3: -0.014 random, -0.016 scaffold) the R2 against curated test labels, which carry the same assay noise. 704 assays; median 3 records per assay.")
w("Table S19 | Redocking of the two leads and of their hydroxamate parents under the protocol of Section 2.2 (receptor 5EDU chain A, box 16 x 24 x 20 A, exhaustiveness 20, 20 poses, seed 1): Vina score and shortest distance between any ligand N/O/S atom and the catalytic Zn2+ for every ranked pose")
lp = pd.read_csv(f"{P}/results/lead_pose_table.csv"); tab(lp[["label", "rank", "vina", "zn_dist", "zn_atom"]])
w("Summary over five independent seeds (mean +/- s.d. of the best-scoring pose): New Molecule 1, Vina -7.35 +/- 0.10 kcal/mol, nearest donor 7.13 +/- 0.16 A (not zinc-bound); New Molecule 2, -9.73 +/- 0.01 kcal/mol, 2.63 +/- 0.01 A; hydroxamate parent of New Molecule 1, -8.08 +/- 0.01 kcal/mol, 2.49 +/- 0.01 A; Tubastatin A, -9.85 +/- 0.02 kcal/mol, 2.62 +/- 0.02 A.")
w("Table S20 | Residue-resolved interaction energies (Eqs. 1-2) of the poses shown in Fig. 6")
re_ = pd.read_csv(f"{P}/results/lead_residue_energies.csv"); tab(re_[re_.E_total < -0.2])
w("="*100 + "\nSUPPLEMENTARY FIGURES (files in 文章/supplement/)\n" + "="*100)
w("Fig. S0  Fig2_consensus_parity.png          parity plots of the consensus predictor (candidate for main Fig. 2)\nFig. S1  Fig2_replacement_parity.png        parity plots: random test / scaffold test / external (candidate for main Fig. 2)\nFig. S2  Fig_applicability_domain.png      error vs similarity to training set; ensemble SD vs error\nFig. S3  selectivity_mt.png                predicted vs measured selectivity (scaffold split, HDAC6 vs HDAC1/2/3/8/10)\nFig. S4  Fig_loop_artifact.png             [OPTIONAL - only if the previous protocol is confirmed] iterative worst-test-to-train loop")
open(O, "w", encoding="utf-8").write("\n".join(out)); print("written", O, len(out), "lines")
