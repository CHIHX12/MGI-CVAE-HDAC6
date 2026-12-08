import os
import sys; sys.path[:0] = [p for p in [__import__("os").environ.get("HDAC6_PKGS", "")] if p]
import pandas as pd, numpy as np
from docx import Document
from docx.shared import Pt, Cm
R = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/response"; d = Document()
st = d.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(10.5)
def H(t, l=1): d.add_heading(t, l)
def Pp(t, b=False, i=False):
    p = d.add_paragraph(); r = p.add_run(t); r.bold = b; r.italic = i; return p
def B(t): d.add_paragraph(t, style="List Bullet")
def Q(t):
    p = d.add_paragraph(); p.paragraph_format.left_indent = Cm(0.8); r = p.add_run(t); r.italic = True; r.font.size = Pt(10)
def T(df, widths=None):
    t = d.add_table(rows=1, cols=len(df.columns)); t.style = "Light Grid Accent 1"
    for j, c in enumerate(df.columns): t.rows[0].cells[j].text = str(c)
    for _, row in df.iterrows():
        cells = t.add_row().cells
        for j, v in enumerate(row): cells[j].text = "" if (isinstance(v, float) and np.isnan(v)) else (f"{v:.3f}" if isinstance(v, (float, np.floating)) else str(v))
    for r in t.rows:
        for c in r.cells:
            for p in c.paragraphs:
                for run in p.runs: run.font.size = Pt(9)
    d.add_paragraph()
d.add_heading("MGI-CVAE 審稿風險處理報告", 0)
Pp("對應稿件：Physics-Informed Deep Generative Design of CNS-Penetrant HDAC6 Inhibitors…；對應意見：Reviewer 1（1–3）、Reviewer 2（1–5）。所有數字皆由 <PROJECT_ROOT> 內的腳本與結果檔產生，可重現。", i=True)
H("總覽")
T(pd.DataFrame([
 ["風險 1：Fig. 2 的 R²=0.986/0.985", "找到可能的成因（你自己的筆記本）；已在 HDAC6 資料重現 0.986；已產生無洩漏的取代數據與圖", "需你確認 HDAC6 預測器是否用同一流程（程式在本機找不到）"],
 ["風險 2：pIC50>9.0 的預測無資料支撐", "已量化適用範圍與各鋅結合基團的誤差；已寫好降調文字", "需候選分子 SMILES 才能對 New Molecule 1/2 做逐一評估"],
 ["風險 3：Fig. 4 / Table 1 不一致", "已用同一方法重算參考藥並比對 ChEMBL 實驗值；找出 Tubastatin A 的矛盾", "需你核對 Table 1 各列的來源與所用結構"]],
 columns=["風險", "已完成", "仍需作者確認"]))

H("風險 1　Fig. 2 的 R²（審稿人 R2-1）")
H("1.1 發現", 2)
Pp("在 <ROOT>/EJ 的筆記本（smiles_ pytorch_新指紋_自動_ECFP.ipynb 與 …單獨_ECFP_discriminator.ipynb）中，預測器的訓練流程如下（這兩本處理的是 5-HT1A 資料，不是 HDAC6；HDAC6 版本的程式本機找不到）：")
B("指紋以 KernelPCA(400, poly) 降維，且 fit 於全部化合物（含之後的測試集）。")
B("迴圈（range(300000)）：每輪從頭訓練一個 3 層網路 → 在測試集算 R² → 取測試集中誤差最大的化合物，加入訓練集並從測試集刪除 → 下一輪。")
B("當測試 R² ≥ 0.5 時存檔，檔名帶 R²，例如 424_x_test_0.9783…、424_x_train_0.9779…（第 424 輪，訓練 0.978／測試 0.978）。")
Pp("這樣的測試集是由模型自己的誤差逐步篩選出來的，不是獨立測試集；R² 會隨迴圈單調上升。這與稿件『訓練 0.9861／測試 0.9848、兩者幾乎相同』的特徵一致。")
H("1.2 在 HDAC6 資料上重現", 2)
Pp("我用 5,810 個 HDAC6 化合物，照上述流程（同樣的網路、200 epochs、KernelPCA 於全資料）實作，另留 10% 保留集（迴圈從未碰過）與外部 BindingDB 集（1,425）。每輪搬走誤差最大的 8 個（完整逐一版本太慢，已終止；逐一版本在前 20 輪的軌跡與 8 個版本同向）。")
loop = pd.read_csv(f"{R}/hard_example_loop_step8.csv"); r0, r1 = loop.iloc[0], loop.iloc[-1]
T(pd.DataFrame([["起點（正常 8:2）", int(r0.n_train), int(r0.n_test), r0.train_R2, r0.test_R2, r0.holdout_R2, r0.ext_R2],
                ["迴圈結束（第 %d 輪）" % int(r1.iteration), int(r1.n_train), int(r1.n_test), r1.train_R2, r1.test_R2, r1.holdout_R2, r1.ext_R2]],
                columns=["階段", "訓練筆數", "測試筆數", "訓練 R²", "『測試』R²", "未碰過保留集 R²", "外部集 R²"]))
Pp("迴圈測試 R² 從 0.65 升到 0.986、訓練 0.977——與稿件的數值型態相同；但從未被碰過的保留集一直是 0.69–0.72，外部集為負。換言之，R² 的上升來自『把難的測試化合物搬走』，不是模型變準。")
d.add_picture(f"{R}/Fig_loop_artifact.png", width=Cm(15))
H("1.3 無洩漏協議下的取代數據（可直接取代 Fig. 2 與 Section 3.1）", 2)
S = pd.read_csv(f"{R}/performance_summary.csv"); S["kind"] = S.kind.map({"random": "隨機切分", "scaffold": "骨架切分", "temporal": "時間切分"}); S["subset"] = S.subset.map({"test": "測試", "ext": "外部 BindingDB"})
S["n"] = S.n.round(0).astype(int); T(S.rename(columns={"kind": "切分", "subset": "評估集"}))
Pp("方法：5,810 個唯一母分子；8:2；無驗證集；超參數與停止 epoch 只在訓練集內以 3 折 CV 決定（骨架切分用 GroupKFold）；5 個種子取平均（Ens5）；隨機與骨架切分各 5 個切分。數值為 5 個切分的平均 ± 標準差。")
d.add_picture(f"{R}/Fig2_replacement_parity.png", width=Cm(16))
Pp("資料增強對照（腳本 71）：先切分、只增強訓練集——不增強 R² 0.675（隨機）／0.591（骨架）；所有增強方式都略差或持平（0.553–0.671）。先增強再切分則為 0.971–0.976。", b=False)
aug = pd.read_csv(f"{R}/augmentation_study.csv"); aug["kind"] = aug.split.str.extract(r"^(random|scaffold|rowsplit)")[0]; aug["order"] = aug.order.str.replace(r"\(rows;.*", "", regex=True)
a = aug.groupby(["order", "kind", "aug"])[["R2", "MAE", "RMSE"]].mean().round(3).reset_index(); T(a)
H("1.4 可直接貼用的英文段落", 2)
Pp("Methods（資料與驗證）", b=True)
Q("HDAC6 IC50 records were retrieved from ChEMBL (CHEMBL1865) and PubChem (UniProt Q9UBN7). Records were retained only if the relation was '=', the unit was nM, 0 < IC50 ≤ 10^6 nM, the assay type was binding (B), and no duplicate/validity flag was set. Structures were standardized with RDKit (largest fragment, neutralization, organic atoms only, MW 100–900) and parent molecules were identified by the first block of the InChIKey of the stereochemistry-stripped structure. Replicate measurements were aggregated by the median pIC50 (= 9 − log10 IC50[nM]); parents whose replicates spanned more than one log unit were removed, giving 5,810 unique parent compounds. Data were split 80/20 at the parent level before any augmentation or feature construction, so that all representations, conformers or docking poses of a parent molecule belong to one subset. Random and Bemis–Murcko scaffold splits (five seeds each) and a temporal split were evaluated. No validation set was taken from the test set: hyper-parameters and the stopping epoch were selected by 3-fold cross-validation inside the training set only. An independent external set of 1,425 BindingDB patent compounds not present in ChEMBL was used for external validation.")
Pp("Results（取代 Section 3.1 第一段）", b=True)
Q("Under this leakage-controlled protocol the interaction-aware predictor reached R² = 0.69 ± 0.02 (MAE 0.41, RMSE 0.59) on random splits and R² = 0.61 ± 0.03 (MAE 0.48, RMSE 0.67) on scaffold splits. On a temporal split and on the independent external set, performance was substantially lower (external R² < 0, MAE ≈ 0.6 pIC50 units), indicating that the predictor ranks compounds within the chemical space covered by the training data but cannot be relied upon for absolute potency of novel chemotypes. Predicted pIC50 values are therefore used here for relative prioritization only.")
Pp("回覆 R2-1（兩個版本，依你查程式的結果擇一）", b=True)
Q("[Version A — if you confirm the iterative procedure] We thank the reviewer for this important comment. On re-examining our implementation we found that the predictor had been trained with an iterative scheme in which the test compounds with the largest prediction errors were repeatedly moved into the training set, and that the dimensionality-reduction step had been fitted on all compounds. This makes the test set non-independent and inflates R². We reproduced this effect on the same data (Supplementary Fig. SX: loop-test R² rises from 0.65 to 0.986 while an untouched hold-out set remains at 0.71). We have therefore re-trained and re-evaluated the predictor with a leakage-controlled protocol (parent-level standardization/deduplication, split before augmentation, scaffold and temporal splits, MAE/RMSE, and an independent external set) and replaced Fig. 2 and Section 3.1 accordingly.")
Q("[Version B — if the original code cannot be recovered] We thank the reviewer… The original evaluation protocol could not be fully reconstructed and we cannot exclude that it allowed information leakage between the training and test sets. We have therefore re-trained and re-evaluated the predictor with a leakage-controlled protocol … and replaced Fig. 2 and Section 3.1 with the new results, which are substantially lower but defensible.")
Pp("注意：哪個版本成立只有你能確認。不要在查證之前宣稱成因。", b=True)

H("風險 2　pIC50 > 9.0 的預測缺乏資料支撐")
H("2.1 訓練資料的鋅結合基團分布（5,810 筆）", 2)
z = pd.read_csv(os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/data/processed/HDAC6_zbg_class.csv"); g = z.groupby("zbg").pIC50.agg(["count", "mean", "max", lambda x: int((x > 9).sum())]).round(2).reset_index(); g.columns = ["ZBG 類別", "化合物數", "平均 pIC50", "最大 pIC50", "pIC50>9 的數量"]; T(g)
Pp("全資料集只有 54/5,810（0.9%）超過 9.0，其中 50 個是異羥肟酸；硫醇／硫酯類 191 個，最大值恰為 9.0，沒有任何一個超過；醯肼只有 2 個。New Molecule 1（硫基，9.36）與 New Molecule 2（醯肼，9.07）都在這個稀疏區域外推。")
H("2.2 各類別的預測誤差（測試集，5 個切分平均）", 2)
zc = pd.read_csv(f"{R}/performance_by_ZBG_class.csv").reset_index(); T(zc)
Pp("骨架切分下，硫醇類 R² 僅 0.29（MAE 0.61）；清洗後的模型對硫醇類最高只預測到 9.0；醯肼類（n≈0.6／切分）誤差 2.5。")
H("2.3 適用範圍：與訓練集的最大 Tanimoto 相似度 vs 誤差", 2)
ad = pd.read_csv(f"{R}/applicability_domain.csv"); ad = ad[ad.kind.isin(["random", "scaffold", "external_scaffold"])]; T(ad)
d.add_picture(f"{R}/Fig_applicability_domain.png", width=Cm(15))
Pp("最大相似度 < 0.5 時 RMSE ≈ 0.85–1.0；≥ 0.7 時約 0.5。預測值 > 8.5 的化合物，實測 ≥ 8.5 的比例為 67%。")
H("2.4 可直接貼用的英文段落", 2)
Q("Predicted pIC50 values should be interpreted with caution. In our curated training set only 0.9% of compounds (54/5,810) have pIC50 > 9.0, 50 of which are hydroxamates; none of the 191 thiol/thioester-type compounds exceeds 9.0, and only two hydrazides are present. The thio- and hydrazide-based leads therefore lie outside the region where the predictor has been trained and validated; under scaffold-split validation the prediction error for compounds with max Tanimoto similarity < 0.5 to the training set is RMSE ≈ 0.9–1.0 pIC50 units. The potency values of New Molecules 1 and 2 are consequently presented as hypotheses with substantial uncertainty rather than as evidence of sub-nanomolar activity, and differences smaller than the model error (e.g., 9.36 vs 8.70) are not interpreted.")
Q("對 Fig. 3b：The enrichment of thio-based ZBGs among high-predicted-potency compounds may partly reflect extrapolation of the predictor rather than learned coordination chemistry; we have removed the statement that the embedding 'encoded quantum-mechanical preferences'.")
Pp("需要你提供：New Molecule 1/2 與整個生成庫的 SMILES，我即可算出每個候選的相似度、集成標準差與同工酶選擇性預測。", b=True)

H("風險 3　Fig. 4 與 Table 1 的不一致（審稿人 R1-2、R1-3）")
H("3.1 以同一方法重算參考藥（RDKit；與實驗值對照）", 2)
rf = pd.read_csv(f"{R}/reference_inhibitors_consistent.csv"); rf = rf.rename(columns={"cLogP_Crippen": "cLogP", "LogBB_Clark": "LogBB(Clark)", "inside_paper_sweet_spot": "在甜蜜點內", "HDAC6_IC50_nM_ChEMBL_mode": "實驗 IC50 (nM, ChEMBL)", "pIC50_exp": "實驗 pIC50"}); T(rf)
H("3.2 Table 1 與重算／文獻值的對照", 2)
T(pd.DataFrame([["Tubastatin A", "8.80", "7.82（15 nM）", "0.25", "−0.29", "在內"], ["Ricolinostat", "8.62", "8.33（4.7 nM）", "−0.83", "−0.82", "在外（TPSA 107.5）"], ["ACY-738", "8.60", "8.77（1.7 nM）", "−0.90", "−0.89", "在外（TPSA 87.1）"],
                ["Bavarostat（19F 類似物）", "8.70", "7.22（60 nM）", "−0.06", "−0.09", "在內"], ["ACY-775", "8.80", "未能在 ChEMBL 查到，請自行核對", "−0.70", "未算", "—"]],
                columns=["化合物", "Table 1 的 pIC50", "實驗 pIC50", "Table 1 LogBB", "重算 LogBB", "甜蜜點判定"]))
B("Tubastatin A：TPSA 57.5、cLogP 2.8，在你定義的甜蜜點（1<LogP<4、TPSA<70）之內，與正文『落在區間外、高親脂極端』矛盾；Table 1 的 LogBB 0.25 也與重算的 −0.29 不符，其他三個 LogBB 重算值幾乎吻合（差 ≤0.03），顯示你原本用的是同一公式，Tubastatin A 那一列很可能用了不同的結構或輸入。")
B("在區間外的是 Ricolinostat、ACY-738（以及 Citarinostat），原因是 TPSA 過高（107.5／87.1 Å²），不是親脂性。")
B("Table 1 的參考藥 pIC50 與 ChEMBL 實驗值相差最多 1.5 個 log（Bavarostat 8.70 vs 7.22；Tubastatin A 8.80 vs 7.82）。若這些是模型預測值，必須標示 'predicted' 並與實驗值並列；若宣稱為實驗值，則需要更正。")
B("Clark 的 LogBB 公式對 TPSA 單調，所以『TPSA 近零、LogBB 最大』是公式的必然結果，不是獨立驗證；請刪除『cross-validated』的說法，或補上獨立的 BBB 模型／實驗資料。")
H("3.3 可直接貼用的英文段落", 2)
Q("The CNS window (1.0 < cLogP < 4.0; TPSA < 70 Å²) was chosen to be deliberately stricter than the general CNS multiparameter-optimization guidance (CNS MPO, ref. 44; desirable TPSA 40–90 Å², ClogP ≤ 3) and is consistent with the commonly used TPSA ≲ 60–70 Å² guideline for brain-penetrant compounds [please verify and cite the original sources]. Using one consistent calculation for all compounds (RDKit Crippen logP and Ertl TPSA), Ricolinostat (TPSA 107.5 Å²), citarinostat (107.5 Å²) and ACY-738 (87.1 Å²) fall outside the window because of their polar surface area, whereas tubastatin A (TPSA 57.5 Å², cLogP 2.8) and the bavarostat analogue lie inside it (Table 1, revised). The LogBB estimate (Clark equation) is a monotonic function of TPSA and cLogP and is therefore reported as a derived quantity, not as independent evidence of BBB permeation. Reference pIC50 values are experimental values from ChEMBL; predicted values for generated compounds are labelled as such.")
H("作者待辦清單")
for t in ["確認 HDAC6 預測器是否用過『誤差最大的測試化合物搬進訓練集』的迴圈（把 HDAC6 版筆記本或訓練程式給我，我可逐行核對）。", "核對 Table 1 每一列的結構與 pIC50 來源，特別是 Tubastatin A 與 ACY-775。", "提供候選分子 SMILES，補適用範圍／選擇性／不確定度。", "檢查 MGI-CVAE 訓練中，是否有偽標籤（COCONUT）或對接姿勢重複列進測試集。", "引用甜蜜點準則時，核對 Wager 2010 與 TPSA 60–70 Å² 的原始出處。"]: B(t)
d.save(f"{R}/HDAC6_審稿風險處理報告.docx"); print("saved")
