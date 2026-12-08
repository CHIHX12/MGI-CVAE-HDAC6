重新評分候選分子
1. 準備 CSV（欄位 name,smiles），例如 candidates/my_candidates.csv
2. 執行：cd <PROJECT_ROOT> && python scripts/97_score_candidates.py candidates/my_candidates.csv candidates/my
3. 輸出：candidates/my_scored.csv（全部欄位）與 candidates/my_table1.txt（可貼進 Table 1）
最終模型：results/final_models/（MLP、多任務），/root/chp_work/final/（D-MPNN、CheMeleon），皆以全部 5,810 個化合物訓練。
冒煙測試：example_smoke_test.csv（Ricolinostat 不在訓練集：預測 8.09，實驗 8.33）。
