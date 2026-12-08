# Scoring candidate molecules with the validated consensus predictor

## What is in this directory

| File | Contents |
|---|---|
| `my.csv` | **The two candidates reported in the paper**, their hydroxamate parents, and the as-written (radical-bearing) SMILES from the thesis for comparison |
| `my_scored.csv` | Full scoring output for `my.csv` — all columns |
| `my_scored_leads_only.csv` | The same, restricted to New Molecule 1 and 2 |
| `my_table1.txt` | Formatted rows for Table 1 of the paper |
| `example_smoke_test.csv` | Five reference compounds for checking that the pipeline works |
| `example_scored.csv`, `example_table1.txt` | Scoring output for the smoke test |

The `my*` prefix is simply the output prefix passed to the scoring script (see below); despite the name,
`my.csv` and its outputs are the paper's own data. The values in `my_scored_leads_only.csv` are the ones
quoted in the article: pIC50 7.79 and 7.46, LogBB −0.19 and −0.45, TPSA 62.2 and 63.3 Å².

## Scoring your own molecules

1. Prepare a CSV with the columns `name,smiles`, for example `candidates/my_candidates.csv`.

2. Run the scoring script with the input file and an output prefix:

   ```bash
   python scripts/97_score_candidates.py candidates/my_candidates.csv candidates/my_candidates
   ```

3. You get `candidates/my_candidates_scored.csv` (all columns) and
   `candidates/my_candidates_table1.txt` (formatted for a Table 1 row).

## The models it uses

All of them are trained on the full set of 5,810 curated HDAC6 compounds, and all are included in this
archive under `results/final_models/`:

| Model | Location | Role |
|---|---|---|
| ECFP6-MLP, 5-member ensemble | `results/final_models/mlp_ens5.pt` | consensus member |
| CheMeleon fine-tuned, 5 replicates | `results/final_models/chemeleon/replicate_{0..4}/model_0/best.pt` | consensus member |
| D-MPNN, 5 replicates | `results/final_models/dmpnn/replicate_{0..4}/model_0/best.pt` | consensus member |
| Multi-task isoform model | `results/final_models/mt_ens5.pt` | HDAC6-vs-isoform selectivity |

The consensus prediction is the mean of the three members' ensemble means. The scoring script finds the
graph models under `results/final_models/` by default; set `CHP_FINAL` to point elsewhere if you have
moved them. The Chemprop command is taken from `CHEMPROP_BIN` (default `chemprop`).

Only the inference weights (`best.pt`) are included. The Lightning training checkpoints
(`best-*.ckpt` / `last.ckpt`, about 110 MB each) also carry optimiser state, are not needed to
reproduce any published number, and are available from the authors on request. For each replicate the
`best` and `last` checkpoints were verified to be byte-identical, so no information is lost by omitting
them.

## Smoke test

`example_smoke_test.csv` holds five reference compounds, two of which are absent from the training set:

```bash
python scripts/97_score_candidates.py candidates/example_smoke_test.csv candidates/example
```

Ricolinostat is not in the curated set and scores **8.09** against an experimental **8.33**, which is
the quickest check that the models load and the pipeline runs end to end. Note that this is one
compound, not a validation: the article reports that on an independent external set of 1,425 BindingDB
compounds the predictor's absolute error is no better than a constant predictor, and that predicted
potencies are therefore used only for relative ranking.
