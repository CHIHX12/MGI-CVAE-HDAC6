# MGI-CVAE: interaction-aware generative design of putative CNS-penetrant HDAC6 inhibitors

Code and data for:

> Chih-Yang Cheng, Wen-Hsin Chen, Yi-Huan Wu\* and Feng-Yin Li\*.<br>
> \*Corresponding authors.
> *Interaction-Aware Deep Generative Design with Physics-Guided Zinc-Binding-Group Substitution for
> Putative CNS-Penetrant HDAC6 Inhibitors.*
> **Journal of the Chinese Chemical Society**, 2026 (accepted 24 November 2026; in press).<br>
> DOI: [10.1002/jccs.70311](https://doi.org/10.1002/jccs.70311) — the DOI resolves once the article is online.

> **Licensing is split.** The code is MIT (`LICENSE`). The data files are **not** — they are
> adaptations of ChEMBL, which is CC BY-SA 3.0, and share-alike propagates. See `LICENSE-DATA`
> and the Licensing section below before redistributing anything in `data/` or `results/`.

This repository contains the curation pipeline, the leakage-controlled evaluation, the docking
protocol, the trained predictors and the figure scripts, so that every value quoted in the paper can be
regenerated from the raw database downloads included here.

> **Scope.** This is a computational study. The two reported candidates are **hypotheses**: their
> potency, isoform selectivity, binding mode and brain exposure have not been measured. The repository
> deliberately includes the negative results reported in the paper — the predictor has no useful
> absolute accuracy on an independent external set, and one of the two candidates does not coordinate
> the catalytic zinc in its best-scoring redocked pose.

---

## Layout

| Path | Contents |
|---|---|
| `scripts/` | 85 numbered Python scripts, the whole pipeline in execution order |
| `data/raw/` | The database downloads **as they stood on 12 November 2026** |
| `data/processed/` | Curated per-isoform pIC50 tables, splits, feature matrices, generated library |
| `docking/receptor/` | Receptor preparation from PDB 5EDU, including the Zn-site protonation fix |
| `docking/leads_poses/` | Docked poses of the two candidates and their hydroxamate parents |
| `docking/out/` | Per-ligand docking interaction features (`dock_features.jsonl`) |
| `candidates/` | Generated candidate tables and scoring output |
| `results/` | Every result table, curation log and run log the paper draws on |
| `results/final_models/` | All trained predictors: the ECFP6-MLP and multi-task ensembles (`mlp_ens5.pt`, `mt_ens5.pt`) and the CheMeleon and D-MPNN replicates (`chemeleon/`, `dmpnn/`) that make up the consensus |

Scripts are numbered in dependency order. `01*` downloads, `02`–`04` curate and featurise, `05`–`17`
and `40`–`53` train and evaluate the predictors, `20`–`23` prepare the receptor and dock the library,
`31`/`52`/`103` are the multi-task isoform models, `70`–`78` are the leakage and transfer-learning
controls, `96`–`101` train the final predictors and score the candidates, and `115`–`122` produce the
manuscript figures and tables.

## Running it

Every script resolves the project root from its own location, so a plain clone works:

```bash
git clone <this repository>
cd <repository>
python scripts/02_clean.py
```

To run against a tree somewhere else, set `HDAC6_ROOT`:

```bash
HDAC6_ROOT=/path/to/data python scripts/02_clean.py
```

Two scripts in the docking-feature line depend on software that is **not** distributed here, and read
their locations from the environment:

| Variable | Needed by | Meaning |
|---|---|---|
| `CHP_FINAL` | `97` | The graph models; **defaults to `results/final_models/`, so it already works** |
| `CHEMPROP_BIN` | `78`, `97` | The `chemprop` executable; defaults to `chemprop` on `PATH` |
| `KRINA_ROOT`, `KRINA_WORK` | `80`–`85` | A checkout of the `multi_dock_pose_selector` interaction scorer, and a scratch directory |
| `RECEPTOR_PDBQT` | `83` | Prepared receptor PDBQT; defaults to `docking/receptor/receptor_final.pdbqt` |
| `CHP_RUNS`, `CHP_WORK` | `94` | Chemprop per-split run outputs, not bundled (large) |
| `LIBDIR` | `121` | The CVAE sampling output; the derived library is already in `data/processed/generated_library_zbg.csv` |
| `TABPFN_WEIGHTS`, `VINA_GPU_DIR`, `PDB2PQR_BIN`, `HDAC6_PKGS`, `HDAC6_CACHE` | various | External tool weights, builds and caches |

**The consensus predictor is self-contained.** Its three members and the multi-task isoform model are
all in `results/final_models/`, so `scripts/97_score_candidates.py` reproduces the published candidate
scores (pIC50 7.79 and 7.46) without any additional download. Only inference weights (`best.pt`) are
shipped; the Lightning training checkpoints are not needed for any published number and are available
on request. See `candidates/README.md`.

Other external tools used by the pipeline, to be installed separately: RDKit, PyTorch, AutoDock Vina
1.1.2 (re-run with 1.2.7), Open Babel, PDB2PQR/PROPKA, Chemprop v2, and PyMOL (open-source build) for
the pose renders.

## Data provenance

| Source | Detail |
|---|---|
| ChEMBL | Target CHEMBL1865 (HDAC6) plus CHEMBL325, CHEMBL1937, CHEMBL1829, CHEMBL3192, CHEMBL5103 (HDAC1, 2, 3, 8, 10). Retrieved via the ChEMBL web services on **12 November 2026** |
| PubChem / BindingDB | HDAC6 (UniProt Q9UBN7) assays whose source is not ChEMBL; the independent external set of 1,425 compounds |
| PDB | **5EDU** — human HDAC6 catalytic domain 2 with trichostatin A, 2.79 Å |
| COCONUT | The 100,000 unlabelled natural products used for pseudo-labelling are **not** redistributed here; see the paper for the release used |

The raw downloads are included on purpose. ChEMBL is a living database, so without the snapshot above
the curated tables can be approximated but not reproduced.

## What is deliberately not here

- **DrugBAN.** Used only for benchmark comparison. It is third-party code and is not redistributed;
  obtain it from its own repository. Only our adapter, `scripts/109_drugban_adapted.py`, is included.
- **COCONUT.** Not redistributed; see above.
- **The manuscript, figures and supplementary files.** Copyright rests with the publisher.
- **Lightning training checkpoints and superseded experiment runs.** The `best-*.ckpt` / `last.ckpt`
  files carry optimiser state and are about 110 MB each; the inference weights (`best.pt`) are included
  instead. For each replicate `best` and `last` were verified byte-identical. Not needed to reproduce
  any published value; available from the authors on request.
- **HDAC4, HDAC5, HDAC7, HDAC9 and HDAC11.** Downloaded during the family sweep but not used in the
  paper, whose multi-task model covers HDAC6 and HDAC1, 2, 3, 8 and 10 only.

## Licensing — please read, it is not uniform

| Material | Licence |
|---|---|
| Everything in `scripts/` | MIT — see `LICENSE` |
| ChEMBL-derived files in `data/` and `results/` | **CC BY-SA 3.0 Unported**, inherited from ChEMBL's share-alike terms — see `LICENSE-DATA` |
| The BindingDB-derived external set | Creative Commons Attribution, with attribution to BindingDB — see `LICENSE-DATA` |
| PDB 5EDU coordinates | Public domain per the RCSB PDB terms |

ChEMBL is distributed under a **share-alike** licence, which propagates to adaptations. The curated
bioactivity tables here are adaptations of ChEMBL, so they cannot be placed under MIT or CC0. If you
redistribute them, the same share-alike condition applies to you.

## Citing

Please cite the article (see the top of this file) and, if you use the code or data directly, the
archived release. `CITATION.cff` carries both. Please also cite the underlying data sources: ChEMBL,
PubChem, BindingDB, the RCSB PDB entry 5EDU, and COCONUT.
