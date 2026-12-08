"""8:2 train/test splits (NO validation set) on the 5,810 curated unique parents.
random82_s{k}   : random 80/20, seed k
scaffold82_s{k} : Bemis-Murcko scaffold split, scaffolds never shared. Scaffold groups larger than half the test size go to
                  train first (so the test set is not just one huge scaffold); the rest are shuffled with seed k and fill
                  train until 80% then test.
temporal82      : oldest 80% by first-publication year -> train, newest 20% -> test (year groups are not cut)
Columns hold 'train' / 'test'."""
import os
import random, numpy as np, pandas as pd
from collections import defaultdict
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog("rdApp.*")
P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
df = pd.read_csv(f"{P}/data/processed/HDAC6_clean_with_splits.csv")   # has smiles, scaffold, year, pIC50
N = len(df); n_tr = int(0.8 * N); n_te = N - n_tr
keep = ["parent", "chembl_id", "smiles", "pIC50", "n_meas", "n_assays", "n_docs", "year", "spread", "scaffold"]
out = df[keep].copy()

def random_split(seed):
    idx = np.random.RandomState(seed).permutation(N); lab = np.array(["test"] * N, dtype=object); lab[idx[:n_tr]] = "train"; return lab

def scaffold_split(seed):
    groups = defaultdict(list)
    for i, s in enumerate(df.scaffold.values): groups[s].append(i)
    big = sorted([g for g in groups.values() if len(g) > n_te / 2], key=len, reverse=True)
    small = [g for g in groups.values() if len(g) <= n_te / 2]; random.Random(seed).shuffle(small)
    lab = np.array(["test"] * N, dtype=object); used = 0
    for g in big + small:
        if used + len(g) <= n_tr: lab[g] = "train"; used += len(g)
    return lab

def temporal_split():
    y = df.year.fillna(df.year.median()).values; o = np.argsort(y, kind="stable"); c = n_tr
    while 0 < c < N and y[o[c]] == y[o[c - 1]]: c += 1
    lab = np.array(["test"] * N, dtype=object); lab[o[:c]] = "train"; return lab

for s in range(5):
    out[f"random82_s{s}"] = random_split(s); out[f"scaffold82_s{s}"] = scaffold_split(s)
out["temporal82"] = temporal_split()
out.to_csv(f"{P}/data/processed/HDAC6_clean_with_splits82.csv", index=False)

gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
bv = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in df.smiles]
rows = []
for c in [c for c in out.columns if c.endswith(tuple(f"_s{k}" for k in range(5))) or c == "temporal82"]:
    tr = np.where(out[c] == "train")[0]; te = np.where(out[c] == "test")[0]; trfp = [bv[i] for i in tr]
    ms = np.array([max(DataStructs.BulkTanimotoSimilarity(bv[i], trfp)) for i in te]); trs = set(out.scaffold.values[tr])
    rows.append(dict(split=c, n_train=len(tr), n_test=len(te), frac_test=len(te) / N, test_median_maxTanimoto=np.median(ms),
                     test_frac_maxTan_gt_0p7=np.mean(ms > .7), test_frac_scaffold_in_train=np.mean([x in trs for x in out.scaffold.values[te]]),
                     train_pIC50_mean=out.pIC50.values[tr].mean(), test_pIC50_mean=out.pIC50.values[te].mean()))
d = pd.DataFrame(rows); d.to_csv(f"{P}/results/split_diagnostics_82.csv", index=False); print(d.round(3).to_string(index=False))
