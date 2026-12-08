"""Features + splits for HDAC6 QSAR.

Splits are made on UNIQUE PARENT compounds (one row per 2D parent, see 02_clean.py) and *before* any
featurisation/model fitting; no augmentation, conformers or docking poses are used, so a parent can only
ever live in one subset.

random_s{k}   : random 7:2:1 (seed k)
scaffold_s{k} : Bemis-Murcko scaffold split 7:2:1, scaffolds never shared between subsets
                (Chemprop 'scaffold_balanced': scaffold sets larger than half the val/test size go to
                train first, the remaining sets are shuffled with seed k)
temporal      : by first publication year of the compound (oldest 70% train, next 20% val, newest 10% test)
"""
import os
import numpy as np, pandas as pd, random
from collections import defaultdict
from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import AllChem, Descriptors, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
RDLogger.DisableLog("rdApp.*")
P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
df = pd.read_csv(f"{P}/data/processed/HDAC6_clean.csv")
ext = pd.read_csv(f"{P}/data/processed/HDAC6_external_bindingdb_clean.csv")
N = len(df); FR = (0.7, 0.2, 0.1); SEEDS = range(5)


def scaffold(smi):
    m = Chem.MolFromSmiles(smi)
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
    except Exception:
        return ""


df["scaffold"] = df.smiles.map(scaffold)
ext["scaffold"] = ext.smiles.map(scaffold)


def random_split(n, seed):
    rng = np.random.RandomState(seed); idx = rng.permutation(n)
    a, b = int(FR[0] * n), int((FR[0] + FR[1]) * n)
    lab = np.empty(n, dtype=object); lab[idx[:a]] = "train"; lab[idx[a:b]] = "val"; lab[idx[b:]] = "test"
    return lab


def scaffold_split(scaf, seed):
    n = len(scaf); groups = defaultdict(list)
    for i, s in enumerate(scaf): groups[s].append(i)
    n_tr, n_va = int(FR[0] * n), int(FR[1] * n)
    big = [g for g in groups.values() if len(g) > n_va / 2]
    small = [g for g in groups.values() if len(g) <= n_va / 2]
    random.Random(seed).shuffle(big); random.Random(seed).shuffle(small)
    big.sort(key=len, reverse=True)
    lab = np.empty(n, dtype=object); tr = va = 0; used = [0, 0, 0]
    for g in big + small:
        if used[0] + len(g) <= n_tr: k, t = 0, "train"
        elif used[1] + len(g) <= n_va: k, t = 1, "val"
        else: k, t = 2, "test"
        used[k] += len(g); lab[g] = t
    return lab


def temporal_split(year):
    y = year.fillna(year.median()).values; order = np.argsort(y, kind="stable"); n = len(y)
    a, b = int(FR[0] * n), int((FR[0] + FR[1]) * n)
    # move the cut points so that one publication year is never cut in the middle
    def snap(c):
        while c < n and c > 0 and y[order[c]] == y[order[c - 1]]: c += 1
        return c
    a = snap(a); b = snap(b)
    lab = np.empty(n, dtype=object); lab[order[:a]] = "train"; lab[order[a:b]] = "val"; lab[order[b:]] = "test"
    return lab


for s in SEEDS:
    df[f"random_s{s}"] = random_split(N, s)
    df[f"scaffold_s{s}"] = scaffold_split(df.scaffold.values, s)
df["temporal"] = temporal_split(df.year)

# ---------- features ----------
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
names = [n for n, _ in Descriptors.descList]


def feats(smiles):
    fps, desc, bv = [], [], []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        fps.append(gen.GetCountFingerprintAsNumPy(m).astype(np.uint8))
        bv.append(gen.GetFingerprint(m))
        d = []
        for n, f in Descriptors.descList:
            try: d.append(f(m))
            except Exception: d.append(np.nan)
        desc.append(d)
    D = np.array(desc, dtype=np.float64); D[~np.isfinite(D)] = np.nan
    return np.array(fps), D, bv


Xc, Dd, bv = feats(df.smiles); Xce, Dde, bve = feats(ext.smiles)
med = np.nanmedian(Dd, axis=0); Dd = np.where(np.isnan(Dd), med, Dd); Dde = np.where(np.isnan(Dde), med, Dde)
lo, hi = np.percentile(Dd, 0.5, axis=0), np.percentile(Dd, 99.5, axis=0)
Dd = np.clip(Dd, lo, hi); Dde = np.clip(Dde, lo, hi)
keep = Dd.std(0) > 0; Dd, Dde = Dd[:, keep], Dde[:, keep]
np.savez_compressed(f"{P}/data/processed/HDAC6_features.npz", Xc=Xc, D=Dd, Xce=Xce, De=Dde,
                    desc_names=np.array(names)[keep])

# ---------- similarity diagnostics (leakage check) ----------
def max_sim(test_idx, train_idx):
    out = []
    trfp = [bv[i] for i in train_idx]
    for i in test_idx: out.append(max(DataStructs.BulkTanimotoSimilarity(bv[i], trfp)))
    return np.array(out)

rows = []
for kind in ["random", "scaffold"]:
    for s in SEEDS:
        lab = df[f"{kind}_s{s}"].values
        tr = np.where(lab == "train")[0]; te = np.where(lab == "test")[0]
        ms = max_sim(te, tr)
        trs = set(df.scaffold.values[tr]); share = np.mean([x in trs for x in df.scaffold.values[te]])
        rows.append(dict(split=f"{kind}_s{s}", n_train=len(tr), n_val=int((lab == "val").sum()), n_test=len(te),
                         test_median_maxTanimoto=np.median(ms), test_frac_maxTan_gt_0p7=np.mean(ms > .7),
                         test_frac_scaffold_in_train=share))
lab = df.temporal.values; tr = np.where(lab == "train")[0]; te = np.where(lab == "test")[0]; ms = max_sim(te, tr)
rows.append(dict(split="temporal", n_train=len(tr), n_val=int((lab == "val").sum()), n_test=len(te),
                 test_median_maxTanimoto=np.median(ms), test_frac_maxTan_gt_0p7=np.mean(ms > .7),
                 test_frac_scaffold_in_train=np.mean([x in set(df.scaffold.values[tr]) for x in df.scaffold.values[te]])))
allidx = np.arange(N); ms = np.array([max(DataStructs.BulkTanimotoSimilarity(b, bv)) for b in bve])
rows.append(dict(split="external_vs_all_ChEMBL", n_train=N, n_val=0, n_test=len(ext), test_median_maxTanimoto=np.median(ms),
                 test_frac_maxTan_gt_0p7=np.mean(ms > .7),
                 test_frac_scaffold_in_train=np.mean([x in set(df.scaffold) for x in ext.scaffold])))
sd = pd.DataFrame(rows); sd.to_csv(f"{P}/results/split_diagnostics.csv", index=False); print(sd.round(3).to_string())
df.to_csv(f"{P}/data/processed/HDAC6_clean_with_splits.csv", index=False)
ext.to_csv(f"{P}/data/processed/HDAC6_external_with_scaffold.csv", index=False)
print("n scaffolds:", df.scaffold.nunique(), "acyclic:", (df.scaffold == "").sum())
