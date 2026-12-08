"""Docking interaction-pattern features from KRINA (six physical terms H,V,I,E,P,M per residue) for the HDAC6 table and the external set.
Two variants:  dockS = pattern of the pose with the lowest six-term total (physical pick);  dockV = pattern of the engine's top-ranked pose (best docking score).
Per compound:  [residue x term entries for residues/terms present in >=2 % of ligands] + [6 per-term totals] + [score summaries] + [missing flag].
Compounds without a docking result (89 failed 3D prep, 2 above the torsion limit, a few failures) get column medians + missing flag = 1."""
import os
import json, re, collections, numpy as np, pandas as pd
P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); R = {}
for l in open(os.environ.get("KRINA_WORK", "/tmp/krina_hdac6") + "/dock_patterns.jsonl"):
    j = json.loads(l); R[j["id"]] = j
nh, ne = 5810, 1425; TERMS = "HVIEPM"
def parse(pat):
    d = {}
    for k, v in pat.items():
        m = re.match(r"([A-Z])_(\d+)_([A-Z0-9]+)_([HVIEPM])$", k)
        if m: d[(int(m.group(2)), m.group(3), m.group(4))] = v
    return d
def scal(r, which):
    s = np.array(r["six_total"], float); v = np.array(r["vina"], float); k = r["pick_six"] if which == "S" else 0
    return [v[0], np.nanmean(v[:3]), (v[1] - v[0]) if len(v) > 1 else 0.0, s[k], s[0], float(k), float(r["n_poses"]), float(np.nanmin(s) - s[0])]
SC = ["vina_top1", "vina_mean_top3", "vina_gap12", "six_total_pose", "six_total_pose1", "pick_index", "n_poses", "six_gain_vs_pose1"]
out = {}
for which in ("S", "V"):
    key = "pattern_six" if which == "S" else "pattern_vina"; pats = {i: parse(r[key]) for i, r in R.items()}
    cnt = collections.Counter(k for p in pats.values() for k in p); n = len(R); keep = sorted(k for k, c in cnt.items() if c / n >= 0.02); idx = {k: j for j, k in enumerate(keep)}
    names = [f"{t}_{a}{b}" for a, b, t in keep] + [f"tot_{t}" for t in TERMS] + SC + ["missing"]
    def build(prefix, N):
        X = np.full((N, len(names)), np.nan, np.float32)
        for i in range(N):
            r = R.get(f"{prefix}{i}")
            if r is None: X[i, -1] = 1.0; continue
            p = pats[f"{prefix}{i}"]; row = np.zeros(len(names), np.float32)
            for k, v in p.items():
                if k in idx: row[idx[k]] = v
            for tj, t in enumerate(TERMS): row[len(keep) + tj] = sum(v for k, v in p.items() if k[2] == t)
            row[len(keep) + 6: len(keep) + 6 + len(SC)] = scal(r, which); X[i] = row
        return X
    A, B = build("c", nh), build("e", ne); med = np.nanmedian(np.vstack([A, B]), axis=0)
    for X in (A, B):
        bad = np.isnan(X); X[bad] = np.take(med, np.where(bad)[1])
    out[f"dock{which}"] = A; out[f"dock{which}_ext"] = B; out[f"dock{which}_names"] = np.array(names)
    print(f"dock{which}: {A.shape[1]} features | residue-term columns kept {len(keep)} | missing: ChEMBL {int(A[:, -1].sum())}, external {int(B[:, -1].sum())}")
np.savez_compressed(f"{P}/data/processed/HDAC6_features_dock.npz", **out)
