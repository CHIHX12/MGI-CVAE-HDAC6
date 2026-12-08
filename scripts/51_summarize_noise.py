"""Paired comparison of noise-aware / self-training variants against the MSE baseline (same split, same config, same features, Ens5)."""
import os
import json, numpy as np, pandas as pd
from scipy.stats import ttest_rel, wilcoxon
P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); R = f"{P}/results"; SPEC = "ecfp6c_fcfp4c_ap_tt_maccs_avalon_erg_desc"
V = pd.read_csv(f"{R}/metrics_noise.csv"); B = pd.read_csv(f"{R}/metrics_feat_{SPEC}.csv"); B = B[B.model == "Ens5"].assign(variant="V0_baseline_MSE")
cols = ["split", "variant", "subset", "R2", "MAE", "RMSE", "Pearson"]; A = pd.concat([B[cols], V[cols]]); A["kind"] = A.split.str.split("_s").str[0].str.replace("82", "")
pd.set_option("display.width", 220)
ms = lambda x: f"{x.mean():.3f}±{x.std():.3f}" if len(x) > 1 else f"{x.mean():.3f}"
for sub in ("test", "ext"):
    t = A[A.subset == sub].groupby(["variant", "kind"])[["R2", "MAE"]].agg(ms).unstack("kind"); print(f"\n===== {sub.upper()}: mean±SD over split seeds =====\n", t.to_string())
print("\n===== PAIRED difference vs baseline (test), variant - baseline; positive R2 / negative MAE = better =====")
rows = []
for kind in ("random", "scaffold", "temporal"):
    for v in [x for x in A.variant.unique() if x != "V0_baseline_MSE"]:
        a = A[(A.variant == v) & (A.kind == kind) & (A.subset == "test")].set_index("split"); b = A[(A.variant == "V0_baseline_MSE") & (A.kind == kind) & (A.subset == "test")].set_index("split")
        j = a.index.intersection(b.index)
        if len(j) == 0: continue
        dR, dM = (a.loc[j, "R2"] - b.loc[j, "R2"]).values, (a.loc[j, "MAE"] - b.loc[j, "MAE"]).values
        p = ttest_rel(a.loc[j, "R2"], b.loc[j, "R2"]).pvalue if len(j) > 2 else np.nan
        rows.append(dict(kind=kind, variant=v, n=len(j), dR2=f"{dR.mean():+.4f}±{dR.std():.4f}" if len(j) > 1 else f"{dR.mean():+.4f}", dMAE=f"{dM.mean():+.4f}", wins=f"{(dR > 0).sum()}/{len(j)}", paired_t_p=round(p, 3) if p == p else None))
print(pd.DataFrame(rows).to_string(index=False))
n = V[(V.variant == "V3_huber_clean") & (V.subset == "test")]
print("\nV3 label-cleaning diagnostics (fraction of training labels down-weighted per round):")
for _, r in n.iterrows():
    try: print("  ", r.split, [(i["round"], round(i["frac_downweighted"], 3), round(i["robust_sigma"], 3), round(i["oof_R2"], 3)) for i in json.loads(r.note)])
    except Exception: pass
print("\nSelf-training pool usage:", V[(V.variant == "V4_selftrain_it1") & (V.subset == "test")][["split", "pool_used", "pool_removed"]].to_string(index=False))
