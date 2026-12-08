"""Download ALL bioactivity records (no filtering) for HDAC isoforms from ChEMBL REST API.
Raw dumps are stored untouched; cleaning happens in 02_clean.py."""
import requests, pandas as pd, time, sys, os
OUT = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/data/raw"
TARGETS = {"HDAC6":"CHEMBL1865","HDAC1":"CHEMBL325","HDAC2":"CHEMBL1937",
           "HDAC3":"CHEMBL1829","HDAC8":"CHEMBL3192","HDAC10":"CHEMBL5103"}
BASE = "https://www.ebi.ac.uk/chembl/api/data/activity.json"
def fetch(tid):
    rows, url = [], BASE
    params = {"target_chembl_id": tid, "limit": 1000}
    while url:
        for attempt in range(5):
            try:
                r = requests.get(url, params=params, timeout=120); r.raise_for_status(); break
            except Exception as e:
                print("retry", e, file=sys.stderr); time.sleep(5)
        else: raise RuntimeError("failed")
        d = r.json(); rows += d["activities"]
        nxt = d["page_meta"]["next"]
        url = "https://www.ebi.ac.uk" + nxt if nxt else None; params = None
        print(tid, len(rows), "/", d["page_meta"]["total_count"], flush=True)
    return pd.DataFrame(rows)
for name, tid in TARGETS.items():
    df = fetch(tid)
    # flatten the nested list columns to strings for CSV
    for c in df.columns:
        if df[c].map(lambda x: isinstance(x,(list,dict))).any(): df[c] = df[c].astype(str)
    df.to_csv(f"{OUT}/chembl_{name}_{tid}_activities_raw.csv", index=False)
    print(name, df.shape)
