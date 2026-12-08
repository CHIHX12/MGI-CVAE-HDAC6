"""Download (1) UniProt sequences of all 11 zinc-dependent human HDACs and (2) ChEMBL activities of HDAC4/5/7/9/11 (the other six were downloaded earlier); curate with 02_clean.curate()."""
import os
import sys, time, requests, pandas as pd, json
sys.path.insert(0, os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/scripts"); import importlib; C = importlib.import_module("02_clean")
OUT = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/data/raw"; PR = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/data/processed"
UNI = {"HDAC1": "Q13547", "HDAC2": "Q92769", "HDAC3": "O15379", "HDAC4": "P56524", "HDAC5": "Q9UQL6", "HDAC6": "Q9UBN7", "HDAC7": "Q8WUI4", "HDAC8": "Q9BY41", "HDAC9": "Q9UKV0", "HDAC10": "Q969S8", "HDAC11": "Q96DB2"}
seqs = {}
for g, u in UNI.items():
    t = requests.get(f"https://rest.uniprot.org/uniprotkb/{u}.fasta", timeout=60).text.split("\n"); seqs[g] = dict(uniprot=u, sequence="".join(t[1:]), header=t[0]); print(g, u, len(seqs[g]["sequence"]), t[0][:70])
json.dump(seqs, open(f"{PR}/HDAC_family_sequences.json", "w"), indent=1)
NEW = {"HDAC4": "CHEMBL3524", "HDAC5": "CHEMBL2563", "HDAC7": "CHEMBL2716", "HDAC9": "CHEMBL4145", "HDAC11": "CHEMBL3310"}
for name, tid in NEW.items():
    rows, url, params = [], "https://www.ebi.ac.uk/chembl/api/data/activity.json", {"target_chembl_id": tid, "limit": 1000}
    while url:
        for _ in range(5):
            try: r = requests.get(url, params=params, timeout=120); r.raise_for_status(); break
            except Exception as e: print("retry", e); time.sleep(5)
        d = r.json(); rows += d["activities"]; nxt = d["page_meta"]["next"]; url = "https://www.ebi.ac.uk" + nxt if nxt else None; params = None
    df = pd.DataFrame(rows)
    for c in df.columns:
        if df[c].map(lambda x: isinstance(x, (list, dict))).any(): df[c] = df[c].astype(str)
    p = f"{OUT}/chembl_{name}_{tid}_activities_raw.csv"; df.to_csv(p, index=False); print(name, df.shape, flush=True)
    C.curate(p, name)
