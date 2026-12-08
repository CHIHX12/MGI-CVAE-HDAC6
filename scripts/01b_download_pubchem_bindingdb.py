"""PubChem BioAssay -> HDAC6 (UniProt Q9UBN7) assays whose source is NOT ChEMBL (BindingDB patent assays).
ChEMBL-sourced PubChem AIDs (3485/3594) are mirrors of data already fetched from ChEMBL and are skipped."""
import os
import requests, pandas as pd, io, time, json
RAW=os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/data/raw"
aids=requests.get("https://pubchem.ncbi.nlm.nih.gov/rest/pug/assay/target/accession/Q9UBN7/aids/JSON",timeout=60).json()['IdentifierList']['AID']
meta=[]
for i in range(0,len(aids),100):
    r=requests.get("https://pubchem.ncbi.nlm.nih.gov/rest/pug/assay/aid/%s/summary/JSON"%",".join(map(str,aids[i:i+100])),timeout=120).json()
    meta+=r['AssaySummaries']['AssaySummary']
keep=[m['AID'] for m in meta if m.get('SourceName')!='ChEMBL']
print("non-ChEMBL AIDs:",len(keep))
frames=[]
for aid in keep:
    for k in range(3):
        try:
            t=requests.get(f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/assay/aid/{aid}/CSV",timeout=120).text; break
        except Exception as e: time.sleep(3)
    d=pd.read_csv(io.StringIO(t),low_memory=False)
    d=d[pd.to_numeric(d.PUBCHEM_RESULT_TAG,errors='coerce').notna()].copy()
    d['AID']=aid; d['source']=[m.get('SourceName') for m in meta if m['AID']==aid][0]
    frames.append(d); time.sleep(0.3)
df=pd.concat(frames,ignore_index=True)
df.to_csv(f"{RAW}/pubchem_HDAC6_Q9UBN7_nonChEMBL_raw.csv",index=False); print(df.shape); print(df['Standard Type'].value_counts())
