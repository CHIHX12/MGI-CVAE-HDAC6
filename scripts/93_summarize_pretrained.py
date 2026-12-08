import pandas as pd, numpy as np, os
from scipy.stats import ttest_rel
R=os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/results"
S=pd.read_csv(f"{R}/metrics_tuned_v2_ecfp6_cnt.csv"); S=S[(S.model=="Ens5")&(~S.y_shuffled)&S.split.str.contains("_s")]; base=S[["split","subset","R2","MAE","Pearson"]]
M={}
def add(name,df): M[name]=df[["split","subset","R2","MAE","Pearson"]]
for v in ["dmpnn","chemeleon"]:
    f=f"{R}/metrics_chemprop_{v}.csv"
    if os.path.exists(f): add(f"Chemprop {v}", pd.read_csv(f))
f=f"{R}/metrics_feat_minimol.csv"
if os.path.exists(f):
    m=pd.read_csv(f); m=m[(m.model=="Ens5")&(~m.y_shuffled)&m.split.str.contains("_s")] if "model" in m else m; add("MiniMol+MLP", m)
f=f"{R}/metrics_tabpfn.csv"
if os.path.exists(f):
    t=pd.read_csv(f)
    for (mod,fs),g in t.groupby(["model","features"]): add(f"{mod} [{fs}]", g)
rows=[]
for name,df in M.items():
    for kind in ["random","scaffold"]:
        for sub in ["test","ext"]:
            a=df[(df.split.str.startswith(kind))&(df.subset==sub)].set_index("split"); b=base[(base.split.str.startswith(kind))&(base.subset==sub)].set_index("split")
            idx=a.index.intersection(b.index)
            if len(idx)<3: continue
            d=a.loc[idx].R2-b.loc[idx].R2
            rows.append((name,kind,sub,len(idx),round(a.loc[idx].R2.mean(),3),round(a.loc[idx].MAE.mean(),3),round(a.loc[idx].Pearson.mean(),3),f"{d.mean():+.3f}",f"{(d>0).sum()}/{len(idx)}",round(ttest_rel(a.loc[idx].R2,b.loc[idx].R2).pvalue,3)))
out=pd.DataFrame(rows,columns=["model","split","subset","n","R2","MAE","Pearson","dR2 vs ECFP6-MLP","wins","p"]); print(out.to_string(index=False)); out.to_csv(f"{R}/summary_pretrained.csv",index=False)
b=base.groupby([base.split.str[:3],"subset"])[["R2","MAE","Pearson"]].mean().round(3); print("\nECFP6-MLP baseline:\n",b)
