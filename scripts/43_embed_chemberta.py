"""Frozen ChemBERTa-77M-MTR (DeepChem; RoBERTa pretrained on 77M PubChem SMILES with multi-task physchem regression) embeddings:
mean-pooled (attention-masked) last hidden state, 384-d.  Input = standardised neutral parent SMILES.  No fine-tuning (frozen) -> no label information used."""
import os
import sys; sys.path[:0] = [p for p in [__import__("os").environ.get("HDAC6_PKGS", "")] if p]
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModel
P = os.environ.get("HDAC6_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); d = pd.read_csv(f"{P}/data/processed/HDAC6_clean_with_splits82.csv"); e = pd.read_csv(f"{P}/data/processed/HDAC6_external_with_scaffold.csv")
tok = AutoTokenizer.from_pretrained("DeepChem/ChemBERTa-77M-MTR"); m = AutoModel.from_pretrained("DeepChem/ChemBERTa-77M-MTR").cuda().eval()
@torch.no_grad()
def emb(smiles, bs=128):
    out = []
    for i in range(0, len(smiles), bs):
        b = tok(list(smiles[i:i + bs]), return_tensors="pt", padding=True, truncation=True, max_length=256).to("cuda")
        h = m(**b).last_hidden_state; mk = b["attention_mask"].unsqueeze(-1).float(); out.append(((h * mk).sum(1) / mk.sum(1)).cpu().numpy())
    return np.vstack(out)
A, B = emb(d.smiles.values), emb(e.smiles.values)
np.savez_compressed(f"{P}/data/processed/HDAC6_features_emb.npz", cberta=A, cberta_ext=B); print("ChemBERTa embeddings", A.shape, B.shape, "| mean abs", float(np.abs(A).mean()))
