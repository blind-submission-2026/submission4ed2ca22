"""Step 07: Bio-ClinicalBERT embeddings of concept names (final-layer [CLS], 768-d), frozen during training.

Output: data/processed/mimic/concept_bert.pt (float tensor [n_concepts, 768], row = cid)
"""
import sys
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
MODEL = "emilyalsentzer/Bio_ClinicalBERT"


def main(proc=ROOT / "data/processed/mimic"):
    concepts = pd.read_csv(Path(proc) / "concepts.csv").sort_values("cid")
    tok = AutoTokenizer.from_pretrained(MODEL)
    bert = AutoModel.from_pretrained(MODEL).eval()
    names = [c.lower().replace("%", "percent") for c in concepts["concept"]]
    with torch.no_grad():
        enc = tok(names, padding=True, truncation=True, return_tensors="pt")
        emb = bert(**enc).last_hidden_state[:, 0, :]
    torch.save(emb, Path(proc) / "concept_bert.pt")
    print(emb.shape)


if __name__ == "__main__":
    main(*sys.argv[1:])
