"""Encode the released corpus with one dense model. Usage (repo root): python 35_encode_dense.py <hf id> <name> <prefix: e5|none>"""
import csv, sys
import numpy as np, torch
from sentence_transformers import SentenceTransformer
csv.field_size_limit(10**9)
model_id, name, style = sys.argv[1:4]
texts = [r["text"] for r in csv.DictReader(open("submission/corpus.csv", encoding="utf-8"))]
m = SentenceTransformer(model_id, device="mps" if torch.backends.mps.is_available() else "cpu")
if name == "bge" and torch.backends.mps.is_available():
    m.half()  # float16: faster, rows are stored as float16 anyway
m.max_seq_length = min(m.max_seq_length or 512, 512)
pre = "passage: " if style == "e5" else ""
parts = []
for s in range(0, len(texts), 3200):
    parts.append(m.encode([pre + t for t in texts[s:s + 3200]], batch_size=32, normalize_embeddings=True,
                          convert_to_numpy=True, show_progress_bar=False).astype("float16"))
    print(name, min(s + 3200, len(texts)), "/", len(texts), flush=True)
np.save(f"corpus_md_build/data/emb_{name}_released.npy", np.vstack(parts))
print(name, "done")
