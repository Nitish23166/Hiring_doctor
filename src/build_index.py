# src/build_index.py
# Builds a FAISS inner-product index from saved embeddings

import faiss
import numpy as np

from config import EMBEDDINGS_PATH, FAISS_INDEX_PATH

print(f"Loading embeddings from {EMBEDDINGS_PATH}...")
embeddings = np.load(EMBEDDINGS_PATH)

if embeddings.size == 0:
    raise ValueError("embeddings.npy is empty — run generate_embeddings.py first!")

dimension = embeddings.shape[1]
print(f"Building FAISS index  | dim={dimension} | vectors={embeddings.shape[0]}")

index = faiss.IndexFlatIP(dimension)
index.add(embeddings)

faiss.write_index(index, FAISS_INDEX_PATH)

print(f"[OK] FAISS index saved -> {FAISS_INDEX_PATH}")
print(f"     Total vectors indexed: {index.ntotal}")