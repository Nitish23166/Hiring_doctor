# src/generate_embeddings.py
# Generates semantic embeddings for pre-filtered candidates and saves them to models/

import numpy as np
from tqdm import tqdm

from config import (
    DATA_PATH,
    EMBEDDINGS_PATH,
    CANDIDATE_IDS_PATH,
)
from parser import load_candidates
from feature_extractor import build_candidate_text
from semantic_ranker import model

# ── Keyword pre-filter (same logic as before) ─────────────────────────────────
KEYWORDS = {
    "retrieval": 5,
    "ranking": 5,
    "recommendation": 4,
    "search": 4,
    "information retrieval": 6,
    "learning-to-rank": 6,
    "embedding": 4,
    "embeddings": 4,
    "faiss": 6,
    "pinecone": 5,
    "vector search": 5,
    "reranking": 6,
    "sentence transformers": 4,
    "recommendation systems": 6,
}

MIN_SCORE = 10

# ── Step 1: Filter candidates ─────────────────────────────────────────────────
texts = []
ids   = []

print(f"Loading candidates from:\n  {DATA_PATH}\n")
print("Filtering candidates by keyword relevance...")

for candidate in tqdm(load_candidates(DATA_PATH)):
    try:
        text  = build_candidate_text(candidate)
        score = sum(weight for kw, weight in KEYWORDS.items() if kw in text)

        if score >= MIN_SCORE:
            ids.append(candidate["candidate_id"])
            texts.append(text)
    except Exception as e:
        continue  # skip malformed records

print(f"\n[OK] Selected {len(ids)} candidates from dataset")

# ── Step 2: Generate embeddings ───────────────────────────────────────────────
print("\nGenerating embeddings (this may take a few minutes)...")

embeddings = model.encode(
    texts,
    batch_size=128,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True,
)

# ── Step 3: Save to disk ──────────────────────────────────────────────────────
np.save(CANDIDATE_IDS_PATH, np.array(ids))
np.save(EMBEDDINGS_PATH, embeddings.astype(np.float32))

print(f"\n[OK] Saved {len(ids)} candidate IDs  -> {CANDIDATE_IDS_PATH}")
print(f"[OK] Saved embeddings shape {embeddings.shape} -> {EMBEDDINGS_PATH}")