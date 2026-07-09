# src/config.py
import os

# ── Paths ──────────────────────────────────────────────────────────────────
_SRC_DIR  = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_SRC_DIR)

DATA_PATH = os.path.join(_ROOT_DIR, "data", "candidates.jsonl")
JD_PATH   = os.path.join(_ROOT_DIR, "data", "job_description.txt")
MODEL_DIR = os.path.join(_ROOT_DIR, "models")

EMBEDDINGS_PATH     = os.path.join(MODEL_DIR, "embeddings.npy")
CANDIDATE_IDS_PATH  = os.path.join(MODEL_DIR, "candidate_ids.npy")
FAISS_INDEX_PATH    = os.path.join(MODEL_DIR, "candidate_index.faiss")

# ── Skills & Keywords ──────────────────────────────────────────────────────
JD_SKILLS = [
    "llm",
    "rag",
    "retrieval",
    "ranking",
    "search",
    "matching",
    "recommendation",
    "embedding",
    "embeddings",
    "vector search",
    "faiss",
    "bm25",
    "reranking",
    "nlp",
    "machine learning",
    "python",
    "sql"
]

PRODUCTION_KEYWORDS = [
    "production",
    "deployed",
    "deployment",
    "pipeline",
    "scalable",
    "distributed",
    "airflow",
    "spark",
    "kafka",
    "monitoring",
    "mlops",
    "serving"
]

STARTUP_KEYWORDS = [
    "startup",
    "ownership",
    "0-1",
    "greenfield",
    "founded",
    "built from scratch"
]

RETRIEVAL_KEYWORDS = [
    "retrieval",
    "ranking",
    "search",
    "recommendation",
    "matching",
    "embedding",
    "vector",
    "faiss",
    "bm25",
    "reranking"
]