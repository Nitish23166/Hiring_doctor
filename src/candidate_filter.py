from parser import load_candidates
from feature_extractor import build_candidate_text

PATH = r"C:\Users\nitish kumar yadav\Downloads\[PUB] India_runs_data_and_ai_challenge\[PUB] India_runs_data_and_ai_challenge\India_runs_data_and_ai_challenge\candidates.jsonl"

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
    "recommendation systems": 6
}

count = 0

for candidate in load_candidates(PATH):

    text = build_candidate_text(candidate)

    score = 0

    for kw, weight in KEYWORDS.items():
        if kw in text:
            score += weight

    if score >= 10:
        count += 1

print("Candidates:", count)