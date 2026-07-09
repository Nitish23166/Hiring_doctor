from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)


def get_embedding(text):
    return model.encode(
        text,
        normalize_embeddings=True
    )


def similarity_score(
    candidate_embedding,
    jd_embedding
):
    return float(
        cosine_similarity(
            [candidate_embedding],
            [jd_embedding]
        )[0][0]
    )