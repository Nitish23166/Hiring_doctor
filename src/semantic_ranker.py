from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# all-mpnet-base-v2 is the highest-accuracy free sentence-transformer model:
# • 110M parameters  (vs 22M in MiniLM-L6-v2)
# • 768-dim vectors  (vs 384-dim)
# • ~10-15% better on semantic textual similarity benchmarks
# • Much better at understanding paraphrases, synonyms, and implied skills
model = SentenceTransformer(
    "sentence-transformers/all-mpnet-base-v2"
)

# Warmup: encode a dummy string so the first real query isn't slow
model.encode("warmup", normalize_embeddings=True)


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