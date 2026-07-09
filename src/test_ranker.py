from parser import load_candidates
from feature_extractor import build_candidate_text

from semantic_ranker import (
    get_embedding,
    similarity_score
)

from scorer import (
    retrieval_score,
    production_score,
    behavioral_score,
    assessment_score
)

# Dataset Path
PATH = r"C:\Users\nitish kumar yadav\Downloads\[PUB] India_runs_data_and_ai_challenge\[PUB] India_runs_data_and_ai_challenge\India_runs_data_and_ai_challenge\candidates.jsonl"

# Load JD
with open(
    "data/job_description.txt",
    "r",
    encoding="utf-8"
) as f:
    jd_text = f.read()

# JD Embedding
jd_embedding = get_embedding(jd_text)

top_candidates = []

print("Ranking first 100 candidates...\n")

for idx, candidate in enumerate(load_candidates(PATH)):

    # For testing only
    if idx >= 100:
        break

    text = build_candidate_text(candidate)

    # Candidate embedding
    candidate_embedding = get_embedding(text)

    # Semantic score
    semantic = similarity_score(
        candidate_embedding,
        jd_embedding
    )

    # Additional scores
    retrieval = retrieval_score(text)

    production = production_score(text)

    behavior = behavioral_score(candidate)

    assessment = assessment_score(candidate)

    # Final score
    score = (
        semantic * 70
        + retrieval * 1
        + production * 0.8
        + behavior * 0.15
        + assessment * 0.1
    )

    top_candidates.append(
        {
            "id": candidate["candidate_id"],
            "score": round(score, 2),
            "semantic": round(semantic, 3),
            "retrieval": retrieval,
            "production": production,
            "behavior": round(behavior, 2),
            "assessment": round(assessment, 2)
        }
    )

# Sort descending
top_candidates.sort(
    key=lambda x: x["score"],
    reverse=True
)

print("\n========== TOP 10 CANDIDATES ==========\n")

for rank, candidate in enumerate(top_candidates[:10], start=1):

    print(f"Rank #{rank}")

    print(f"ID: {candidate['id']}")

    print(f"Final Score: {candidate['score']}")

    print(f"Semantic: {candidate['semantic']}")

    print(f"Retrieval: {candidate['retrieval']}")

    print(f"Production: {candidate['production']}")

    print(f"Behavior: {candidate['behavior']}")

    print(f"Assessment: {candidate['assessment']}")

    print("-" * 50)

    print("\n\n===== TOP CANDIDATE DETAILS =====\n")

top_id = top_candidates[0]["id"]

for candidate in load_candidates(PATH):

    if candidate["candidate_id"] == top_id:

        print("ID:", candidate["candidate_id"])

        print("\nHEADLINE:")
        print(candidate["profile"]["headline"])

        print("\nSUMMARY:")
        print(candidate["profile"]["summary"])

        print("\nSKILLS:")
        for skill in candidate["skills"]:
            print("-", skill["name"])

        print("\nCAREER HISTORY:")
        for job in candidate["career_history"]:
            print("\nTITLE:", job["title"])
            print(job["description"])

        break