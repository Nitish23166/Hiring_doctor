# src/pipeline.py
# Full end-to-end ranking pipeline for Hiring Doctor
# Usage: results = run_pipeline(jd_text, top_n=20, filters=None)

import json
import numpy as np

from config import (
    DATA_PATH,
    EMBEDDINGS_PATH,
    CANDIDATE_IDS_PATH,
    JD_SKILLS,
    RETRIEVAL_KEYWORDS,
    PRODUCTION_KEYWORDS,
)
from parser import load_candidates
from feature_extractor import (
    build_candidate_text,
    extract_skill_names,
    get_total_experience,
    get_notice_period,
    open_to_work,
)
from semantic_ranker import get_embedding, similarity_score
from scorer import retrieval_score, production_score, assessment_score
from behavioral_ranker import behavioral_rank_score, get_behavioral_breakdown
from honeypot_detector import detect_honeypot
from explanation import generate_explanation


# --------------------------------------------------------------------------- #
# Weights — tune these to change ranking behaviour
# --------------------------------------------------------------------------- #
WEIGHTS = {
    "semantic":    0.50,   # Semantic JD-to-profile match  (dominant signal)
    "retrieval":   0.15,   # IR/ranking domain keyword depth
    "production":  0.15,   # Production deployment signals
    "behavioral":  0.15,   # Engagement, responsiveness, offer-acceptance
    "assessment":  0.05,   # Platform skill assessment scores
}

# Pre-load embeddings once (expensive, reused across calls)
_embeddings     = None
_candidate_ids  = None


def _load_embeddings():
    global _embeddings, _candidate_ids
    if _embeddings is None:
        _embeddings    = np.load(EMBEDDINGS_PATH)
        _candidate_ids = np.load(CANDIDATE_IDS_PATH, allow_pickle=True)
    return _embeddings, _candidate_ids


def _build_candidate_lookup(candidate_ids):
    """
    Returns a dict {candidate_id: candidate_record} for the filtered set.
    Only loads candidates that are in the pre-filtered FAISS index.
    """
    id_set  = set(candidate_ids)
    lookup  = {}
    for candidate in load_candidates(DATA_PATH):
        cid = candidate.get("candidate_id")
        if cid in id_set:
            lookup[cid] = candidate
        if len(lookup) == len(id_set):
            break
    return lookup


def run_pipeline(jd_text, top_n=20, filters=None):
    """
    Main ranking function.

    Args:
        jd_text  (str):  Full job description text
        top_n    (int):  Number of candidates to return
        filters  (dict): Optional hard filters, e.g.
                         {"min_experience": 3, "max_notice_days": 60,
                          "open_to_work_only": True}

    Returns:
        list[dict]: Ranked candidates, each with full scores + explanation
    """
    filters = filters or {}

    # 1. Embed the JD
    # Candidate embeddings are built from lowercased text (see
    # feature_extractor.build_candidate_text), so lowercase the JD too to keep
    # the semantic comparison on the same footing.
    jd_embedding = get_embedding(jd_text.lower())

    # 2. Load pre-built candidate embeddings
    embeddings, candidate_ids = _load_embeddings()

    # 3. Compute semantic similarity for ALL indexed candidates
    from sklearn.metrics.pairwise import cosine_similarity
    sims = cosine_similarity([jd_embedding], embeddings)[0]  # shape: (N,)

    # 4. Build lookup of candidate records
    lookup = _build_candidate_lookup(candidate_ids)

    results = []

    for i, cid in enumerate(candidate_ids):
        candidate = lookup.get(str(cid))
        if candidate is None:
            continue

        # ── Hard filters ──────────────────────────────────────────────────────
        exp    = get_total_experience(candidate)
        notice = get_notice_period(candidate)
        active = open_to_work(candidate)

        if filters.get("min_experience") and float(exp) < filters["min_experience"]:
            continue
        if filters.get("max_notice_days") and int(notice) > filters["max_notice_days"]:
            continue
        if filters.get("open_to_work_only") and not active:
            continue

        # ── Score components ──────────────────────────────────────────────────
        text       = build_candidate_text(candidate)
        semantic   = float(sims[i])
        retrieval  = retrieval_score(text)
        production = production_score(text)
        behavioral = behavioral_rank_score(candidate)
        assessment = assessment_score(candidate)

        # Normalize to 0-1 for scoring
        retrieval_norm  = min(retrieval  / 15.0, 1.0)
        production_norm = min(production / 10.0, 1.0)
        behavioral_norm = behavioral / 100.0
        assessment_norm = min(assessment / 100.0, 1.0)

        # Weighted score (0-100)
        raw_score = (
            semantic        * WEIGHTS["semantic"]    +
            retrieval_norm  * WEIGHTS["retrieval"]   +
            production_norm * WEIGHTS["production"]  +
            behavioral_norm * WEIGHTS["behavioral"]  +
            assessment_norm * WEIGHTS["assessment"]
        ) * 100

        # ── Honeypot detection ────────────────────────────────────────────────
        honeypot = detect_honeypot(candidate)
        final_score = raw_score - honeypot["penalty"]

        # ── Build score dict for explanation ──────────────────────────────────
        scores = {
            "semantic":          round(semantic, 4),
            "retrieval":         retrieval,
            "production":        production,
            "behavioral":        round(behavioral, 2),
            "assessment":        round(assessment, 2),
            "honeypot_penalty":  honeypot["penalty"],
            "final_score":       round(final_score, 2),
        }

        # ── Explanation ───────────────────────────────────────────────────────
        explanation = generate_explanation(candidate, scores)

        # ── Collect result ────────────────────────────────────────────────────
        profile  = candidate.get("profile", {})
        signals  = candidate.get("redrob_signals", {})
        skills   = extract_skill_names(candidate)
        beh      = get_behavioral_breakdown(candidate)

        results.append({
            # Identity
            "candidate_id":      str(cid),
            "name":              profile.get("anonymized_name", "Unknown"),
            "headline":          profile.get("headline", ""),
            "location":          profile.get("location", ""),
            "country":           profile.get("country", ""),
            "current_title":     profile.get("current_title", ""),
            "current_company":   profile.get("current_company", ""),
            "experience_years":  float(profile.get("years_of_experience", 0)),
            "skills":            skills,

            # Scores
            "scores":            scores,

            # Behavioral breakdown
            "behavioral":        beh,

            # Career
            "career_summary":    [
                {
                    "title":    j.get("title", ""),
                    "company":  j.get("company", ""),
                    "duration": j.get("duration_months", 0),
                    "current":  j.get("is_current", False),
                }
                for j in candidate.get("career_history", [])[:4]
            ],

            # Summary / education
            "summary":           profile.get("summary", ""),
            "education":         candidate.get("education", []),

            # Honeypot
            "honeypot":          honeypot,

            # Explanation
            "explanation":       explanation,
        })

    # 5. Sort by final_score descending
    results.sort(key=lambda x: x["scores"]["final_score"], reverse=True)

    return results[:top_n]
