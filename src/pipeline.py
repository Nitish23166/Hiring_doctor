# src/pipeline.py
# Full end-to-end ranking pipeline for TalentMind AI v2.0
# Module 1: JD parsing integrated
# Module 9: Updated scoring formula (35/20/15/10/10/5/5 weights)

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
from explanation import generate_explanation, generate_why_not_selected, generate_holistic_explanation
from jd_parser import parse_jd, parse_jd_with_kimi, experience_fit_score


# --------------------------------------------------------------------------- #
# Weights — Module 9: Updated formula
# Semantic 35% | Experience 20% | Production 15% | Behavioral 10% |
# Assessment 10% | Retrieval 5% | (Honeypot penalty applied separately)
# --------------------------------------------------------------------------- #
WEIGHTS = {
    "semantic":    0.35,   # Semantic JD-to-profile match
    "experience":  0.20,   # Experience fit vs JD requirement
    "production":  0.15,   # Production deployment signals
    "behavioral":  0.10,   # Engagement, responsiveness, offer-acceptance
    "assessment":  0.10,   # Platform skill assessment scores
    "retrieval":   0.05,   # IR/ranking domain keyword depth
    "skills":      0.05,   # Mandatory skill match bonus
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


def _mandatory_skill_bonus(candidate, mandatory_skills: list) -> float:
    """
    Return a bonus score (0–1) based on how many mandatory JD skills
    the candidate has. Each match adds 0.2, capped at 1.0.
    """
    if not mandatory_skills:
        return 0.5  # neutral when no mandatory skills parsed
    skill_names = {s["name"].lower() for s in candidate.get("skills", [])}
    matches = sum(1 for sk in mandatory_skills if sk.lower() in skill_names)
    return min(matches / max(len(mandatory_skills), 1), 1.0)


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

    # ── Module 1: Parse JD into structured profile ─────────────────────────────
    # Use Kimi K3 LLM parser when available for richer NLU, else regex fallback
    jd_profile = parse_jd_with_kimi(jd_text)

    # 1. Embed the JD (lowercase for consistency with candidate embeddings)
    jd_embedding = get_embedding(jd_text.lower())

    # 2. Load pre-built candidate embeddings
    embeddings, candidate_ids = _load_embeddings()

    # 3. Compute semantic similarity for ALL indexed candidates
    from sklearn.metrics.pairwise import cosine_similarity
    sims = cosine_similarity([jd_embedding], embeddings)[0]  # shape: (N,)

    # 4. Build lookup of candidate records
    lookup = _build_candidate_lookup(candidate_ids)

    results       = []
    rejected_pool = []  # candidates who fail hard filters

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

        # ── Module 9: Experience fit vs JD requirement ────────────────────────
        exp_min    = jd_profile.get("experience_min", 0)
        exp_max    = jd_profile.get("experience_max", 99)
        exp_fit    = experience_fit_score(float(exp), exp_min, exp_max)

        # ── Module 9: Mandatory skill match bonus ──────────────────────────────
        mandatory_skills = jd_profile.get("mandatory_skills", [])
        skill_bonus      = _mandatory_skill_bonus(candidate, mandatory_skills)

        # Normalize sub-scores to 0-1
        retrieval_norm  = min(retrieval  / 15.0, 1.0)
        production_norm = min(production / 10.0, 1.0)
        behavioral_norm = behavioral / 100.0
        assessment_norm = min(assessment / 100.0, 1.0)

        # ── Weighted score (0-100) — Module 9 formula ─────────────────────────
        raw_score = (
            semantic        * WEIGHTS["semantic"]    +
            exp_fit         * WEIGHTS["experience"]  +
            production_norm * WEIGHTS["production"]  +
            behavioral_norm * WEIGHTS["behavioral"]  +
            assessment_norm * WEIGHTS["assessment"]  +
            retrieval_norm  * WEIGHTS["retrieval"]   +
            skill_bonus     * WEIGHTS["skills"]
        ) * 100

        # ── Honeypot detection ────────────────────────────────────────────────
        honeypot    = detect_honeypot(candidate)
        final_score = raw_score - honeypot["penalty"]

        # ── Build score dict ──────────────────────────────────────────────────
        scores = {
            "semantic":         round(semantic, 4),
            "experience_fit":   round(exp_fit, 4),
            "retrieval":        retrieval,
            "production":       production,
            "behavioral":       round(behavioral, 2),
            "assessment":       round(assessment, 2),
            "skill_bonus":      round(skill_bonus, 4),
            "honeypot_penalty": honeypot["penalty"],
            "final_score":      round(final_score, 2),
        }

        # ── Explanations (Modules 2 & 3) ──────────────────────────────────────
        explanation      = generate_explanation(candidate, scores, jd_profile)
        why_not_selected = generate_why_not_selected(candidate, scores, jd_profile)

        # ── Collect result ────────────────────────────────────────────────────
        profile  = candidate.get("profile", {})
        skills   = extract_skill_names(candidate)
        beh      = get_behavioral_breakdown(candidate)

        result = {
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
            "education":         candidate.get("education", []),
            "summary":           profile.get("summary", ""),

            # Scores
            "scores":            scores,

            # Behavioral breakdown
            "behavioral":        beh,

            # Career
            "career_summary": [
                {
                    "title":    j.get("title", ""),
                    "company":  j.get("company", ""),
                    "duration": j.get("duration_months", 0),
                    "current":  j.get("is_current", False),
                }
                for j in candidate.get("career_history", [])[:6]
            ],

            # Honeypot
            "honeypot":          honeypot,

            # Explanations (v2)
            "explanation":       explanation,
            "why_not_selected":  why_not_selected,
        }
        results.append(result)

    # 5. Sort by final_score descending
    results.sort(key=lambda x: x["scores"]["final_score"], reverse=True)

    # 6. Generate holistic Kimi K3 explanations for the top candidates
    #    (run AFTER sorting so we only call the API for actual shortlist)
    _enrich_top_candidates_with_kimi(results[:min(top_n, 10)], jd_profile)

    return results[:top_n]


def _enrich_top_candidates_with_kimi(top_results: list, jd_profile: dict) -> None:
    """
    Generate holistic Kimi K3 explanations for the top-N candidates in-place.
    Only called after ranking, so only shortlisted candidates incur API cost.
    Results that already have holistic explanations are not re-processed.
    """
    for result in top_results:
        # Build a minimal candidate proxy for the explanation function
        candidate_proxy = {
            "profile": {
                "anonymized_name": result.get("name", ""),
                "headline":        result.get("headline", ""),
                "years_of_experience": result.get("experience_years", 0),
                "location":        result.get("location", ""),
                "summary":         result.get("summary", ""),
            },
            "skills":         [{"name": s} for s in result.get("skills", [])],
            "career_history": [
                {"title": j["title"], "company": j["company"],
                 "duration_months": j["duration"], "is_current": j["current"]}
                for j in result.get("career_summary", [])
            ],
            "redrob_signals":  result.get("behavioral", {}),
        }
        holistic = generate_holistic_explanation(
            candidate_proxy, result["scores"], jd_profile
        )
        if holistic:
            result["holistic_explanation"] = holistic

