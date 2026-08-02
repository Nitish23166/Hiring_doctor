# api.py — TalentMind AI v2.0 REST API
# Run with: .venv\Scripts\uvicorn api:app --reload --port 8000

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, List
import traceback

from config import JD_PATH
from pipeline import run_pipeline
from resume_matcher import match_resumes
from jd_parser import parse_jd
from comparator import compare_candidates
from explanation import generate_why_selected, generate_why_not_selected
from honeypot_detector import detect_honeypot
from feature_extractor import build_candidate_text, extract_skill_names, get_total_experience
from scorer import retrieval_score, production_score, assessment_score
from behavioral_ranker import behavioral_rank_score, get_behavioral_breakdown
from semantic_ranker import get_embedding
from parser import load_candidates

# ─────────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="TalentMind AI API",
    description=(
        "AI-powered candidate ranking for recruiters. "
        "Semantic matching · Behavioral signals · Fake profile detection · "
        "Explainable AI · Candidate comparison."
    ),
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── In-memory cache for last pipeline run (used by /analytics) ────────────────
_last_pipeline_results: list[dict] = []
_last_jd_profile: dict | None = None

# ─────────────────────────────────────────────────────────────────────────────
# Request / Response Models
# ─────────────────────────────────────────────────────────────────────────────

class RankRequest(BaseModel):
    jd_text: Optional[str] = Field(
        default=None,
        description="Full job description text. If omitted, the sample JD is used."
    )
    top_n: int = Field(
        default=10, ge=1, le=50,
        description="Number of top candidates to return (1–50)."
    )
    min_experience: Optional[float] = Field(
        default=None, ge=0,
        description="Minimum years of experience filter."
    )
    max_notice_days: Optional[int] = Field(
        default=None, ge=0,
        description="Maximum notice period in days filter."
    )
    open_to_work_only: bool = Field(
        default=False,
        description="If true, only return candidates who are actively open to work."
    )


class CompareRequest(BaseModel):
    jd_text: Optional[str] = Field(
        default=None,
        description="Full job description text for context."
    )
    candidate_id_a: str = Field(..., description="Candidate ID of candidate A.")
    candidate_id_b: str = Field(..., description="Candidate ID of candidate B.")


class ExplainRequest(BaseModel):
    jd_text: Optional[str] = Field(
        default=None,
        description="Full job description text for context."
    )
    candidate_id: str = Field(..., description="Candidate ID to explain.")


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _load_jd(jd_text: Optional[str]) -> str:
    if jd_text and len(jd_text.strip()) >= 50:
        return jd_text
    with open(JD_PATH, "r", encoding="utf-8") as f:
        return f.read()


def _build_filters(req: RankRequest) -> dict:
    filters = {}
    if req.min_experience is not None:
        filters["min_experience"] = req.min_experience
    if req.max_notice_days is not None:
        filters["max_notice_days"] = req.max_notice_days
    if req.open_to_work_only:
        filters["open_to_work_only"] = True
    return filters


def _find_candidate_in_db(candidate_id: str) -> Optional[dict]:
    """Scan candidates.jsonl for a specific ID (used by /compare, /explain, /candidate)."""
    from config import DATA_PATH
    for c in load_candidates(DATA_PATH):
        if str(c.get("candidate_id")) == str(candidate_id):
            return c
    return None


def _score_candidate(candidate: dict, jd_text: str, jd_embedding, jd_profile: dict) -> dict:
    """Score a single candidate for use in /explain and /compare."""
    from sklearn.metrics.pairwise import cosine_similarity
    import numpy as np

    text       = build_candidate_text(candidate)
    cand_emb   = get_embedding(text)
    semantic   = float(cosine_similarity([jd_embedding], [cand_emb])[0][0])
    retrieval  = retrieval_score(text)
    production = production_score(text)
    behavioral = behavioral_rank_score(candidate)
    assessment_ = assessment_score(candidate)
    honeypot   = detect_honeypot(candidate)

    from jd_parser import experience_fit_score
    exp        = float(candidate.get("profile", {}).get("years_of_experience", 0))
    exp_fit    = experience_fit_score(exp, jd_profile.get("experience_min", 0), jd_profile.get("experience_max", 99))

    mandatory_skills = jd_profile.get("mandatory_skills", [])
    skill_names = {s["name"].lower() for s in candidate.get("skills", [])}
    skill_bonus = min(
        sum(1 for sk in mandatory_skills if sk.lower() in skill_names) / max(len(mandatory_skills), 1), 1.0
    ) if mandatory_skills else 0.5

    retrieval_norm  = min(retrieval  / 15.0, 1.0)
    production_norm = min(production / 10.0, 1.0)

    raw_score = (
        semantic        * 0.35 +
        exp_fit         * 0.20 +
        production_norm * 0.15 +
        (behavioral / 100.0) * 0.10 +
        min(assessment_ / 100.0, 1.0) * 0.10 +
        retrieval_norm  * 0.05 +
        skill_bonus     * 0.05
    ) * 100

    final_score = raw_score - honeypot["penalty"]

    scores = {
        "semantic":         round(semantic, 4),
        "experience_fit":   round(exp_fit, 4),
        "retrieval":        retrieval,
        "production":       production,
        "behavioral":       round(behavioral, 2),
        "assessment":       round(assessment_, 2),
        "skill_bonus":      round(skill_bonus, 4),
        "honeypot_penalty": honeypot["penalty"],
        "final_score":      round(final_score, 2),
    }

    profile  = candidate.get("profile", {})
    beh      = get_behavioral_breakdown(candidate)
    skills   = extract_skill_names(candidate)

    return {
        "candidate_id":     str(candidate.get("candidate_id")),
        "name":             profile.get("anonymized_name", "Unknown"),
        "headline":         profile.get("headline", ""),
        "location":         profile.get("location", ""),
        "country":          profile.get("country", ""),
        "current_title":    profile.get("current_title", ""),
        "current_company":  profile.get("current_company", ""),
        "experience_years": exp,
        "skills":           skills,
        "scores":           scores,
        "behavioral":       beh,
        "honeypot":         honeypot,
        "explanation":      generate_why_selected(candidate, scores, jd_profile),
        "why_not_selected": generate_why_not_selected(candidate, scores, jd_profile),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Routes — v1 (preserved)
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {
        "service": "TalentMind AI API",
        "version": "2.0.0",
        "status":  "running",
        "endpoints": {
            "POST /rank":              "Rank internal-DB candidates against a job description",
            "POST /match":             "Upload resumes (PDF/DOCX/TXT) and match them to a JD",
            "POST /compare":           "[v2] Compare two candidates head-to-head against a JD",
            "POST /explain":           "[v2] Get full why-selected / why-not explanation for a candidate",
            "GET  /candidate/{id}":    "[v2] Fetch full profile for a candidate ID",
            "GET  /analytics":         "[v2] Aggregate stats from the last pipeline run",
            "POST /parse-jd":          "[v2] Parse a JD into structured fields",
            "GET  /health":            "Health check",
            "GET  /sample-jd":         "Return the sample job description text",
            "GET  /docs":              "Interactive Swagger UI",
        }
    }


@app.get("/health")
def health():
    return {"status": "ok", "version": "2.0.0"}


@app.get("/sample-jd")
def sample_jd():
    """Return the built-in sample job description."""
    with open(JD_PATH, "r", encoding="utf-8") as f:
        text = f.read()
    return {"jd_text": text, "length": len(text)}


@app.post("/rank")
def rank_candidates(req: RankRequest):
    """
    Rank candidates against a job description.

    - Uses semantic embeddings + behavioral signals + honeypot detection
    - Returns top-N candidates with scores, explanations, and career details
    - Optionally filter by experience, notice period, and open-to-work status
    - v2: Updated formula (35/20/15/10/10/5/5), JD parsing, why-not-selected
    """
    global _last_pipeline_results, _last_jd_profile
    jd_text = _load_jd(req.jd_text)
    filters = _build_filters(req)

    try:
        results = run_pipeline(jd_text, top_n=req.top_n, filters=filters)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Pipeline error: {str(e)}\n{traceback.format_exc()}")

    # Cache for /analytics
    _last_pipeline_results = results
    _last_jd_profile = parse_jd(jd_text)

    return {
        "total_returned": len(results),
        "filters_applied": filters,
        "jd_profile": _last_jd_profile,
        "candidates": [
            {
                "rank":             idx + 1,
                "candidate_id":     r["candidate_id"],
                "name":             r["name"],
                "headline":         r["headline"],
                "location":         f"{r['location']}, {r['country']}",
                "experience_years": r["experience_years"],
                "current_title":    r["current_title"],
                "current_company":  r["current_company"],
                "top_skills":       r["skills"][:8],
                "scores": {
                    "final_score":      r["scores"]["final_score"],
                    "semantic_pct":     round(r["scores"]["semantic"] * 100, 1),
                    "experience_fit":   round(r["scores"]["experience_fit"] * 100, 1),
                    "retrieval":        r["scores"]["retrieval"],
                    "production":       r["scores"]["production"],
                    "behavioral":       r["scores"]["behavioral"],
                    "assessment":       r["scores"]["assessment"],
                    "honeypot_penalty": r["scores"]["honeypot_penalty"],
                },
                "behavioral":       r["behavioral"],
                "honeypot":         r["honeypot"],
                "explanation":      r["explanation"],
                "why_not_selected": r["why_not_selected"],
                "career_summary":   r["career_summary"],
                "summary":          r["summary"][:300] if r["summary"] else "",
                "holistic_explanation": r.get("holistic_explanation"),
            }
            for idx, r in enumerate(results)
        ]
    }


@app.post("/match")
async def match_resumes_to_jd(
    jd_text: str = Form(..., description="Full job description text."),
    resumes: List[UploadFile] = File(..., description="One or more resume files (PDF, DOCX, or TXT)."),
    top_n: Optional[int] = Form(None, description="Optional limit on number of results returned."),
):
    """
    Match uploaded resumes against a job description.

    Returns per candidate: fit score (0–100), verdict, matched vs missing JD skills,
    and a plain-English explanation — ranked best-fit first.
    """
    if not jd_text or len(jd_text.strip()) < 50:
        raise HTTPException(status_code=400, detail="jd_text must be at least 50 characters.")
    if not resumes:
        raise HTTPException(status_code=400, detail="Upload at least one resume file.")

    try:
        files = [(await f.read(), f.filename) for f in resumes]
        out   = match_resumes(jd_text, files, top_n=top_n)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Match error: {str(e)}\n{traceback.format_exc()}")

    return {
        "jd_skills":           out["jd_skills"],
        "required_experience": out["required_experience"],
        "total":               out["total"],
        "candidates": [
            {
                "rank":             idx + 1,
                "name":             r["name"],
                "filename":         r["filename"],
                "parse_ok":         r["parse_ok"],
                "fit_score":        r["fit_score"],
                "verdict":          r["verdict"],
                "experience_years": r["experience_years"],
                "scores":           r["scores"],
                "matched_skills":   r["matched_skills"],
                "missing_skills":   r["missing_skills"],
                "explanation":      r["explanation"],
                "holistic_explanation": r.get("holistic_explanation"),
            }
            for idx, r in enumerate(out["results"])
        ],
    }


# ─────────────────────────────────────────────────────────────────────────────
# Routes — v2 (new)
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/parse-jd")
def parse_jd_endpoint(body: dict):
    """
    [v2] Parse a raw job description into structured fields.

    Request body: { "jd_text": "..." }
    """
    jd_text = body.get("jd_text", "")
    if not jd_text or len(jd_text.strip()) < 20:
        raise HTTPException(status_code=400, detail="jd_text must be at least 20 characters.")
    return parse_jd(jd_text)


@app.post("/compare")
def compare_endpoint(req: CompareRequest):
    """
    [v2] Compare two candidates from the DB head-to-head against a JD.

    Provide candidate IDs and optional JD text. Returns a side-by-side comparison
    with per-metric winners and an overall recommendation.
    """
    jd_text    = _load_jd(req.jd_text)
    jd_profile = parse_jd(jd_text)
    jd_emb     = get_embedding(jd_text.lower())

    cand_a = _find_candidate_in_db(req.candidate_id_a)
    cand_b = _find_candidate_in_db(req.candidate_id_b)

    if cand_a is None:
        raise HTTPException(status_code=404, detail=f"Candidate '{req.candidate_id_a}' not found.")
    if cand_b is None:
        raise HTTPException(status_code=404, detail=f"Candidate '{req.candidate_id_b}' not found.")

    try:
        result_a = _score_candidate(cand_a, jd_text, jd_emb, jd_profile)
        result_b = _score_candidate(cand_b, jd_text, jd_emb, jd_profile)
        comparison = compare_candidates(result_a, result_b, jd_profile)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Comparison error: {str(e)}\n{traceback.format_exc()}")

    return {
        "jd_profile": jd_profile,
        "comparison": comparison,
    }


@app.post("/explain")
def explain_endpoint(req: ExplainRequest):
    """
    [v2] Get full why-selected and why-not-selected explanations for a candidate.

    Scores the candidate fresh against the provided JD and returns
    structured explanation including positives, concerns, and missing skills.
    """
    jd_text    = _load_jd(req.jd_text)
    jd_profile = parse_jd(jd_text)
    jd_emb     = get_embedding(jd_text.lower())

    candidate = _find_candidate_in_db(req.candidate_id)
    if candidate is None:
        raise HTTPException(status_code=404, detail=f"Candidate '{req.candidate_id}' not found.")

    try:
        result = _score_candidate(candidate, jd_text, jd_emb, jd_profile)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Explain error: {str(e)}\n{traceback.format_exc()}")

    return {
        "candidate_id":     result["candidate_id"],
        "name":             result["name"],
        "headline":         result["headline"],
        "jd_profile":       jd_profile,
        "scores":           result["scores"],
        "why_selected":     result["explanation"],
        "why_not_selected": result["why_not_selected"],
        "honeypot":         result["honeypot"],
        "behavioral":       result["behavioral"],
    }


@app.get("/candidate/{candidate_id}")
def get_candidate(candidate_id: str):
    """
    [v2] Fetch the full profile for a candidate ID from the database.

    Returns raw profile, skills, career history, education, and behavioral signals.
    """
    candidate = _find_candidate_in_db(candidate_id)
    if candidate is None:
        raise HTTPException(status_code=404, detail=f"Candidate '{candidate_id}' not found in database.")

    profile  = candidate.get("profile", {})
    signals  = candidate.get("redrob_signals", {})
    skills   = extract_skill_names(candidate)
    beh      = get_behavioral_breakdown(candidate)
    honeypot = detect_honeypot(candidate)

    return {
        "candidate_id":    str(candidate.get("candidate_id")),
        "name":            profile.get("anonymized_name", "Unknown"),
        "headline":        profile.get("headline", ""),
        "location":        profile.get("location", ""),
        "country":         profile.get("country", ""),
        "current_title":   profile.get("current_title", ""),
        "current_company": profile.get("current_company", ""),
        "experience_years": float(profile.get("years_of_experience", 0)),
        "summary":         profile.get("summary", ""),
        "skills":          skills,
        "education":       candidate.get("education", []),
        "career_history":  candidate.get("career_history", []),
        "languages":       candidate.get("languages", []),
        "behavioral":      beh,
        "honeypot":        honeypot,
    }


@app.get("/analytics")
def analytics():
    """
    [v2] Return aggregate analytics from the last pipeline run.

    Must call POST /rank first to populate the cache.
    """
    global _last_pipeline_results, _last_jd_profile

    if not _last_pipeline_results:
        raise HTTPException(
            status_code=404,
            detail="No pipeline results cached. Call POST /rank first."
        )

    results = _last_pipeline_results
    scores  = [r["scores"]["final_score"] for r in results]
    avg     = sum(scores) / len(scores) if scores else 0

    # Score distribution
    shortlisted      = sum(1 for s in scores if s >= 65)
    worth_considering = sum(1 for s in scores if 35 <= s < 65)
    rejected         = sum(1 for s in scores if s < 35)
    honeypots        = sum(1 for r in results if r.get("honeypot", {}).get("is_honeypot"))
    open_to_work_n   = sum(1 for r in results if r.get("behavioral", {}).get("open_to_work"))

    # Experience distribution
    exp_buckets = {"<2": 0, "2-4": 0, "4-7": 0, "7-10": 0, "10+": 0}
    for r in results:
        e = r.get("experience_years", 0)
        if e < 2:    exp_buckets["<2"]   += 1
        elif e < 4:  exp_buckets["2-4"]  += 1
        elif e < 7:  exp_buckets["4-7"]  += 1
        elif e < 10: exp_buckets["7-10"] += 1
        else:        exp_buckets["10+"]  += 1

    # Notice period distribution
    notice_buckets = {"<15d": 0, "15-30d": 0, "30-60d": 0, "60-90d": 0, ">90d": 0}
    for r in results:
        nd = r.get("behavioral", {}).get("notice_period_days", 999)
        if nd < 15:   notice_buckets["<15d"]   += 1
        elif nd < 30: notice_buckets["15-30d"] += 1
        elif nd < 60: notice_buckets["30-60d"] += 1
        elif nd < 90: notice_buckets["60-90d"] += 1
        else:         notice_buckets[">90d"]   += 1

    # Top skills frequency
    from collections import Counter
    all_skills = [s for r in results for s in r.get("skills", [])]
    top_skills = Counter(all_skills).most_common(10)

    return {
        "total_candidates":    len(results),
        "average_score":       round(avg, 2),
        "top_score":           round(max(scores), 2) if scores else 0,
        "shortlisted":         shortlisted,
        "worth_considering":   worth_considering,
        "rejected":            rejected,
        "suspicious_profiles": honeypots,
        "open_to_work":        open_to_work_n,
        "experience_distribution": exp_buckets,
        "notice_period_distribution": notice_buckets,
        "top_skills":          [{"skill": s, "count": c} for s, c in top_skills],
        "jd_profile":          _last_jd_profile,
    }
