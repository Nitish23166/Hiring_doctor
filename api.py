# api.py — Hiring Doctor REST API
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

# ─────────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Hiring Doctor API",
    description="AI-powered candidate ranking for recruiters. Semantic matching, behavioral signals, fake profile detection.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────────────────────────────────────
# Request / Response Models
# ─────────────────────────────────────────────────────────────────────────────

class RankRequest(BaseModel):
    jd_text: Optional[str] = Field(
        default=None,
        description="Full job description text. If omitted, the sample JD is used."
    )
    top_n: int = Field(
        default=10,
        ge=1,
        le=50,
        description="Number of top candidates to return (1–50)."
    )
    min_experience: Optional[float] = Field(
        default=None,
        ge=0,
        description="Minimum years of experience filter."
    )
    max_notice_days: Optional[int] = Field(
        default=None,
        ge=0,
        description="Maximum notice period in days filter."
    )
    open_to_work_only: bool = Field(
        default=False,
        description="If true, only return candidates who are actively open to work."
    )


# ─────────────────────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {
        "service": "Hiring Doctor API",
        "version": "1.0.0",
        "status":  "running",
        "endpoints": {
            "POST /rank":        "Rank internal-DB candidates against a job description",
            "POST /match":       "Upload resumes (PDF/DOCX/TXT) and match them to a JD",
            "GET  /health":      "Health check",
            "GET  /sample-jd":   "Return the sample job description text",
            "GET  /docs":        "Interactive Swagger UI",
        }
    }


@app.get("/health")
def health():
    return {"status": "ok"}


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
    """
    # Load JD
    if req.jd_text and len(req.jd_text.strip()) >= 50:
        jd_text = req.jd_text
    else:
        # Fall back to sample JD
        with open(JD_PATH, "r", encoding="utf-8") as f:
            jd_text = f.read()

    # Build filters dict (only include non-None values)
    filters = {}
    if req.min_experience is not None:
        filters["min_experience"] = req.min_experience
    if req.max_notice_days is not None:
        filters["max_notice_days"] = req.max_notice_days
    if req.open_to_work_only:
        filters["open_to_work_only"] = True

    try:
        results = run_pipeline(jd_text, top_n=req.top_n, filters=filters)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Pipeline error: {str(e)}\n{traceback.format_exc()}")

    # Shape response
    return {
        "total_returned": len(results),
        "filters_applied": filters,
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
                    "final_score":       r["scores"]["final_score"],
                    "semantic_pct":      round(r["scores"]["semantic"] * 100, 1),
                    "retrieval":         r["scores"]["retrieval"],
                    "production":        r["scores"]["production"],
                    "behavioral":        r["scores"]["behavioral"],
                    "assessment":        r["scores"]["assessment"],
                    "honeypot_penalty":  r["scores"]["honeypot_penalty"],
                },
                "behavioral": r["behavioral"],
                "honeypot": r["honeypot"],
                "explanation": r["explanation"],
                "career_summary": r["career_summary"],
                "summary": r["summary"][:300] if r["summary"] else "",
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

    This is the recruiter's real workflow: upload the resumes you received and
    find out how well each candidate fits the role. Returns, per candidate:
    a fit score (0–100), a verdict, matched vs missing JD skills, and a
    plain-English explanation — ranked best-fit first.
    """
    if not jd_text or len(jd_text.strip()) < 50:
        raise HTTPException(status_code=400, detail="jd_text must be at least 50 characters.")
    if not resumes:
        raise HTTPException(status_code=400, detail="Upload at least one resume file.")

    try:
        files = [(await f.read(), f.filename) for f in resumes]
        out = match_resumes(jd_text, files, top_n=top_n)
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
            }
            for idx, r in enumerate(out["results"])
        ],
    }
