# src/resume_matcher.py
# Matches uploaded resumes against a job description and reports how well each
# candidate fits the role — a fit score, a verdict, matched vs missing skills,
# and a human-readable explanation.
#
# This is the recruiter's real workflow: "I have a JD and a stack of resumes —
# which candidates actually fit?" The internal candidate DB is not involved.
#
# Uploaded resumes carry NO behavioral signals, so the weighting here focuses
# purely on JD fit: semantic alignment, skill overlap, domain depth, and
# experience — unlike the internal-DB pipeline which also weighs engagement.

import re

from semantic_ranker import get_embedding, similarity_score
from scorer import retrieval_score, production_score
from resume_parser import parse_resume, extract_skills

# ── Fit weights (must sum to 1.0) ─────────────────────────────────────────────
FIT_WEIGHTS = {
    "semantic":   0.45,   # Overall semantic alignment of resume text with JD
    "skills":     0.32,   # Fraction of JD's required skills present in resume
    "domain":     0.13,   # Domain / retrieval keyword depth
    "experience": 0.10,   # Experience level vs what the JD asks for
}


def extract_jd_skills(jd_text):
    """Detect the skills a JD requires, using the shared skill vocabulary."""
    return extract_skills(jd_text or "")


def _jd_required_experience(jd_text):
    """
    Best-effort minimum years of experience the JD asks for.
    Looks for patterns like '5+ years', '5-9 years', 'minimum 4 years'.
    Returns 0 if none stated.
    """
    low = (jd_text or "").lower()
    matches = re.findall(
        r"(\d{1,2})\s*\+?\s*(?:-\s*\d{1,2}\s*)?years?", low
    )
    nums = [int(m) for m in matches if m.isdigit()]
    # Filter out implausible values (e.g. '2024 years' shouldn't happen, but
    # keep only single/double-digit realistic experience asks).
    nums = [n for n in nums if 0 < n <= 25]
    return min(nums) if nums else 0


def _skill_overlap(jd_skills, resume_skills):
    """Return (matched, missing, fraction) between JD skills and resume skills."""
    jd_set = {s.lower() for s in jd_skills}
    res_set = {s.lower() for s in resume_skills}
    if not jd_set:
        return [], [], 0.0
    matched = sorted(jd_set & res_set)
    missing = sorted(jd_set - res_set)
    fraction = len(matched) / len(jd_set)
    return matched, missing, fraction


def _experience_fit(candidate_years, required_years):
    """
    Score experience fit in [0,1].
      - No requirement stated  -> neutral 0.6 (can't penalize what wasn't asked)
      - Meets/exceeds requirement -> 1.0
      - Below requirement -> proportional
    """
    if required_years <= 0:
        # Reward some demonstrated experience even when JD is silent.
        return min(candidate_years / 5.0, 1.0) * 0.4 + 0.6 if candidate_years else 0.6
    if candidate_years >= required_years:
        return 1.0
    return max(candidate_years / required_years, 0.0)


def _verdict(fit_score):
    if fit_score >= 75:
        return "Strong fit", "green"
    if fit_score >= 60:
        return "Good fit", "blue"
    if fit_score >= 40:
        return "Partial fit", "orange"
    return "Weak fit", "red"


def _build_explanation(name, fit_score, semantic, matched, missing,
                       cand_years, req_years, domain_hits):
    verdict, _ = _verdict(fit_score)
    bullets = []

    # Semantic
    if semantic >= 0.65:
        bullets.append("Resume language closely mirrors the job description.")
    elif semantic >= 0.45:
        bullets.append("Resume is broadly aligned with the role's themes.")
    else:
        bullets.append("Resume language only loosely matches the role — review focus areas.")

    # Skills
    if matched:
        shown = ", ".join(matched[:8])
        bullets.append(f"Matches {len(matched)} required skill(s): {shown}.")
    else:
        bullets.append("None of the JD's core skills were detected in the resume.")
    if missing:
        shown = ", ".join(missing[:8])
        bullets.append(f"Missing {len(missing)} JD skill(s): {shown}.")

    # Experience
    if req_years > 0:
        if cand_years >= req_years:
            bullets.append(f"Experience OK: ~{cand_years:.0f} yrs vs {req_years}+ required.")
        else:
            bullets.append(f"Under target: ~{cand_years:.0f} yrs vs {req_years}+ required.")
    elif cand_years:
        bullets.append(f"Approximately {cand_years:.0f} years of experience detected.")

    # Domain depth
    if domain_hits >= 5:
        bullets.append("Strong domain/technical keyword depth in the resume.")
    elif domain_hits > 0:
        bullets.append(f"Some domain keyword signals found ({domain_hits}).")

    summary = (
        f"{verdict}. {name} scores {fit_score:.0f}/100 against this JD — "
        f"{len(matched)} of {len(matched) + len(missing)} required skills matched."
    )
    return {"summary": summary, "bullets": bullets}


def match_one(jd_text, jd_embedding, jd_skills, req_years, resume):
    """
    Score a single parsed resume against the JD.

    Args:
        jd_text      (str):        Full JD text.
        jd_embedding (np.ndarray): Pre-computed JD embedding (reused per call).
        jd_skills    (list[str]):  Skills parsed from the JD.
        req_years    (float):      Experience the JD asks for.
        resume       (dict):       Output of resume_parser.parse_resume.

    Returns:
        dict: Full fit result for this candidate.
    """
    text = resume["text"]

    # Semantic (0-1)
    if text.strip():
        res_emb = get_embedding(text.lower())
        semantic = similarity_score(res_emb, jd_embedding)
    else:
        semantic = 0.0
    semantic = max(0.0, min(semantic, 1.0))

    # Skill overlap (0-1)
    matched, missing, skill_frac = _skill_overlap(jd_skills, resume["skills"])

    # Domain depth (retrieval keyword hits) -> normalize
    domain_hits = retrieval_score(text.lower())
    prod_hits = production_score(text.lower())
    domain_norm = min((domain_hits + prod_hits) / 12.0, 1.0)

    # Experience fit (0-1)
    cand_years = float(resume.get("experience_years", 0) or 0)
    exp_fit = _experience_fit(cand_years, req_years)

    fit_score = (
        semantic    * FIT_WEIGHTS["semantic"] +
        skill_frac  * FIT_WEIGHTS["skills"] +
        domain_norm * FIT_WEIGHTS["domain"] +
        exp_fit     * FIT_WEIGHTS["experience"]
    ) * 100
    fit_score = round(fit_score, 1)

    verdict, verdict_color = _verdict(fit_score)
    explanation = _build_explanation(
        resume["name"], fit_score, semantic, matched, missing,
        cand_years, req_years, domain_hits,
    )

    return {
        "candidate_id":     resume["candidate_id"],
        "name":             resume["name"],
        "filename":         resume["filename"],
        "parse_ok":         resume["parse_ok"],
        "experience_years": round(cand_years, 1),
        "fit_score":        fit_score,
        "verdict":          verdict,
        "verdict_color":    verdict_color,
        "scores": {
            "semantic":       round(semantic, 4),
            "semantic_pct":   round(semantic * 100, 1),
            "skill_match_pct": round(skill_frac * 100, 1),
            "domain_hits":    domain_hits,
            "production_hits": prod_hits,
            "experience_fit": round(exp_fit * 100, 1),
        },
        "matched_skills":   matched,
        "missing_skills":   missing,
        "candidate_skills": resume["skills"],
        "explanation":      explanation,
        # Store raw resume text/skills for holistic enrichment below
        "_resume":          resume,
    }


def match_resumes(jd_text, uploaded_files, top_n=None):
    """
    Match a batch of uploaded resumes against a JD.

    Args:
        jd_text        (str): Full job description.
        uploaded_files (list[tuple[bytes, str]]): (file_bytes, filename) pairs.
        top_n          (int|None): Limit the number of results returned.

    Returns:
        dict: {
            "jd_skills": list[str],
            "required_experience": float,
            "total": int,
            "results": list[dict],   # ranked best-fit first
        }
    """
    jd_text = jd_text or ""
    jd_skills = extract_jd_skills(jd_text)
    req_years = _jd_required_experience(jd_text)

    # Embed JD once, reuse for every resume.
    jd_embedding = get_embedding(jd_text.lower())

    results = []
    for file_bytes, filename in uploaded_files:
        resume = parse_resume(file_bytes, filename, jd_skills=jd_skills)
        results.append(match_one(jd_text, jd_embedding, jd_skills, req_years, resume))

    results.sort(key=lambda r: r["fit_score"], reverse=True)
    if top_n:
        results = results[:top_n]

    # ── Holistic LLM enrichment for top candidates (after sorting) ────────────
    _enrich_top_matches_with_llm(results[:5], jd_text, jd_skills)

    # Strip internal _resume field before returning
    for r in results:
        r.pop("_resume", None)

    return {
        "jd_skills":           jd_skills,
        "required_experience": req_years,
        "total":               len(results),
        "results":             results,
    }


def _enrich_top_matches_with_llm(top_results: list, jd_text: str, jd_skills: list) -> None:
    """
    Generate holistic LLM explanations for the top-N uploaded resume matches.
    Mutates results in-place. Called after sorting so only the best candidates
    incur API cost.
    """
    try:
        from explanation import generate_holistic_match_explanation
    except ImportError:
        return

    for result in top_results:
        resume = result.get("_resume", {})
        if not resume:
            continue
        holistic = generate_holistic_match_explanation(
            resume=resume,
            fit_result=result,
            jd_text=jd_text,
            jd_skills=jd_skills,
        )
        if holistic:
            result["holistic_explanation"] = holistic
