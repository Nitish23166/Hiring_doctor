# src/explanation.py
# Modules 2 & 3 — Explainable AI: Why Selected + Why Not Selected
# Generates human-readable explanations for both selected and rejected candidates.
# Module 2+ — Holistic LLM assessment via OpenRouter (recruiter-quality narrative).


def generate_explanation(candidate, scores, jd_profile=None):
    """
    Generates a plain-English explanation of why this candidate was ranked here.
    (Legacy-compatible wrapper — calls generate_why_selected internally.)

    Args:
        candidate  (dict): Raw candidate record
        scores     (dict): Dict with keys: semantic, retrieval, production,
                           behavioral, assessment, honeypot_penalty, final_score
        jd_profile (dict|None): Parsed JD profile from jd_parser (optional)

    Returns:
        dict with 'summary' (str) and 'bullets' (list[str])
    """
    return generate_why_selected(candidate, scores, jd_profile)


def generate_why_selected(candidate, scores, jd_profile=None):
    """
    Module 2 — Explainable AI: Why this candidate was selected/ranked highly.

    Returns:
        dict: { 'summary': str, 'bullets': list[str], 'positives': list[str] }
    """
    profile  = candidate.get("profile", {})
    signals  = candidate.get("redrob_signals", {})
    skills   = candidate.get("skills", [])
    jobs     = candidate.get("career_history", [])

    name        = profile.get("anonymized_name", "This candidate")
    exp         = float(profile.get("years_of_experience", 0))
    headline    = profile.get("headline", "")
    location    = profile.get("location", "")
    open_work   = str(signals.get("open_to_work_flag", "False")).lower() == "true"
    notice      = int(float(signals.get("notice_period_days", 999)))
    top_skills  = [s["name"] for s in skills[:5]]

    semantic    = scores.get("semantic", 0)
    retrieval   = scores.get("retrieval", 0)
    production  = scores.get("production", 0)
    behavioral  = scores.get("behavioral", 0)
    assessment  = scores.get("assessment", 0)
    penalty     = scores.get("honeypot_penalty", 0)
    final       = scores.get("final_score", 0)

    # JD-aware context
    mandatory_skills = (jd_profile or {}).get("mandatory_skills", [])
    exp_min          = (jd_profile or {}).get("experience_min", 0)
    exp_max          = (jd_profile or {}).get("experience_max", 99)

    bullets   = []
    positives = []  # Only genuine strengths

    # ── Semantic match ─────────────────────────────────────────────────────────
    if semantic >= 0.75:
        msg = "✓ Strong semantic alignment with the job description — profile language closely matches role requirements."
        bullets.append(msg); positives.append(msg)
    elif semantic >= 0.55:
        msg = "✓ Good semantic match with the job description."
        bullets.append(msg); positives.append(msg)
    elif semantic >= 0.40:
        bullets.append("Moderate semantic relevance — covers some but not all core themes of the role.")
    else:
        bullets.append("Low semantic match — profile language does not closely reflect the job requirements.")

    # ── Mandatory skills match ─────────────────────────────────────────────────
    if mandatory_skills:
        cand_skill_names = {s["name"].lower() for s in skills}
        matched_mandatory = [sk for sk in mandatory_skills if sk.lower() in cand_skill_names]
        if matched_mandatory:
            msg = f"✓ Matches {len(matched_mandatory)} mandatory JD skill(s): {', '.join(matched_mandatory[:6])}."
            bullets.append(msg); positives.append(msg)

    # ── Technical domain depth ────────────────────────────────────────────────
    if retrieval >= 8:
        msg = f"✓ Deep domain expertise in retrieval/ranking/search — {retrieval} strong domain keyword signals found."
        bullets.append(msg); positives.append(msg)
    elif retrieval >= 4:
        msg = f"✓ Solid retrieval and search domain background ({retrieval} keyword signals)."
        bullets.append(msg); positives.append(msg)
    elif retrieval > 0:
        bullets.append(f"Limited retrieval domain signals ({retrieval}). May need upskilling in core IR/ranking areas.")
    else:
        bullets.append("No retrieval/ranking domain keywords found. May be a poor domain fit.")

    # ── Production experience ─────────────────────────────────────────────────
    if production >= 5:
        msg = "✓ Strong production engineering signals — experience deploying ML/AI systems at scale."
        bullets.append(msg); positives.append(msg)
    elif production >= 2:
        msg = "✓ Some production/deployment experience detected in their background."
        bullets.append(msg); positives.append(msg)
    else:
        bullets.append("Limited evidence of production ML deployment experience.")

    # ── Behavioral signals ────────────────────────────────────────────────────
    if behavioral >= 70:
        msg = "✓ Highly engaged candidate — strong recruiter response rate, interview completion, and offer acceptance history."
        bullets.append(msg); positives.append(msg)
    elif behavioral >= 45:
        msg = "✓ Moderate engagement signals. Generally responsive to recruiters."
        bullets.append(msg); positives.append(msg)
    else:
        bullets.append("Low engagement signals — may be hard to reach or currently passive.")

    # ── Assessments ───────────────────────────────────────────────────────────
    if assessment >= 70:
        msg = f"✓ High platform assessment scores ({assessment:.0f}/100) — verified technical skills."
        bullets.append(msg); positives.append(msg)
    elif assessment >= 40:
        bullets.append(f"Average assessment performance ({assessment:.0f}/100).")
    elif assessment > 0:
        bullets.append(f"Below-average assessment scores ({assessment:.0f}/100) — skills may need validation.")
    else:
        bullets.append("No skill assessments completed on platform.")

    # ── Experience ────────────────────────────────────────────────────────────
    if exp_min > 0 and exp_max > 0:
        if exp_min <= exp <= exp_max:
            msg = f"✓ Experience OK: {exp:.0f} yrs — within the {exp_min}–{exp_max} year target range."
            bullets.append(msg); positives.append(msg)
        elif exp > exp_max:
            bullets.append(f"Overqualified: {exp:.0f} yrs vs {exp_min}–{exp_max} yr requirement (may have higher salary expectations).")
        else:
            bullets.append(f"Under target: {exp:.0f} yrs vs {exp_min}+ yr requirement.")
    elif exp >= 7:
        msg = f"✓ Senior-level: {exp:.0f} years of experience."
        bullets.append(msg); positives.append(msg)
    elif exp >= 4:
        bullets.append(f"{exp:.0f} years of experience — mid-level, shows promise.")
    else:
        bullets.append(f"Only {exp:.0f} years of experience — may be below role requirements.")

    # ── Availability ──────────────────────────────────────────────────────────
    if open_work and notice <= 30:
        msg = f"✓ Immediately available: open to work with just {notice}-day notice. Can start quickly."
        bullets.append(msg); positives.append(msg)
    elif open_work:
        msg = f"✓ Open to work with {notice}-day notice period."
        bullets.append(msg); positives.append(msg)
    else:
        bullets.append(f"Not actively looking (notice period: {notice} days). May require extra convincing.")

    # ── Honeypot penalty ──────────────────────────────────────────────────────
    if penalty > 0:
        bullets.append(f"⚠ Profile quality penalty applied (-{penalty:.1f} pts) — some suspicious signals detected. Review manually.")

    # ── Summary line ──────────────────────────────────────────────────────────
    if final >= 65:
        sentiment = "Excellent fit"
    elif final >= 50:
        sentiment = "Strong candidate"
    elif final >= 35:
        sentiment = "Worth considering"
    else:
        sentiment = "Below threshold"

    summary = (
        f"{sentiment}. {name} ({headline}) brings {exp:.0f} years of experience from {location}. "
        f"Top skills: {', '.join(top_skills) if top_skills else 'not listed'}."
    )

    return {
        "summary":   summary,
        "bullets":   bullets,
        "positives": positives,
    }


def generate_why_not_selected(candidate, scores, jd_profile=None):
    """
    Module 3 — Why Not Selected: For rejected/low-ranked candidates, explain
    the specific reasons they didn't make the shortlist.

    Returns:
        dict: { 'summary': str, 'reasons': list[str], 'missing_skills': list[str] }
    """
    profile  = candidate.get("profile", {})
    signals  = candidate.get("redrob_signals", {})
    skills   = candidate.get("skills", [])

    name        = profile.get("anonymized_name", "This candidate")
    exp         = float(profile.get("years_of_experience", 0))
    open_work   = str(signals.get("open_to_work_flag", "False")).lower() == "true"
    notice      = int(float(signals.get("notice_period_days", 999)))

    semantic    = scores.get("semantic", 0)
    retrieval   = scores.get("retrieval", 0)
    production  = scores.get("production", 0)
    behavioral  = scores.get("behavioral", 0)
    assessment  = scores.get("assessment", 0)
    penalty     = scores.get("honeypot_penalty", 0)
    final       = scores.get("final_score", 0)

    # JD context
    mandatory_skills = (jd_profile or {}).get("mandatory_skills", [])
    exp_min          = (jd_profile or {}).get("experience_min", 0)
    exp_max          = (jd_profile or {}).get("experience_max", 99)

    reasons       = []
    missing_skills = []

    # ── Missing mandatory skills ───────────────────────────────────────────────
    if mandatory_skills:
        cand_skill_names = {s["name"].lower() for s in skills}
        missing = [sk for sk in mandatory_skills if sk.lower() not in cand_skill_names]
        if missing:
            missing_skills = missing
            reasons.append(f"✗ Missing {len(missing)} mandatory JD skill(s): {', '.join(missing[:6])}")

    # ── Semantic mismatch ─────────────────────────────────────────────────────
    if semantic < 0.40:
        reasons.append(f"✗ Poor semantic alignment ({semantic*100:.1f}%) — profile language does not match JD theme")
    elif semantic < 0.50:
        reasons.append(f"✗ Weak semantic alignment ({semantic*100:.1f}%) — only partially matches JD requirements")

    # ── Experience gap ────────────────────────────────────────────────────────
    if exp_min > 0 and exp < exp_min:
        reasons.append(f"✗ Insufficient experience: {exp:.0f} yrs vs {exp_min}+ yrs required")
    elif exp < 2:
        reasons.append(f"✗ Very limited experience ({exp:.0f} yrs) — likely below role expectations")

    # ── No production ML ──────────────────────────────────────────────────────
    if production == 0:
        reasons.append("✗ No production ML deployment signals — role likely requires deployed-systems experience")

    # ── No retrieval domain ───────────────────────────────────────────────────
    if retrieval == 0:
        reasons.append("✗ No retrieval/search/ranking domain keywords — domain expertise not evident")

    # ── Weak behavioral signals ───────────────────────────────────────────────
    if behavioral < 25:
        reasons.append(f"✗ Very weak behavioral signals (score: {behavioral:.0f}/100) — candidate may be unresponsive or inactive")
    elif behavioral < 40:
        reasons.append(f"✗ Low engagement signals ({behavioral:.0f}/100) — low recruiter response rate or interview completion")

    # ── Long notice period ────────────────────────────────────────────────────
    if notice > 90:
        reasons.append(f"✗ Long notice period: {notice} days — may not be suitable for urgent hire")

    # ── Not looking ───────────────────────────────────────────────────────────
    if not open_work and notice > 60:
        reasons.append("✗ Not actively looking and has long notice — may require significant convincing")

    # ── Low assessment scores ─────────────────────────────────────────────────
    if 0 < assessment < 35:
        reasons.append(f"✗ Below-average assessment scores ({assessment:.0f}/100) — technical skills flagged")

    # ── Honeypot ──────────────────────────────────────────────────────────────
    if penalty >= 15:
        reasons.append(f"✗ Profile quality concerns (penalty: -{penalty:.0f} pts) — manual review recommended")

    # ── Summary ───────────────────────────────────────────────────────────────
    n_reasons = len(reasons)
    if n_reasons == 0:
        summary = f"{name} scored {final:.1f}/100 — marginally below shortlist threshold."
    elif n_reasons <= 2:
        summary = f"{name} scored {final:.1f}/100 — ranked lower due to {n_reasons} key gap(s)."
    else:
        summary = f"{name} scored {final:.1f}/100 — multiple gaps identified across {n_reasons} dimensions."

    return {
        "summary":        summary,
        "reasons":        reasons if reasons else ["Score below shortlist threshold — no specific blocking issues."],
        "missing_skills": missing_skills,
    }


# ── OpenRouter Holistic Explanation ──────────────────────────────────────────

_HOLISTIC_SYSTEM = """
You are a Principal Talent Partner at a top-tier tech company with 15+ years of technical recruiting experience.
You will receive a structured JSON with a candidate's profile, quantitative scores, and the target job description.
Your task: write a HOLISTIC, DEEPLY INSIGHTFUL assessment — the kind a CHRO would read before making a hire decision.

Return ONLY a single valid JSON object (no markdown fences, no prose outside JSON) with EXACTLY these keys:

{
  "headline": "<One crisp sentence: seniority verdict + strongest differentiator + biggest risk, e.g. 'Senior-level semantic fit (78%) with strong production ML depth but 90-day notice and no assessment data'>",

  "executive_summary": "<2 sentences max. Bottom-line hiring recommendation and the ONE deciding factor. Read this in 10 seconds and know whether to proceed.>",

  "technical_depth": "<1–2 paragraphs. Analyse the candidate's technical profile against the JD's mandatory and preferred skills. Cite SPECIFIC skills, career roles, and score numbers. Point out skill gaps explicitly. Do NOT be vague.>",

  "culture_and_soft_skills": "<1 paragraph. Based on career trajectory, open-to-work signals, notice period, and engagement (behavioral score), assess cultural and interpersonal fit. Flag job-hopping patterns or long tenures as relevant.>",

  "risk_analysis": "<1 paragraph. Identify the top 2–3 SPECIFIC hiring risks: e.g. overqualification, weak assessment score, honeypot signals, notice period, skill gaps. Quantify where possible.>",

  "recommendation": "<EXACTLY one of: Shortlist | Interview | Consider | Pass>",

  "confidence_score": <integer 0–100 representing your confidence in this recommendation given available data>,

  "strengths": ["<3–6 specific, evidence-backed strengths. Reference skills, scores, or career facts.>"],

  "risk_flags": ["<2–5 specific, actionable risks or concerns. Never generic.>"],

  "interview_questions": ["<4–6 targeted, role-specific questions. Each must probe either a stated gap or verify a claimed strength. Include at least one behavioral (STAR) question.>"],

  "priority_actions": ["<2–3 recruiter next steps, e.g. 'Schedule technical screening focused on production ML system design', 'Verify Python proficiency with take-home test'>"],

  "comparable_profiles": "<Optional: 1 sentence describing what archetype of engineer this person resembles, e.g. 'Data scientist transitioning to ML engineer — strong theory, building production experience'>"
}

CRITICAL RULES:
- Reference ACTUAL numbers from the scores object (e.g. semantic_pct, final_score, behavioral).
- Reference ACTUAL skills and job titles from the candidate data.
- Do NOT invent facts not in the data.
- Be honest about weaknesses — a false positive is more costly than a false negative.
- Every bullet in strengths/risk_flags must be specific enough that a recruiter can act on it.
- Return ONLY the JSON — absolutely no text before or after.
"""


def generate_holistic_explanation(
    candidate: dict,
    scores: dict,
    jd_profile: dict | None = None,
) -> dict | None:
    """
    Holistic LLM-powered candidate assessment via OpenRouter.
    Generates a rich, recruiter-quality narrative for a candidate from the internal DB.

    Args:
        candidate  : Raw candidate record
        scores     : Full score dict from pipeline
        jd_profile : Parsed JD profile (preferably from parse_jd_with_kimi)

    Returns:
        dict with keys: headline, executive_summary, technical_depth, culture_and_soft_skills,
                        risk_analysis, recommendation, confidence_score, strengths,
                        risk_flags, interview_questions, priority_actions, comparable_profiles
        Returns None if LLM is unavailable (caller falls back to rule-based).
    """
    try:
        from kimi_client import kimi_json, is_available
        if not is_available():
            return None
    except ImportError:
        return None

    profile  = candidate.get("profile", {})
    skills   = candidate.get("skills", [])
    career   = candidate.get("career_history", [])[:6]
    signals  = candidate.get("redrob_signals", {})
    edu      = candidate.get("education", [])[:3]

    # Build a rich context payload
    context = {
        "candidate": {
            "name":             profile.get("anonymized_name", "Candidate"),
            "headline":         profile.get("headline", ""),
            "experience_years": float(profile.get("years_of_experience", 0)),
            "location":         profile.get("location", ""),
            "summary":          profile.get("summary", "")[:500],
            "top_skills":       [s["name"] for s in skills[:15]],
            "notice_days":      signals.get("notice_period_days", "unknown"),
            "open_to_work":     signals.get("open_to_work_flag", False),
            "response_rate":    signals.get("response_rate", None),
            "offer_accepted":   signals.get("offer_accepted", None),
            "career_history":   [
                {
                    "title":    j.get("title", ""),
                    "company":  j.get("company", ""),
                    "months":   j.get("duration_months", 0),
                    "current":  j.get("is_current", False),
                }
                for j in career
            ],
            "education": [
                {
                    "degree":      e.get("degree", ""),
                    "institution": e.get("institution", ""),
                }
                for e in edu
            ],
        },
        "scores": {
            "final_score":        round(scores.get("final_score", 0), 1),
            "semantic_pct":       round(scores.get("semantic", 0) * 100, 1),
            "experience_fit_pct": round(scores.get("experience_fit", 0) * 100, 1),
            "production_signals": scores.get("production", 0),
            "retrieval_signals":  scores.get("retrieval", 0),
            "behavioral_score":   round(scores.get("behavioral", 0), 1),
            "assessment_score":   round(scores.get("assessment", 0), 1),
            "skill_bonus_pct":    round(scores.get("skill_bonus", 0) * 100, 1),
            "honeypot_penalty":   scores.get("honeypot_penalty", 0),
        },
        "jd_requirements": {
            "title":            (jd_profile or {}).get("title", ""),
            "seniority":        (jd_profile or {}).get("seniority", ""),
            "experience_range": (jd_profile or {}).get("experience_label", ""),
            "mandatory_skills": (jd_profile or {}).get("mandatory_skills", [])[:12],
            "preferred_skills": (jd_profile or {}).get("preferred_skills", [])[:8],
            "implicit_skills":  (jd_profile or {}).get("implicit_skills", [])[:6],
            "soft_skills":      (jd_profile or {}).get("soft_skills", [])[:5],
            "domain":           (jd_profile or {}).get("domain", ""),
            "culture_signals":  (jd_profile or {}).get("culture_signals", []),
            "jd_summary":       (jd_profile or {}).get("summary", ""),
        },
    }

    import json as _json
    result = kimi_json(
        messages=[{"role": "user", "content": _json.dumps(context, ensure_ascii=False)}],
        system_prompt=_HOLISTIC_SYSTEM,
        temperature=0.35,
        max_tokens=1800,
    )

    if result and isinstance(result, dict) and "executive_summary" in result:
        result.setdefault("headline",               "")
        result.setdefault("executive_summary",      "")
        result.setdefault("technical_depth",        "")
        result.setdefault("culture_and_soft_skills","")
        result.setdefault("risk_analysis",          "")
        result.setdefault("recommendation",         "Consider")
        result.setdefault("confidence_score",       50)
        result.setdefault("strengths",              [])
        result.setdefault("risk_flags",             [])
        result.setdefault("interview_questions",    [])
        result.setdefault("priority_actions",       [])
        result.setdefault("comparable_profiles",    "")
        return result

    # Backward compat: if LLM returned older "narrative" key, remap it
    if result and isinstance(result, dict) and "narrative" in result:
        result["executive_summary"] = result.pop("narrative", "")
        result.setdefault("headline",               "")
        result.setdefault("recommendation",         "Consider")
        result.setdefault("confidence_score",       50)
        result.setdefault("strengths",              [])
        result.setdefault("risk_flags",             [])
        result.setdefault("interview_questions",    [])
        result.setdefault("priority_actions",       [])
        result.setdefault("comparable_profiles",    "")
        return result

    return None


# ── Holistic Explanation for Uploaded Resumes (match flow) ────────────────────

_HOLISTIC_MATCH_SYSTEM = """
You are a Principal Talent Partner at a top-tier tech company.
You will receive a resume's parsed data and its fit scores against a job description.
Write a HOLISTIC, INSIGHTFUL candidate assessment a hiring manager would trust.

Return ONLY a single valid JSON object (no markdown fences) with EXACTLY these keys:

{
  "headline": "<One crisp sentence verdict: fit level + key differentiator + top risk>",

  "executive_summary": "<2 sentences. Bottom-line recommendation and the deciding factor.>",

  "technical_assessment": "<1–2 paragraphs. Analyse skill overlap vs JD requirements. Which mandatory skills are present? Which are missing? Cite specific skills by name.>",

  "experience_analysis": "<1 paragraph. How does their career trajectory align with the role level? Any notable companies, domains, or patterns?>",

  "recommendation": "<EXACTLY one of: Shortlist | Interview | Consider | Pass>",

  "confidence_score": <integer 0–100>,

  "strengths": ["<3–5 specific, evidence-backed strengths>"],

  "gaps": ["<2–4 specific skill or experience gaps vs JD requirements>"],

  "interview_questions": ["<3–5 targeted questions probing gaps or verifying strengths>"],

  "next_steps": ["<2–3 concrete recruiter actions>"]
}

CRITICAL: Reference actual scores, actual skill names, and actual job history facts.
Do NOT invent data. Return ONLY the JSON.
"""


def generate_holistic_match_explanation(
    resume: dict,
    fit_result: dict,
    jd_text: str = "",
    jd_skills: list | None = None,
) -> dict | None:
    """
    Holistic LLM-powered assessment for UPLOADED resumes (the /match flow).

    Args:
        resume     : Parsed resume dict from resume_parser
        fit_result : Score dict from resume_matcher.match_one
        jd_text    : Raw JD text (used for context, first 600 chars)
        jd_skills  : List of skills parsed from the JD

    Returns:
        dict with holistic assessment keys, or None if LLM unavailable.
    """
    try:
        from kimi_client import kimi_json, is_available
        if not is_available():
            return None
    except ImportError:
        return None

    scores = fit_result.get("scores", {})

    context = {
        "candidate": {
            "name":             resume.get("name", "Candidate"),
            "experience_years": round(float(resume.get("experience_years", 0) or 0), 1),
            "skills":           resume.get("skills", [])[:15],
            "text_excerpt":     resume.get("text", "")[:600],
        },
        "fit_scores": {
            "overall_fit_pct":     fit_result.get("fit_score", 0),
            "semantic_pct":        scores.get("semantic_pct", 0),
            "skill_match_pct":     scores.get("skill_match_pct", 0),
            "domain_keyword_hits": scores.get("domain_hits", 0),
            "experience_fit_pct":  scores.get("experience_fit", 0),
        },
        "jd_requirements": {
            "required_skills": (jd_skills or [])[:15],
            "matched_skills":  fit_result.get("matched_skills", []),
            "missing_skills":  fit_result.get("missing_skills", []),
            "jd_excerpt":      jd_text[:600],
        },
    }

    import json as _json
    result = kimi_json(
        messages=[{"role": "user", "content": _json.dumps(context, ensure_ascii=False)}],
        system_prompt=_HOLISTIC_MATCH_SYSTEM,
        temperature=0.35,
        max_tokens=1400,
    )

    if result and isinstance(result, dict) and "executive_summary" in result:
        result.setdefault("headline",             "")
        result.setdefault("executive_summary",    "")
        result.setdefault("technical_assessment", "")
        result.setdefault("experience_analysis",  "")
        result.setdefault("recommendation",       "Consider")
        result.setdefault("confidence_score",     50)
        result.setdefault("strengths",            [])
        result.setdefault("gaps",                 [])
        result.setdefault("interview_questions",  [])
        result.setdefault("next_steps",           [])
        return result

    return None
