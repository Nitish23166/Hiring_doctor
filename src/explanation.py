# src/explanation.py
# Modules 2 & 3 — Explainable AI: Why Selected + Why Not Selected
# Generates human-readable explanations for both selected and rejected candidates.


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


# ── Kimi K3 Holistic Explanation ──────────────────────────────────────────────

_HOLISTIC_SYSTEM = """
You are a senior technical recruiter writing a detailed candidate assessment.
You will receive a structured JSON containing a candidate’s profile, scores, and the job description profile.
Write a holistic, honest, recruiter-quality narrative assessment.

Format your response as a JSON with these keys:
{
  "headline": "<one-line verdict, e.g. 'Strong technical fit with minor availability concern'>",
  "narrative": "<3-5 paragraph holistic analysis: fit summary, technical strengths, culture/soft-skill fit, gaps/risks, final hiring recommendation>",
  "recommendation": "<one of: Shortlist | Interview | Consider | Pass>",
  "risk_flags": ["<specific risk or concern>"],
  "strengths": ["<key strength>"],
  "interview_questions": ["<tailored question to probe a gap or verify a strength>"]
}

Be specific, objective, and actionable. Reference actual scores and skills from the data.
Avoid generic phrases — make every sentence earn its place.
Do NOT invent information not present in the data.
Return ONLY the JSON — no prose, no markdown fences.
"""


def generate_holistic_explanation(
    candidate: dict,
    scores: dict,
    jd_profile: dict | None = None,
) -> dict | None:
    """
    Module 2+ — Kimi K3 Holistic Explanation.
    Generates a rich, recruiter-quality narrative for a candidate.

    Args:
        candidate  : Raw candidate record
        scores     : Full score dict from pipeline
        jd_profile : Parsed JD profile (preferably from parse_jd_with_kimi)

    Returns:
        dict with keys: headline, narrative, recommendation, risk_flags,
                        strengths, interview_questions
        Returns None if Kimi is unavailable (caller should fall back to rule-based).
    """
    try:
        from kimi_client import kimi_json, is_available
        if not is_available():
            return None
    except ImportError:
        return None

    profile  = candidate.get("profile", {})
    skills   = candidate.get("skills", [])
    career   = candidate.get("career_history", [])[:5]
    signals  = candidate.get("redrob_signals", {})

    # Build a compact context payload (keep tokens lean)
    context = {
        "candidate": {
            "name":             profile.get("anonymized_name", "Candidate"),
            "headline":         profile.get("headline", ""),
            "experience_years": float(profile.get("years_of_experience", 0)),
            "location":         profile.get("location", ""),
            "top_skills":       [s["name"] for s in skills[:12]],
            "notice_days":      signals.get("notice_period_days", "?"),
            "open_to_work":     signals.get("open_to_work_flag", False),
            "career_history":   [
                {
                    "title":   j.get("title", ""),
                    "company": j.get("company", ""),
                    "months":  j.get("duration_months", 0),
                }
                for j in career
            ],
        },
        "scores": {
            "final_score":      scores.get("final_score", 0),
            "semantic_pct":     round(scores.get("semantic", 0) * 100, 1),
            "experience_fit":   round(scores.get("experience_fit", 0) * 100, 1),
            "production":       scores.get("production", 0),
            "behavioral":       scores.get("behavioral", 0),
            "assessment":       scores.get("assessment", 0),
            "retrieval":        scores.get("retrieval", 0),
            "honeypot_penalty": scores.get("honeypot_penalty", 0),
        },
        "jd_profile": {
            "title":             (jd_profile or {}).get("title", ""),
            "seniority":         (jd_profile or {}).get("seniority", ""),
            "experience_label":  (jd_profile or {}).get("experience_label", ""),
            "mandatory_skills":  (jd_profile or {}).get("mandatory_skills", [])[:10],
            "preferred_skills":  (jd_profile or {}).get("preferred_skills", [])[:6],
            "domain":            (jd_profile or {}).get("domain", ""),
            "culture_signals":   (jd_profile or {}).get("culture_signals", []),
        }
    }

    import json as _json
    result = kimi_json(
        messages=[{"role": "user", "content": _json.dumps(context, ensure_ascii=False)}],
        system_prompt=_HOLISTIC_SYSTEM,
        temperature=0.4,
        max_tokens=1400,
    )

    if result and isinstance(result, dict) and "narrative" in result:
        result.setdefault("headline",             "")
        result.setdefault("recommendation",       "Consider")
        result.setdefault("risk_flags",            [])
        result.setdefault("strengths",             [])
        result.setdefault("interview_questions",   [])
        return result

    return None

