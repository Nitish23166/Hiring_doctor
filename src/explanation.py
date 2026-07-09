# src/explanation.py
# Generates human-readable explanations for why a candidate was ranked at their position


def generate_explanation(candidate, scores):
    """
    Generates a plain-English explanation of why this candidate was ranked here.

    Args:
        candidate (dict): Raw candidate record
        scores    (dict): Dict with keys: semantic, retrieval, production,
                          behavioral, assessment, honeypot_penalty, final_score
    Returns:
        dict with 'summary' (str) and 'bullets' (list[str])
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

    bullets = []

    # --- Semantic match ---
    if semantic >= 0.75:
        bullets.append("Strong semantic alignment with the job description — profile language closely matches role requirements.")
    elif semantic >= 0.55:
        bullets.append("Good semantic match with the job description.")
    elif semantic >= 0.40:
        bullets.append("Moderate semantic relevance — covers some but not all core themes of the role.")
    else:
        bullets.append("Low semantic match — profile language does not closely reflect the job requirements.")

    # --- Technical domain depth ---
    if retrieval >= 8:
        bullets.append(f"Deep domain expertise in retrieval/ranking/search — {retrieval} strong domain keyword signals found.")
    elif retrieval >= 4:
        bullets.append(f"Solid retrieval and search domain background ({retrieval} keyword signals).")
    elif retrieval > 0:
        bullets.append(f"Limited retrieval domain signals ({retrieval}). May need upskilling in core IR/ranking areas.")
    else:
        bullets.append("No retrieval/ranking domain keywords found. May be a poor domain fit.")

    # --- Production experience ---
    if production >= 5:
        bullets.append("Strong production engineering signals — experience deploying ML/AI systems at scale.")
    elif production >= 2:
        bullets.append("Some production/deployment experience detected in their background.")
    else:
        bullets.append("Limited evidence of production ML deployment experience.")

    # --- Behavioral signals ---
    if behavioral >= 70:
        bullets.append("Highly engaged candidate — strong recruiter response rate, interview completion, and offer acceptance history.")
    elif behavioral >= 45:
        bullets.append("Moderate engagement signals. Generally responsive to recruiters.")
    else:
        bullets.append("Low engagement signals — may be hard to reach or currently passive.")

    # --- Assessments ---
    if assessment >= 70:
        bullets.append(f"High platform assessment scores ({assessment:.0f}/100) — verified technical skills.")
    elif assessment >= 40:
        bullets.append(f"Average assessment performance ({assessment:.0f}/100).")
    elif assessment > 0:
        bullets.append(f"Below-average assessment scores ({assessment:.0f}/100) — skills may need validation.")
    else:
        bullets.append("No skill assessments completed on platform.")

    # --- Experience ---
    if exp >= 7:
        bullets.append(f"Senior-level: {exp:.1f} years of experience. Well within the 5-9 year target range.")
    elif exp >= 4:
        bullets.append(f"{exp:.1f} years of experience — junior end of the target range, but shows promise.")
    else:
        bullets.append(f"Only {exp:.1f} years of experience — below the typical 5+ year requirement for this role.")

    # --- Availability ---
    if open_work and notice <= 30:
        bullets.append(f"Immediately available: open to work with just {notice}-day notice. Can start quickly.")
    elif open_work:
        bullets.append(f"Open to work with {notice}-day notice period.")
    else:
        bullets.append(f"Not actively looking (notice period: {notice} days). May require extra convincing.")

    # --- Honeypot penalty ---
    if penalty > 0:
        bullets.append(f"Profile quality penalty applied (-{penalty:.1f} pts) — some suspicious signals detected. Review manually.")

    # --- Summary line ---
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
        "summary": summary,
        "bullets": bullets,
    }
