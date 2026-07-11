# src/honeypot_detector.py
# Module 10 — Enhanced Honeypot Detection
# Detects fake, inflated, or keyword-stuffed candidate profiles.
# v2: adds impossible timeline, summary/skills mismatch, and inflated assessment checks.

import re
from collections import Counter


# ── Penalty thresholds ─────────────────────────────────────────────────────────
MAX_SKILLS_BEFORE_PENALTY  = 30   # More than this looks stuffed
MIN_EXPERIENCE_FOR_SKILLS  = 2    # Years needed to justify many skills
KEYWORD_STUFF_THRESHOLD    = 8    # Same keyword repeated >8x = stuffing
SUSPICIOUSLY_SHORT_JOB     = 1    # Jobs under 1 month are suspicious


def _safe_float(val, default=0.0):
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _overlapping_jobs_count(jobs: list) -> int:
    """
    Count how many jobs have duration_months == 0 or impossibly short, 
    or detect if candidate held more than 2 simultaneous roles.
    Returns the number of jobs that appear to overlap or be impossible.
    """
    # Build (start_approx, end_approx) from duration_months + is_current
    # Since we don't have exact dates, use duration heuristic:
    # Multiple current jobs is suspicious
    current_jobs = [j for j in jobs if j.get("is_current", False)]
    if len(current_jobs) > 1:
        return len(current_jobs)

    # Jobs with zero duration listed as non-current are suspicious
    zero_dur = [j for j in jobs if not j.get("is_current", False)
                and _safe_float(j.get("duration_months", 12)) < 0.5]
    return len(zero_dur)


def _summary_career_mismatch(profile: dict, jobs: list) -> bool:
    """
    Detect mismatch: summary claims senior/lead/expert roles but
    total experience is < 2 years.
    """
    exp  = _safe_float(profile.get("years_of_experience", 0))
    if exp >= 3:
        return False

    summary  = str(profile.get("summary",  "")).lower()
    headline = str(profile.get("headline", "")).lower()
    senior_kws = [
        "senior", "lead", "principal", "director", "head of",
        "10+ years", "decade", "expert", "architect", "chief",
    ]
    return any(kw in summary + headline for kw in senior_kws)


def _inflated_assessments(signals: dict) -> bool:
    """
    Detect unrealistically perfect assessment scores (>= 95 on ALL categories).
    Legitimate candidates rarely score perfectly on every assessment.
    """
    assessments = signals.get("skill_assessment_scores", {})
    if not assessments or len(assessments) < 3:
        return False
    return all(_safe_float(v) >= 95 for v in assessments.values())


def detect_honeypot(candidate):
    """
    Returns a dict:
        is_honeypot (bool): True if the profile looks fake/stuffed
        penalty     (float): Score to subtract (0-30), higher = worse
        flags       (list[str]): Human-readable reasons
    """
    flags   = []
    penalty = 0.0

    profile  = candidate.get("profile", {})
    signals  = candidate.get("redrob_signals", {})
    skills   = candidate.get("skills", [])
    jobs     = candidate.get("career_history", [])
    headline = str(profile.get("headline", ""))
    summary  = str(profile.get("summary",  ""))
    exp      = _safe_float(profile.get("years_of_experience", 0))

    # ── 1. Skill stuffing — too many skills for experience level ──────────────
    skill_count = len(skills)
    if skill_count > MAX_SKILLS_BEFORE_PENALTY and exp < MIN_EXPERIENCE_FOR_SKILLS:
        flags.append(f"Skill stuffing: {skill_count} skills listed with only {exp:.1f} yrs experience")
        penalty += 15.0
    elif skill_count > 50:
        flags.append(f"Excessive skills: {skill_count} skills listed")
        penalty += 8.0

    # ── 2. Keyword repetition in headline + summary ───────────────────────────
    full_text = (headline + " " + summary).lower()
    words     = re.findall(r'\b\w+\b', full_text)
    word_freq = Counter(words)
    for word, count in word_freq.items():
        if len(word) > 4 and count > KEYWORD_STUFF_THRESHOLD:
            flags.append(f"Keyword stuffing: '{word}' repeated {count}x in headline/summary")
            penalty += min(count * 1.5, 10.0)
            break  # one flag is enough

    # ── 3. Suspicious career history — very short jobs everywhere ─────────────
    if jobs:
        short_jobs = [j for j in jobs
                      if _safe_float(j.get("duration_months", 12)) < SUSPICIOUSLY_SHORT_JOB]
        if len(short_jobs) > 2:
            flags.append(f"Job hopping: {len(short_jobs)} jobs under 1 month")
            penalty += 5.0

    # ── 4. No verified contact info ───────────────────────────────────────────
    verified_email = str(signals.get("verified_email", "False")).lower() == "true"
    verified_phone = str(signals.get("verified_phone", "False")).lower() == "true"
    if not verified_email and not verified_phone:
        flags.append("No verified contact info (email or phone)")
        penalty += 5.0

    # ── 5. Zero engagement despite being active ───────────────────────────────
    profile_views = _safe_float(signals.get("profile_views_received_30d", 0))
    response_rate = _safe_float(signals.get("recruiter_response_rate", 1))
    if profile_views > 50 and response_rate == 0:
        flags.append("High views but zero recruiter response — possible ghost profile")
        penalty += 5.0

    # ── 6. Profile completeness is suspiciously low ───────────────────────────
    completeness = _safe_float(signals.get("profile_completeness_score", 100))
    if completeness < 30:
        flags.append(f"Very low profile completeness: {completeness:.0f}%")
        penalty += 5.0

    # ── 7. [NEW v2] Impossible career timeline ────────────────────────────────
    overlap_count = _overlapping_jobs_count(jobs)
    if overlap_count > 1:
        flags.append(f"Impossible timeline: {overlap_count} simultaneous or zero-duration jobs")
        penalty += 8.0

    # ── 8. [NEW v2] Summary ↔ career mismatch ─────────────────────────────────
    if _summary_career_mismatch(profile, jobs):
        flags.append("Seniority mismatch: claims senior/expert level with <3 yrs experience")
        penalty += 7.0

    # ── 9. [NEW v2] Inflated assessment scores ────────────────────────────────
    if _inflated_assessments(signals):
        assessments = signals.get("skill_assessment_scores", {})
        flags.append(
            f"Suspiciously perfect assessments: all {len(assessments)} scores ≥ 95/100"
        )
        penalty += 8.0

    is_honeypot = penalty >= 20.0

    return {
        "is_honeypot": is_honeypot,
        "penalty":     round(min(penalty, 30.0), 2),
        "flags":       flags,
    }
