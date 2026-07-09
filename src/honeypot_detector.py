# src/honeypot_detector.py
# Detects fake, inflated, or keyword-stuffed candidate profiles

import re


# --- Penalty thresholds ---
MAX_SKILLS_BEFORE_PENALTY = 30          # More than this looks stuffed
MIN_EXPERIENCE_FOR_SKILLS = 2           # Years needed to justify many skills
KEYWORD_STUFF_THRESHOLD   = 8           # Same keyword repeated >8x = stuffing
SUSPICIOUSLY_SHORT_JOB    = 1           # Jobs under 1 month are suspicious


def _safe_float(val, default=0.0):
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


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
    summary  = str(profile.get("summary", ""))
    exp      = _safe_float(profile.get("years_of_experience", 0))

    # 1. Skill stuffing — too many skills for experience level
    skill_count = len(skills)
    if skill_count > MAX_SKILLS_BEFORE_PENALTY and exp < MIN_EXPERIENCE_FOR_SKILLS:
        flags.append(f"Skill stuffing: {skill_count} skills listed with only {exp:.1f} yrs experience")
        penalty += 15.0
    elif skill_count > 50:
        flags.append(f"Excessive skills: {skill_count} skills listed")
        penalty += 8.0

    # 2. Keyword repetition in headline + summary
    full_text = (headline + " " + summary).lower()
    words     = re.findall(r'\b\w+\b', full_text)
    from collections import Counter
    word_freq = Counter(words)
    for word, count in word_freq.items():
        if len(word) > 4 and count > KEYWORD_STUFF_THRESHOLD:
            flags.append(f"Keyword stuffing: '{word}' repeated {count}x in headline/summary")
            penalty += min(count * 1.5, 10.0)
            break  # One flag is enough

    # 3. Suspicious career history — very short jobs everywhere
    if jobs:
        short_jobs = [j for j in jobs if _safe_float(j.get("duration_months", 12)) < SUSPICIOUSLY_SHORT_JOB]
        if len(short_jobs) > 2:
            flags.append(f"Job hopping: {len(short_jobs)} jobs under 1 month")
            penalty += 5.0

    # 4. No verified contact info
    verified_email = str(signals.get("verified_email", "False")).lower() == "true"
    verified_phone = str(signals.get("verified_phone", "False")).lower() == "true"
    if not verified_email and not verified_phone:
        flags.append("No verified contact info (email or phone)")
        penalty += 5.0

    # 5. Zero engagement despite being active
    profile_views = _safe_float(signals.get("profile_views_received_30d", 0))
    response_rate = _safe_float(signals.get("recruiter_response_rate", 1))
    if profile_views > 50 and response_rate == 0:
        flags.append("High views but zero recruiter response — possible ghost profile")
        penalty += 5.0

    # 6. Profile completeness is suspiciously low
    completeness = _safe_float(signals.get("profile_completeness_score", 100))
    if completeness < 30:
        flags.append(f"Very low profile completeness: {completeness:.0f}%")
        penalty += 5.0

    is_honeypot = penalty >= 20.0

    return {
        "is_honeypot": is_honeypot,
        "penalty":     round(min(penalty, 30.0), 2),
        "flags":       flags,
    }
