# src/comparator.py
# Module 4 — Candidate Comparison
# Compare two ranked candidates head-to-head across all scoring dimensions.

from feature_extractor import extract_skill_names


def _skill_overlap_pct(candidate_skills: list[str], jd_skills: list[str]) -> float:
    """Return percentage of JD skills present in candidate profile (0–100)."""
    if not jd_skills:
        return 0.0
    jd_set   = {s.lower() for s in jd_skills}
    cand_set = {s.lower() for s in candidate_skills}
    return round(len(jd_set & cand_set) / len(jd_set) * 100, 1)


def _winner(a_val, b_val, higher_is_better=True) -> str:
    """Return 'A', 'B', or 'Tie'."""
    if higher_is_better:
        if a_val > b_val + 1e-6:  return "A"
        if b_val > a_val + 1e-6:  return "B"
    else:
        if a_val < b_val - 1e-6:  return "A"
        if b_val < a_val - 1e-6:  return "B"
    return "Tie"


def compare_candidates(result_a: dict, result_b: dict, jd_profile: dict) -> dict:
    """
    Compare two pipeline result dicts (as returned by run_pipeline).

    Args:
        result_a   (dict): Full result dict for candidate A.
        result_b   (dict): Full result dict for candidate B.
        jd_profile (dict): Parsed JD profile from jd_parser.parse_jd().

    Returns:
        dict: Comparison table with per-metric winner and overall recommendation.
    """
    jd_skills = jd_profile.get("all_skills", [])

    def _safe_score(result: dict) -> dict:
        return result.get("scores", {})

    sa = _safe_score(result_a)
    sb = _safe_score(result_b)

    # ── Skill overlap ──────────────────────────────────────────────────────────
    skills_a = result_a.get("skills", [])
    skills_b = result_b.get("skills", [])
    skill_pct_a = _skill_overlap_pct(skills_a, jd_skills)
    skill_pct_b = _skill_overlap_pct(skills_b, jd_skills)

    # ── Experience ────────────────────────────────────────────────────────────
    exp_a = result_a.get("experience_years", 0)
    exp_b = result_b.get("experience_years", 0)
    exp_min = jd_profile.get("experience_min", 0)
    exp_max = jd_profile.get("experience_max", 99)

    def _exp_score(yrs):
        if exp_min <= yrs <= exp_max: return 100
        if yrs > exp_max: return 90
        return round(max(yrs / max(exp_min, 1), 0) * 100, 1)

    exp_score_a = _exp_score(exp_a)
    exp_score_b = _exp_score(exp_b)

    # ── Notice period ─────────────────────────────────────────────────────────
    beh_a = result_a.get("behavioral", {})
    beh_b = result_b.get("behavioral", {})
    notice_a = beh_a.get("notice_period_days", 999)
    notice_b = beh_b.get("notice_period_days", 999)

    # ── Build metrics table ────────────────────────────────────────────────────
    metrics = [
        {
            "metric":      "Final Score",
            "value_a":     round(sa.get("final_score", 0), 1),
            "value_b":     round(sb.get("final_score", 0), 1),
            "unit":        "/100",
            "winner":      _winner(sa.get("final_score", 0), sb.get("final_score", 0)),
        },
        {
            "metric":      "Semantic Match",
            "value_a":     round(sa.get("semantic", 0) * 100, 1),
            "value_b":     round(sb.get("semantic", 0) * 100, 1),
            "unit":        "%",
            "winner":      _winner(sa.get("semantic", 0), sb.get("semantic", 0)),
        },
        {
            "metric":      "Skill Match",
            "value_a":     skill_pct_a,
            "value_b":     skill_pct_b,
            "unit":        "%",
            "winner":      _winner(skill_pct_a, skill_pct_b),
        },
        {
            "metric":      "Experience Fit",
            "value_a":     exp_score_a,
            "value_b":     exp_score_b,
            "unit":        "/100",
            "winner":      _winner(exp_score_a, exp_score_b),
        },
        {
            "metric":      "Experience (Years)",
            "value_a":     round(exp_a, 1),
            "value_b":     round(exp_b, 1),
            "unit":        " yrs",
            "winner":      "Tie",   # Not a direct winner metric
        },
        {
            "metric":      "Behavioral Score",
            "value_a":     round(sa.get("behavioral", 0), 1),
            "value_b":     round(sb.get("behavioral", 0), 1),
            "unit":        "/100",
            "winner":      _winner(sa.get("behavioral", 0), sb.get("behavioral", 0)),
        },
        {
            "metric":      "Assessment Score",
            "value_a":     round(sa.get("assessment", 0), 1),
            "value_b":     round(sb.get("assessment", 0), 1),
            "unit":        "/100",
            "winner":      _winner(sa.get("assessment", 0), sb.get("assessment", 0)),
        },
        {
            "metric":      "Production Depth",
            "value_a":     sa.get("production", 0),
            "value_b":     sb.get("production", 0),
            "unit":        " signals",
            "winner":      _winner(sa.get("production", 0), sb.get("production", 0)),
        },
        {
            "metric":      "Domain Depth",
            "value_a":     sa.get("retrieval", 0),
            "value_b":     sb.get("retrieval", 0),
            "unit":        " signals",
            "winner":      _winner(sa.get("retrieval", 0), sb.get("retrieval", 0)),
        },
        {
            "metric":      "Notice Period",
            "value_a":     notice_a,
            "value_b":     notice_b,
            "unit":        " days",
            "winner":      _winner(notice_a, notice_b, higher_is_better=False),
        },
        {
            "metric":      "Open to Work",
            "value_a":     "Yes" if beh_a.get("open_to_work") else "No",
            "value_b":     "Yes" if beh_b.get("open_to_work") else "No",
            "unit":        "",
            "winner":      _winner(
                1 if beh_a.get("open_to_work") else 0,
                1 if beh_b.get("open_to_work") else 0,
            ),
        },
        {
            "metric":      "Honeypot Penalty",
            "value_a":     round(sa.get("honeypot_penalty", 0), 1),
            "value_b":     round(sb.get("honeypot_penalty", 0), 1),
            "unit":        " pts",
            "winner":      _winner(
                sa.get("honeypot_penalty", 0),
                sb.get("honeypot_penalty", 0),
                higher_is_better=False,
            ),
        },
    ]

    # ── Overall recommendation ─────────────────────────────────────────────────
    wins_a = sum(1 for m in metrics if m["winner"] == "A")
    wins_b = sum(1 for m in metrics if m["winner"] == "B")
    final_a = sa.get("final_score", 0)
    final_b = sb.get("final_score", 0)

    if final_a > final_b + 3:
        recommendation = "A"
        reason = f"{result_a['name']} scores {final_a:.1f} vs {final_b:.1f} — clearer overall fit."
    elif final_b > final_a + 3:
        recommendation = "B"
        reason = f"{result_b['name']} scores {final_b:.1f} vs {final_a:.1f} — clearer overall fit."
    elif wins_a > wins_b:
        recommendation = "A"
        reason = f"{result_a['name']} wins {wins_a} vs {wins_b} individual metric comparisons."
    elif wins_b > wins_a:
        recommendation = "B"
        reason = f"{result_b['name']} wins {wins_b} vs {wins_a} individual metric comparisons."
    else:
        recommendation = "Tie"
        reason = "Both candidates are closely matched — review the full profiles."

    # Matched/missing skills per candidate vs JD
    def _skill_diff(cand_skills, jd_sk):
        jd_set   = {s.lower() for s in jd_sk}
        cand_set = {s.lower() for s in cand_skills}
        return sorted(jd_set & cand_set), sorted(jd_set - cand_set)

    matched_a, missing_a = _skill_diff(skills_a, jd_skills)
    matched_b, missing_b = _skill_diff(skills_b, jd_skills)

    return {
        "candidate_a": {
            "id":      result_a.get("candidate_id", "A"),
            "name":    result_a.get("name", "Candidate A"),
            "headline": result_a.get("headline", ""),
            "matched_skills": matched_a,
            "missing_skills": missing_a,
        },
        "candidate_b": {
            "id":      result_b.get("candidate_id", "B"),
            "name":    result_b.get("name", "Candidate B"),
            "headline": result_b.get("headline", ""),
            "matched_skills": matched_b,
            "missing_skills": missing_b,
        },
        "metrics":        metrics,
        "wins_a":         wins_a,
        "wins_b":         wins_b,
        "recommendation": recommendation,
        "reason":         reason,
    }
