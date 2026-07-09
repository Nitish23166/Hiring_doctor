# src/behavioral_ranker.py
# Normalizes and scores candidate behavioral signals from redrob_signals

def behavioral_rank_score(candidate):
    """
    Compute a normalized behavioral score (0-100) based on engagement signals.
    Each signal is normalized to [0,1] and weighted.
    """
    signals = candidate.get("redrob_signals", {})

    def safe_float(val, default=0.0):
        try:
            return float(val)
        except (TypeError, ValueError):
            return default

    # --- Extract raw signals ---
    github          = safe_float(signals.get("github_activity_score", 0))   # 0–100
    response_rate   = safe_float(signals.get("recruiter_response_rate", 0)) # 0–1
    interview_rate  = safe_float(signals.get("interview_completion_rate", 0))# 0–1
    offer_rate      = safe_float(signals.get("offer_acceptance_rate", 0))    # 0–1
    saved_30d       = safe_float(signals.get("saved_by_recruiters_30d", 0)) # unbounded
    open_to_work    = 1.0 if str(signals.get("open_to_work_flag", "False")).lower() == "true" else 0.0
    profile_comp    = safe_float(signals.get("profile_completeness_score", 0)) # 0–100
    last_active     = signals.get("last_active_date", "")
    avg_resp_hours  = safe_float(signals.get("avg_response_time_hours", 9999))

    # --- Normalize ---
    github_norm     = min(github / 100.0, 1.0)
    saved_norm      = min(saved_30d / 20.0, 1.0)   # cap at 20 saves
    profile_norm    = min(profile_comp / 100.0, 1.0)
    resp_speed_norm = max(0.0, 1.0 - (avg_resp_hours / 168.0))  # 168h = 1 week → 0 score

    # --- Weighted sum → 0 to 100 ---
    score = (
        response_rate   * 25.0 +   # Actively responds to recruiters
        interview_rate  * 20.0 +   # Completes interviews (reliability signal)
        offer_rate      * 15.0 +   # Accepts offers (seriousness signal)
        open_to_work    * 15.0 +   # Actively looking
        github_norm     * 10.0 +   # Technical engagement
        profile_norm    * 5.0  +   # Profile completeness
        saved_norm      * 5.0  +   # Peer validation (other recruiters saved)
        resp_speed_norm * 5.0      # Responds quickly
    )

    return round(score, 2)


def get_behavioral_breakdown(candidate):
    """Returns individual normalized signal values for display in the UI."""
    signals = candidate.get("redrob_signals", {})

    def safe_float(val, default=0.0):
        try:
            return float(val)
        except (TypeError, ValueError):
            return default

    return {
        "github_score":          round(safe_float(signals.get("github_activity_score", 0)), 1),
        "recruiter_response":    round(safe_float(signals.get("recruiter_response_rate", 0)) * 100, 1),
        "interview_completion":  round(safe_float(signals.get("interview_completion_rate", 0)) * 100, 1),
        "offer_acceptance":      round(safe_float(signals.get("offer_acceptance_rate", 0)) * 100, 1),
        "open_to_work":          str(signals.get("open_to_work_flag", "False")).lower() == "true",
        "notice_period_days":    int(safe_float(signals.get("notice_period_days", 999))),
        "profile_completeness":  round(safe_float(signals.get("profile_completeness_score", 0)), 1),
        "saved_by_recruiters":   int(safe_float(signals.get("saved_by_recruiters_30d", 0))),
        "last_active":           signals.get("last_active_date", "N/A"),
    }
