# src/feature_extractor.py

def build_candidate_text(candidate):

    sections = []

    profile = candidate.get("profile", {})

    sections.append(profile.get("headline", ""))
    sections.append(profile.get("summary", ""))

    for skill in candidate.get("skills", []):
        sections.append(skill.get("name", ""))

    for job in candidate.get("career_history", []):
        sections.append(job.get("title", ""))
        sections.append(job.get("description", ""))

    return " ".join(sections).lower()


def extract_skill_names(candidate):

    return [
        skill["name"].lower()
        for skill in candidate.get("skills", [])
    ]


def get_total_experience(candidate):

    profile = candidate.get("profile", {})

    return profile.get(
        "years_of_experience",
        0
    )


def get_notice_period(candidate):

    signals = candidate.get(
        "redrob_signals",
        {}
    )

    return signals.get(
        "notice_period_days",
        999
    )


def open_to_work(candidate):

    signals = candidate.get(
        "redrob_signals",
        {}
    )

    return int(
        signals.get(
            "open_to_work_flag",
            False
        )
    )