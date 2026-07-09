from config import RETRIEVAL_KEYWORDS, PRODUCTION_KEYWORDS


def keyword_score(text, keywords):

    text = text.lower()

    score = 0

    for word in keywords:
        score += text.count(word.lower())

    return score


def retrieval_score(text):
    return keyword_score(text, RETRIEVAL_KEYWORDS)


def production_score(text):
    return keyword_score(text, PRODUCTION_KEYWORDS)

def behavioral_score(candidate):

    signals = candidate.get(
        "redrob_signals",
        {}
    )

    score = 0

    score += signals.get(
        "github_activity_score",
        0
    ) * 0.20

    score += signals.get(
        "recruiter_response_rate",
        0
    ) * 20

    score += signals.get(
        "interview_completion_rate",
        0
    ) * 20

    score += signals.get(
        "offer_acceptance_rate",
        0
    ) * 20

    score += signals.get(
        "saved_by_recruiters_30d",
        0
    )

    return score

def assessment_score(candidate):

    signals = candidate.get(
        "redrob_signals",
        {}
    )

    assessments = signals.get(
        "skill_assessment_scores",
        {}
    )

    if not assessments:
        return 0

    return sum(
        assessments.values()
    ) / len(assessments)