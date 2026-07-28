# src/recruiter_chat.py
# Module 8 — AI Recruiter Chat
# Rule-based chat engine. Answers recruiter questions about ranked candidates
# using the pre-computed pipeline results. No LLM or paid API required.

import re


# ── Intent patterns ────────────────────────────────────────────────────────────

_INTENTS = [
    # Why ranked / explain
    (r"\b(why|reason|explain).{0,30}(rank|top|first|number [12345]|#[12345])", "explain_rank"),
    (r"\b(why).{0,20}(selected|chosen|recommended)", "explain_rank"),
    # Candidate info
    (r"\b(tell me about|who is|show me|what about|describe).{0,30}(candidate|#\d|\brank \d)", "candidate_info"),
    (r"\bcandidate\s+(\d+|[a-z]+)\b", "candidate_info"),
    # Skill filter
    (r"\b(who|candidates?).{0,20}(has|have|know|with|skilled in).{0,30}([\w\+#\. -]+)", "skill_filter"),
    (r"\b(find|show|list).{0,20}candidates?.{0,20}(with|who have|skilled in)", "skill_filter"),
    # Top N
    (r"\b(top|best)\s+(\d+)\b", "top_n"),
    (r"\b(top|best) candidates?\b", "top_n"),
    # Experience
    (r"\b(most|highest).{0,15}experience\b", "most_experience"),
    (r"\b(least|lowest|minimum).{0,15}experience\b", "least_experience"),
    # Availability
    (r"\b(open to work|available|looking for work|actively looking)\b", "available"),
    (r"\b(immediate|notice period|shortest notice)\b", "notice"),
    # Honeypot / suspicious
    (r"\b(fake|suspicious|honeypot|flagged|red flag)\b", "suspicious"),
    # Compare
    (r"\b(compare).{0,30}(candidate|#\d|\brank)", "compare"),
    # Analytics
    (r"\b(average|avg|mean).{0,20}score\b", "analytics"),
    (r"\b(how many|count|total) candidates?\b", "analytics"),
    # Help
    (r"\b(help|what can you|commands|options)\b", "help"),
]


def _detect_intent(text: str) -> str:
    low = text.lower()
    for pattern, intent in _INTENTS:
        if re.search(pattern, low):
            return intent
    return "unknown"


def _extract_rank_number(text: str) -> int | None:
    m = re.search(r"(?:rank|candidate|#|number)\s*(\d+)", text.lower())
    if m:
        return int(m.group(1))
    # Try ordinals
    ordinals = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
                "top": 1, "1st": 1, "2nd": 2, "3rd": 3, "4th": 4, "5th": 5}
    for word, num in ordinals.items():
        if word in text.lower():
            return num
    return None


def _extract_skill_mention(text: str) -> str:
    # Try to extract skill after "with", "have", "know", "skilled in"
    m = re.search(
        r"(?:with|have|know|skilled in|has|using|experience (?:in|with))\s+([\w\+#\. /-]{2,30})",
        text.lower()
    )
    return m.group(1).strip() if m else ""


def _format_candidate_brief(r: dict, rank: int) -> str:
    scores = r.get("scores", {})
    beh    = r.get("behavioral", {})
    return (
        f"**#{rank} — {r['name']}**\n"
        f"- 📍 {r.get('location', '')}, {r.get('country', '')}\n"
        f"- 💼 {r.get('experience_years', 0):.1f} yrs · {r.get('current_title', '')}\n"
        f"- 🏆 Final Score: **{scores.get('final_score', 0):.1f}/100**\n"
        f"- 🧠 Semantic: {scores.get('semantic', 0)*100:.1f}% · "
        f"⚙ Production: {scores.get('production', 0)} signals · "
        f"🤝 Behavioral: {scores.get('behavioral', 0):.1f}\n"
        f"- ⏱ Notice: {beh.get('notice_period_days', '?')} days · "
        f"{'🟢 Open to work' if beh.get('open_to_work') else '🔴 Not actively looking'}\n"
        f"- 🛠 Top skills: {', '.join(r.get('skills', [])[:6])}"
    )


def _explain_rank(result: dict, rank: int) -> str:
    """Generate a structured explanation for why this candidate is ranked here."""
    scores  = result.get("scores", {})
    beh     = result.get("behavioral", {})
    hp      = result.get("honeypot", {})
    exp     = result.get("explanation", {})
    name    = result.get("name", "This candidate")
    final   = scores.get("final_score", 0)

    lines = [f"## Why {name} is ranked #{rank} (Score: {final:.1f}/100)\n"]

    # Positives
    positives = []
    sem = scores.get("semantic", 0)
    if sem >= 0.65:
        positives.append(f"✅ **Strong semantic match** ({sem*100:.1f}%) — profile language closely mirrors the JD")
    elif sem >= 0.45:
        positives.append(f"✅ **Good semantic alignment** ({sem*100:.1f}%)")

    prod = scores.get("production", 0)
    if prod >= 5:
        positives.append(f"✅ **Strong production ML experience** ({prod} signals detected)")
    elif prod >= 2:
        positives.append(f"✅ **Some production/deployment experience** ({prod} signals)")

    ret = scores.get("retrieval", 0)
    if ret >= 6:
        positives.append(f"✅ **Deep domain expertise** in retrieval/search/ranking ({ret} keyword signals)")
    elif ret >= 3:
        positives.append(f"✅ **Solid domain background** ({ret} domain signals)")

    beh_sc = scores.get("behavioral", 0)
    if beh_sc >= 65:
        positives.append(f"✅ **Highly engaged candidate** — behavioral score {beh_sc:.1f}/100")
    elif beh_sc >= 40:
        positives.append(f"✅ **Moderately engaged** — behavioral score {beh_sc:.1f}/100")

    assess = scores.get("assessment", 0)
    if assess >= 70:
        positives.append(f"✅ **High assessment scores** ({assess:.0f}/100) — verified skills")

    if beh.get("open_to_work"):
        nd = beh.get("notice_period_days", 999)
        if nd <= 30:
            positives.append(f"✅ **Immediately available** — only {nd} days notice")
        else:
            positives.append(f"✅ **Open to work** — {nd} days notice")

    # Negatives
    negatives = []
    if sem < 0.40:
        negatives.append(f"⚠️ Low semantic match ({sem*100:.1f}%) — limited profile alignment with JD")
    if prod == 0:
        negatives.append("⚠️ No production ML deployment signals detected")
    if ret == 0:
        negatives.append("⚠️ No retrieval/ranking domain keywords found")
    penalty = scores.get("honeypot_penalty", 0)
    if penalty > 0:
        flags = hp.get("flags", [])
        negatives.append(f"⚠️ Profile quality penalty: -{penalty:.1f} pts ({'; '.join(flags[:2])})")

    if positives:
        lines.append("**Strengths:**")
        lines.extend(positives)
    if negatives:
        lines.append("\n**Concerns:**")
        lines.extend(negatives)

    # Explanation bullets
    bullets = exp.get("bullets", [])
    if bullets:
        lines.append("\n**Detailed analysis:**")
        for b in bullets[:4]:
            lines.append(f"• {b}")

    return "\n".join(lines)


# ── Main chat function ─────────────────────────────────────────────────────────

def chat(question: str, results: list[dict], jd_profile: dict | None = None) -> str:
    """
    Answer a recruiter question about the ranked candidates.

    Args:
        question   (str):        The recruiter's natural-language question.
        results    (list[dict]): Ranked pipeline results (from run_pipeline).
        jd_profile (dict|None):  Parsed JD profile.

    Returns:
        str: Markdown-formatted answer.
    """
    if not results:
        return "❌ No ranked candidates available yet. Please run the ranking first."

    intent = _detect_intent(question)
    q_low  = question.lower()

    # ── Explain rank ───────────────────────────────────────────────────────────
    if intent == "explain_rank":
        rank_n = _extract_rank_number(question)
        if rank_n and 1 <= rank_n <= len(results):
            return _explain_rank(results[rank_n - 1], rank_n)
        # Default to #1
        return _explain_rank(results[0], 1)

    # ── Candidate info ─────────────────────────────────────────────────────────
    if intent == "candidate_info":
        rank_n = _extract_rank_number(question)
        if rank_n and 1 <= rank_n <= len(results):
            r = results[rank_n - 1]
            return _format_candidate_brief(r, rank_n)
        return f"Please specify a rank number (e.g. 'tell me about candidate #2'). I have {len(results)} candidates."

    # ── Skill filter ───────────────────────────────────────────────────────────
    if intent == "skill_filter":
        skill = _extract_skill_mention(question)
        if not skill:
            return "Please specify a skill (e.g. 'who has Kubernetes?')"
        matches = [
            (i+1, r) for i, r in enumerate(results)
            if any(skill.lower() in s.lower() for s in r.get("skills", []))
        ]
        if not matches:
            return f"❌ No candidates in the ranked list have **{skill}** in their skills."
        lines = [f"Found **{len(matches)}** candidate(s) with **{skill}**:\n"]
        for rank_n, r in matches[:5]:
            lines.append(f"#{rank_n} — {r['name']} (Score: {r['scores'].get('final_score', 0):.1f})")
        return "\n".join(lines)

    # ── Top N ──────────────────────────────────────────────────────────────────
    if intent == "top_n":
        m = re.search(r"\b(\d+)\b", question)
        n = int(m.group(1)) if m else 3
        n = min(n, len(results), 10)
        lines = [f"### 🏆 Top {n} Candidates\n"]
        for i, r in enumerate(results[:n]):
            lines.append(_format_candidate_brief(r, i+1) + "\n---")
        return "\n".join(lines)

    # ── Most/least experience ──────────────────────────────────────────────────
    if intent == "most_experience":
        top = max(results, key=lambda r: r.get("experience_years", 0))
        rank_n = results.index(top) + 1
        return (f"**Most experienced:** #{rank_n} — {top['name']}\n"
                f"- 💼 {top.get('experience_years', 0):.1f} years of experience\n"
                f"- Current: {top.get('current_title', '')} at {top.get('current_company', '')}\n"
                f"- Final Score: {top['scores'].get('final_score', 0):.1f}/100")

    if intent == "least_experience":
        bot = min(results, key=lambda r: r.get("experience_years", 0))
        rank_n = results.index(bot) + 1
        return (f"**Least experienced:** #{rank_n} — {bot['name']}\n"
                f"- 💼 {bot.get('experience_years', 0):.1f} years of experience\n"
                f"- Final Score: {bot['scores'].get('final_score', 0):.1f}/100")

    # ── Available / open to work ───────────────────────────────────────────────
    if intent == "available":
        avail = [(i+1, r) for i, r in enumerate(results) if r.get("behavioral", {}).get("open_to_work")]
        if not avail:
            return "❌ None of the ranked candidates are currently marked as open to work."
        lines = [f"**{len(avail)} candidate(s) are open to work:**\n"]
        for rank_n, r in avail[:5]:
            nd = r.get("behavioral", {}).get("notice_period_days", "?")
            lines.append(f"#{rank_n} — {r['name']} ({nd} day notice) — Score: {r['scores'].get('final_score', 0):.1f}")
        return "\n".join(lines)

    if intent == "notice":
        sorted_r = sorted(enumerate(results), key=lambda x: x[1].get("behavioral", {}).get("notice_period_days", 999))
        lines = ["**Candidates by shortest notice period:**\n"]
        for i, r in sorted_r[:5]:
            nd = r.get("behavioral", {}).get("notice_period_days", "?")
            lines.append(f"#{i+1} — {r['name']} — {nd} days notice — Score: {r['scores'].get('final_score', 0):.1f}")
        return "\n".join(lines)

    # ── Suspicious / honeypot ──────────────────────────────────────────────────
    if intent == "suspicious":
        flagged = [(i+1, r) for i, r in enumerate(results) if r.get("honeypot", {}).get("is_honeypot")]
        if not flagged:
            return "✅ No candidates flagged as suspicious in this result set."
        lines = [f"⚠️ **{len(flagged)} suspicious profile(s) detected:**\n"]
        for rank_n, r in flagged:
            flags = r.get("honeypot", {}).get("flags", [])
            lines.append(f"#{rank_n} — {r['name']}: {'; '.join(flags[:2])}")
        return "\n".join(lines)

    # ── Analytics ─────────────────────────────────────────────────────────────
    if intent == "analytics":
        scores_list = [r["scores"].get("final_score", 0) for r in results]
        avg   = sum(scores_list) / len(scores_list)
        top_s = max(scores_list)
        short = sum(1 for r in results if r.get("behavioral", {}).get("open_to_work"))
        hp    = sum(1 for r in results if r.get("honeypot", {}).get("is_honeypot"))
        return (
            f"### 📊 Quick Analytics ({len(results)} candidates)\n"
            f"- **Average score:** {avg:.1f}/100\n"
            f"- **Top score:** {top_s:.1f}/100\n"
            f"- **Open to work:** {short} candidates\n"
            f"- **Suspicious profiles:** {hp} candidates\n"
            f"- **Strong fits (≥65):** {sum(1 for s in scores_list if s >= 65)} candidates\n"
            f"- **Below threshold (<35):** {sum(1 for s in scores_list if s < 35)} candidates"
        )

    # ── Help ──────────────────────────────────────────────────────────────────
    if intent == "help":
        return (
            "### 💬 AI Recruiter Chat — What I can answer:\n\n"
            "**Explanations**\n"
            "- *Why is candidate #1 ranked first?*\n"
            "- *Why was candidate #3 selected?*\n\n"
            "**Candidate Info**\n"
            "- *Tell me about candidate #2*\n"
            "- *Who is ranked third?*\n\n"
            "**Skill Search**\n"
            "- *Who has Kubernetes?*\n"
            "- *Show candidates with RAG experience*\n\n"
            "**Availability**\n"
            "- *Who is open to work?*\n"
            "- *Show candidates by shortest notice*\n\n"
            "**Top N / Lists**\n"
            "- *Show me the top 5 candidates*\n\n"
            "**Analytics**\n"
            "- *What is the average score?*\n"
            "- *How many candidates are there?*\n\n"
            "**Profile Quality**\n"
            "- *Are there any suspicious profiles?*\n"
            "- *Show flagged candidates*"
        )

    # ── Fallback — try Kimi K3 for intelligent open-ended answer ──────────────
    kimi_reply = chat_with_kimi(question, results, jd_profile)
    if kimi_reply:
        return kimi_reply

    return (
        f"🤔 I'm not sure how to answer that. I found **{len(results)}** ranked candidates.\n\n"
        "Try asking:\n"
        "- *Why is candidate #1 ranked first?*\n"
        "- *Who has Python experience?*\n"
        "- *Show me the top 3*\n"
        "- *Who is open to work?*\n\n"
        "Type **help** for the full list of questions I can answer."
    )


# ── Kimi K3 Recruiter Chat ─────────────────────────────────────────────────────

_KIMI_CHAT_SYSTEM = """
You are an expert AI recruiter assistant helping a hiring manager analyse shortlisted candidates.
You have access to structured data about ranked candidates and the job description.

You MUST:
- Be concise, specific, and actionable
- Reference candidates by name and rank (e.g. "#2 Candidate X")
- Use actual scores and skills from the data
- Use markdown formatting (bold, bullet lists)
- Never invent information not present in the data
- For comparisons, clearly state which candidate is better and why
- Give interview tips when asked about gaps or weaknesses
"""


def _build_context_for_kimi(results: list[dict], jd_profile: dict | None) -> str:
    """Build a compact JSON context string for Kimi from pipeline results."""
    jd_ctx = {}
    if jd_profile:
        jd_ctx = {
            "title":            jd_profile.get("title", ""),
            "seniority":        jd_profile.get("seniority", ""),
            "experience_label": jd_profile.get("experience_label", ""),
            "mandatory_skills": jd_profile.get("mandatory_skills", [])[:8],
            "preferred_skills": jd_profile.get("preferred_skills", [])[:5],
            "domain":           jd_profile.get("domain", ""),
        }

    cands = []
    for i, r in enumerate(results[:15], 1):  # top 15 to stay within token budget
        sc = r.get("scores", {})
        bh = r.get("behavioral", {})
        cands.append({
            "rank":             i,
            "name":             r.get("name", ""),
            "headline":         r.get("headline", ""),
            "experience_years": r.get("experience_years", 0),
            "location":         r.get("location", ""),
            "skills":           r.get("skills", [])[:10],
            "final_score":      sc.get("final_score", 0),
            "semantic_pct":     round(sc.get("semantic", 0) * 100, 1),
            "production":       sc.get("production", 0),
            "behavioral":       sc.get("behavioral", 0),
            "assessment":       sc.get("assessment", 0),
            "experience_fit":   round(sc.get("experience_fit", 0) * 100, 1),
            "honeypot_penalty": sc.get("honeypot_penalty", 0),
            "open_to_work":     bh.get("open_to_work", False),
            "notice_days":      bh.get("notice_period_days", "?"),
            "current_title":    r.get("current_title", ""),
            "current_company":  r.get("current_company", ""),
        })

    return json.dumps(
        {"job_description": jd_ctx, "ranked_candidates": cands},
        ensure_ascii=False, indent=2,
    )


def chat_with_kimi(
    question: str,
    results: list[dict],
    jd_profile: dict | None = None,
    history: list[dict] | None = None,
) -> str | None:
    """
    Answer a recruiter question using Kimi K3 with full candidate context.

    Args:
        question   : The recruiter's question
        results    : Ranked pipeline results
        jd_profile : Parsed JD profile
        history    : Optional prior conversation turns for multi-turn memory

    Returns:
        str: Markdown-formatted answer from Kimi, or None if unavailable.
    """
    try:
        from kimi_client import kimi_chat, is_available
        if not is_available() or not results:
            return None
    except ImportError:
        return None

    context_str = _build_context_for_kimi(results, jd_profile)
    full_system = (
        _KIMI_CHAT_SYSTEM
        + "\n\n---\n**Candidate Data (JSON):**\n"
        + context_str
    )

    messages = list(history or [])
    messages.append({"role": "user", "content": question})

    return kimi_chat(
        messages=messages,
        system_prompt=full_system,
        temperature=0.45,
        max_tokens=1200,
        timeout=25.0,
    )
