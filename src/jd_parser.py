# src/jd_parser.py
# Module 1 — Intelligent Job Description Parser
# Extracts structured fields from raw JD text using regex + keyword rules.
# Enhanced with optional Kimi K3 LLM-powered parsing for richer NLU.

import re
import json
from typing import Optional

# ── Seniority keywords ─────────────────────────────────────────────────────────
_SENIORITY_MAP = {
    "intern":       ["intern", "internship", "trainee"],
    "junior":       ["junior", "jr.", "entry level", "entry-level", "fresher", "graduate"],
    "mid":          ["mid-level", "mid level", "associate", "2-4 years", "2 to 4 years"],
    "senior":       ["senior", "sr.", "lead", "5+ years", "5-9 years", "experienced"],
    "staff":        ["staff", "principal", "distinguished"],
    "manager":      ["manager", "head of", "director", "vp", "vice president", "chief"],
}

# ── Domain keywords ────────────────────────────────────────────────────────────
_DOMAIN_MAP = {
    "Search & Recommendation": [
        "search", "retrieval", "ranking", "recommendation", "reranking",
        "information retrieval", "learning to rank", "ltr", "vector search",
    ],
    "NLP / LLM": [
        "nlp", "natural language processing", "llm", "large language model",
        "rag", "chatbot", "text generation", "fine-tuning", "transformers",
    ],
    "Computer Vision": [
        "computer vision", "image recognition", "object detection", "ocr",
        "segmentation", "yolo", "cnn",
    ],
    "Data Engineering": [
        "data pipeline", "etl", "spark", "kafka", "airflow", "data warehouse",
        "databricks", "dbt", "bigquery", "snowflake",
    ],
    "MLOps / Infrastructure": [
        "mlops", "model serving", "kubeflow", "mlflow", "model deployment",
        "kubernetes", "docker", "ci/cd",
    ],
    "General ML / AI": [
        "machine learning", "deep learning", "neural network", "ai engineer",
        "data scientist", "ml engineer",
    ],
}

# ── Work mode keywords ─────────────────────────────────────────────────────────
_MODE_MAP = {
    "Remote":   ["remote", "work from home", "wfh", "fully remote", "100% remote"],
    "Hybrid":   ["hybrid", "flexible", "2 days", "3 days", "partial remote"],
    "On-site":  ["on-site", "onsite", "in-office", "in office", "office-based"],
}

# ── Preferred skill qualifiers (signals "nice to have") ───────────────────────
_PREFERRED_QUALIFIERS = [
    "preferred", "nice to have", "good to have", "plus", "bonus",
    "advantage", "desirable", "ideally", "optionally",
]

# ── Mandatory skill qualifiers ────────────────────────────────────────────────
_MANDATORY_QUALIFIERS = [
    "required", "must have", "mandatory", "essential", "necessary",
    "key requirement", "minimum requirement",
]

# ── Broad skill vocabulary (shared with resume_parser) ────────────────────────
_SKILLS = [
    "python", "java", "javascript", "typescript", "c++", "c#", "go", "rust",
    "scala", "r", "sql", "bash", "shell",
    "machine learning", "deep learning", "nlp", "natural language processing",
    "computer vision", "llm", "rag", "retrieval", "ranking", "recommendation",
    "embedding", "embeddings", "vector search", "faiss", "pinecone", "milvus",
    "bm25", "reranking", "sentence transformers", "transformers", "pytorch",
    "tensorflow", "keras", "scikit-learn", "sklearn", "pandas", "numpy",
    "hugging face", "fine-tuning", "lora", "mlops", "feature engineering",
    "a/b testing", "data analysis", "data science",
    "spark", "pyspark", "airflow", "kafka", "dbt", "snowflake", "databricks",
    "etl", "bigquery", "redshift",
    "django", "flask", "fastapi", "react", "node.js", "rest", "graphql",
    "microservices", "grpc",
    "aws", "azure", "gcp", "docker", "kubernetes", "k8s", "terraform",
    "ci/cd", "jenkins", "github actions", "serverless",
    "postgresql", "mysql", "mongodb", "redis", "elasticsearch",
    "git", "linux", "tableau", "power bi", "agile", "scrum",
]
_SKILLS_SORTED = sorted(set(_SKILLS), key=len, reverse=True)


# ── Helpers ────────────────────────────────────────────────────────────────────

def _extract_skills_from_text(text: str) -> list[str]:
    """Detect skills present in text using the shared vocabulary."""
    low = " " + re.sub(r"[^\w\s+#.\-/]", " ", text.lower()) + " "
    found, seen = [], set()
    for skill in _SKILLS_SORTED:
        pattern = r"(?<![\w])" + re.escape(skill) + r"(?![\w])"
        if re.search(pattern, low):
            if skill not in seen:
                found.append(skill)
                seen.add(skill)
    return found


def _split_into_sections(jd_text: str) -> dict[str, str]:
    """
    Naively split JD into labelled sections by common heading patterns.
    Returns a dict of {section_label: body_text}.
    """
    # Section headings pattern (e.g. "Requirements:", "Nice to Have:", etc.)
    heading_re = re.compile(
        r"^\s*(?:#{1,3}\s*)?"  # optional markdown headings
        r"([A-Z][A-Za-z &/\-]{3,50})"
        r"\s*[:：\-–—]?\s*$",
        re.MULTILINE,
    )
    sections: dict[str, str] = {"__root__": ""}
    current = "__root__"
    last_end = 0

    for m in heading_re.finditer(jd_text):
        sections[current] += jd_text[last_end: m.start()]
        current = m.group(1).strip().lower()
        sections.setdefault(current, "")
        last_end = m.end()

    sections[current] += jd_text[last_end:]
    return sections


def _extract_experience_range(text: str) -> tuple[int, int]:
    """Return (min_years, max_years). Returns (0, 0) if not found."""
    patterns = [
        r"(\d{1,2})\s*[-–to]+\s*(\d{1,2})\s*(?:\+)?\s*years?",  # 5-9 years / 5 to 9 years
        r"(\d{1,2})\s*\+\s*years?",                               # 5+ years
        r"minimum\s+(?:of\s+)?(\d{1,2})\s*years?",               # minimum 5 years
        r"at\s+least\s+(\d{1,2})\s*years?",                       # at least 5 years
        r"(\d{1,2})\s*years?\s+(?:of\s+)?(?:experience|exp)",     # 5 years experience
    ]
    low = text.lower()
    for pat in patterns:
        m = re.search(pat, low)
        if m:
            groups = [int(g) for g in m.groups() if g is not None]
            groups = [g for g in groups if 0 < g <= 30]
            if len(groups) >= 2:
                return (min(groups), max(groups))
            if len(groups) == 1:
                return (groups[0], groups[0] + 4)  # e.g. "5+ years" → (5, 9)
    return (0, 0)


def _extract_location(text: str) -> str:
    """Best-effort location extraction."""
    # Indian cities + common international
    cities = [
        "bangalore", "bengaluru", "mumbai", "delhi", "hyderabad", "noida",
        "gurugram", "gurgaon", "pune", "chennai", "kolkata", "ahmedabad",
        "new york", "san francisco", "london", "singapore", "dubai",
        "seattle", "austin", "boston", "toronto", "berlin",
    ]
    low = text.lower()
    for city in cities:
        if city in low:
            return city.title()

    # Generic "Location:" field
    m = re.search(r"location\s*[:\-]\s*([^\n,\.]+)", low)
    if m:
        return m.group(1).strip().title()

    return "Not specified"


def _extract_title(text: str) -> str:
    """Extract job title from the first few lines of the JD."""
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    for line in lines[:8]:
        # Skip lines that look like company names, dates, locations
        if (
            3 <= len(line.split()) <= 10
            and not re.search(r"\d{4}", line)
            and "@" not in line
            and "http" not in line.lower()
        ):
            return line
    return "Not specified"


def _detect_seniority(text: str) -> str:
    low = text.lower()
    for level, kws in _SENIORITY_MAP.items():
        for kw in kws:
            if kw in low:
                return level.title()
    return "Mid"  # safe default


def _detect_domain(text: str) -> str:
    low = text.lower()
    scores: dict[str, int] = {}
    for domain, kws in _DOMAIN_MAP.items():
        scores[domain] = sum(1 for kw in kws if kw in low)
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "General ML / AI"


def _detect_mode(text: str) -> str:
    low = text.lower()
    for mode, kws in _MODE_MAP.items():
        for kw in kws:
            if kw in low:
                return mode
    return "Not specified"


def _split_mandatory_preferred(jd_text: str, all_skills: list[str]) -> tuple[list[str], list[str]]:
    """
    Heuristically split detected skills into mandatory and preferred.
    Strategy:
    - Lines/sentences near "preferred"/"nice to have" → preferred
    - Everything else → mandatory
    """
    low = jd_text.lower()

    # Build a set of skills that appear near preferred-qualifier sentences
    preferred_set: set[str] = set()
    lines = low.splitlines()

    in_preferred_section = False
    for line in lines:
        # Toggle section context
        if any(q in line for q in _PREFERRED_QUALIFIERS):
            in_preferred_section = True
        if any(q in line for q in _MANDATORY_QUALIFIERS):
            in_preferred_section = False

        if in_preferred_section:
            for skill in all_skills:
                if skill in line:
                    preferred_set.add(skill)

    mandatory = [s for s in all_skills if s not in preferred_set]
    preferred = [s for s in all_skills if s in preferred_set]
    return mandatory, preferred


# ── Public API ─────────────────────────────────────────────────────────────────

def parse_jd(jd_text: str) -> dict:
    """
    Parse a raw job description into a structured profile.

    Returns:
        dict: {
            "title":             str,
            "seniority":         str,
            "experience_min":    int,
            "experience_max":    int,
            "experience_label":  str,   e.g. "5-9 years"
            "mandatory_skills":  list[str],
            "preferred_skills":  list[str],
            "all_skills":        list[str],
            "domain":            str,
            "location":          str,
            "mode":              str,
        }
    """
    if not jd_text or not jd_text.strip():
        return _empty_jd_profile()

    title         = _extract_title(jd_text)
    seniority     = _detect_seniority(jd_text)
    exp_min, exp_max = _extract_experience_range(jd_text)
    domain        = _detect_domain(jd_text)
    location      = _extract_location(jd_text)
    mode          = _detect_mode(jd_text)
    all_skills    = _extract_skills_from_text(jd_text)
    mandatory, preferred = _split_mandatory_preferred(jd_text, all_skills)

    exp_label = (
        f"{exp_min}–{exp_max} years" if exp_min and exp_max and exp_min != exp_max
        else f"{exp_min}+ years" if exp_min
        else "Not specified"
    )

    return {
        "title":            title,
        "seniority":        seniority,
        "experience_min":   exp_min,
        "experience_max":   exp_max,
        "experience_label": exp_label,
        "mandatory_skills": mandatory,
        "preferred_skills": preferred,
        "all_skills":       all_skills,
        "domain":           domain,
        "location":         location,
        "mode":             mode,
    }


def _empty_jd_profile() -> dict:
    return {
        "title": "Not specified", "seniority": "Mid",
        "experience_min": 0, "experience_max": 0, "experience_label": "Not specified",
        "mandatory_skills": [], "preferred_skills": [], "all_skills": [],
        "domain": "General ML / AI", "location": "Not specified", "mode": "Not specified",
    }


def experience_fit_score(candidate_years: float, exp_min: int, exp_max: int) -> float:
    """
    Score experience fit in [0, 1].
    - Perfectly within range → 1.0
    - At or above max → 0.9 (overqualified slight penalty)
    - Below min → proportional
    - No JD requirement → neutral 0.7
    """
    if exp_min <= 0 and exp_max <= 0:
        return min(candidate_years / 5.0, 1.0) * 0.3 + 0.7 if candidate_years else 0.7
    if candidate_years >= exp_min and candidate_years <= exp_max:
        return 1.0
    if candidate_years > exp_max:
        return 0.9
    if candidate_years < exp_min:
        return max(candidate_years / max(exp_min, 1), 0.0)
    return 0.7


# ── Kimi K3 LLM-powered JD parsing ────────────────────────────────────────────

_KIMI_JD_SYSTEM = """
You are an expert technical recruiter and job description analyst.
Your task is to extract structured information from a job description.

RETURN ONLY valid JSON — no markdown, no explanations, no prose.
The JSON must have exactly these keys:

{
  "title": "<job title>",
  "seniority": "<one of: Intern | Junior | Mid | Senior | Staff | Manager>",
  "experience_min": <integer years, 0 if not stated>,
  "experience_max": <integer years, 0 if not stated>,
  "experience_label": "<human-readable e.g. '5–9 years' or 'Not specified'>",
  "mandatory_skills": ["skill1", "skill2"],
  "preferred_skills": ["skill1", "skill2"],
  "all_skills": ["skill1", "skill2"],
  "implicit_skills": ["inferred skill1"],
  "soft_skills": ["communication", "leadership"],
  "culture_signals": ["fast-paced startup", "on-call rotation"],
  "domain": "<primary technical domain>",
  "location": "<city or 'Not specified'>",
  "mode": "<Remote | Hybrid | On-site | Not specified>",
  "summary": "<2-3 sentence holistic JD summary for recruiters>"
}

Rules:
- mandatory_skills: explicitly required, must-have
- preferred_skills: nice-to-have, bonus, preferred
- implicit_skills: inferred from context (e.g. 'manages petabyte data' → Spark, BigQuery)
- culture_signals: tone/culture hints (startup pace, work-life balance, on-call, etc.)
- soft_skills: interpersonal/communication/leadership requirements
- all_skills: union of mandatory + preferred + implicit
"""


def parse_jd_with_kimi(jd_text: str) -> dict:
    """
    Parse a job description using Kimi K3 LLM for richer, more nuanced extraction.
    Extracts implicit skills, culture signals, soft skills, and a holistic summary.

    Falls back to parse_jd() (regex) if Kimi is unavailable.

    Returns the same base schema as parse_jd(), plus extra keys:
        - implicit_skills  (list[str])
        - soft_skills      (list[str])
        - culture_signals  (list[str])
        - summary          (str)
        - parsed_by        (str: 'kimi' | 'regex')
    """
    if not jd_text or not jd_text.strip():
        result = _empty_jd_profile()
        result["parsed_by"] = "regex"
        return result

    try:
        from kimi_client import kimi_json, is_available
        if not is_available():
            raise RuntimeError("Kimi not available")

        parsed = kimi_json(
            messages=[{"role": "user", "content": jd_text.strip()}],
            system_prompt=_KIMI_JD_SYSTEM,
            temperature=0.1,
            max_tokens=1200,
        )

        if parsed and isinstance(parsed, dict) and "title" in parsed:
            # Normalise types to be safe
            parsed.setdefault("experience_min",  0)
            parsed.setdefault("experience_max",  0)
            parsed.setdefault("experience_label", "Not specified")
            parsed.setdefault("mandatory_skills", [])
            parsed.setdefault("preferred_skills", [])
            parsed.setdefault("all_skills",       [])
            parsed.setdefault("implicit_skills",  [])
            parsed.setdefault("soft_skills",      [])
            parsed.setdefault("culture_signals",  [])
            parsed.setdefault("domain",    "General ML / AI")
            parsed.setdefault("location",  "Not specified")
            parsed.setdefault("mode",      "Not specified")
            parsed.setdefault("summary",   "")
            parsed.setdefault("seniority", "Mid")
            parsed["experience_min"] = int(parsed["experience_min"] or 0)
            parsed["experience_max"] = int(parsed["experience_max"] or 0)
            parsed["parsed_by"] = "kimi"
            return parsed

    except Exception as e:
        import logging
        logging.getLogger(__name__).warning(f"Kimi JD parse failed ({e}), using regex fallback")

    # Fallback to regex parser
    result = parse_jd(jd_text)
    result["implicit_skills"]  = []
    result["soft_skills"]      = []
    result["culture_signals"]  = []
    result["summary"]          = ""
    result["parsed_by"]        = "regex"
    return result

