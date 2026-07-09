# src/resume_parser.py
# Extracts raw text from an uploaded resume (PDF / DOCX / TXT) and parses it
# into a lightweight, structured candidate-like record that the matching engine
# can score against a job description.
#
# Unlike the internal candidates.jsonl records, an uploaded resume has NO
# behavioral signals (recruiter_response_rate, assessments, etc.). We extract
# only what a resume actually contains: text, skills, and years of experience.

import io
import os
import re

# ── Skill vocabulary ──────────────────────────────────────────────────────────
# A broad, domain-agnostic list. We detect any of these that appear in the
# resume text. The JD's own skills are ALSO matched dynamically (see matcher),
# so this list only needs to cover common technical + soft skills.
SKILL_VOCAB = [
    # Languages
    "python", "java", "javascript", "typescript", "c++", "c#", "go", "golang",
    "rust", "ruby", "php", "scala", "kotlin", "swift", "r", "matlab", "sql",
    "bash", "shell",
    # ML / AI / Data
    "machine learning", "deep learning", "nlp", "natural language processing",
    "computer vision", "llm", "llms", "large language models", "rag",
    "retrieval", "ranking", "recommendation", "recommendation systems",
    "embedding", "embeddings", "vector search", "faiss", "pinecone", "milvus",
    "bm25", "reranking", "sentence transformers", "transformers", "pytorch",
    "tensorflow", "keras", "scikit-learn", "sklearn", "pandas", "numpy",
    "hugging face", "huggingface", "fine-tuning", "lora", "gans", "diffusion",
    "speech recognition", "tts", "statistical modeling", "mlops",
    "feature engineering", "a/b testing", "data analysis", "data science",
    # Data engineering / infra
    "spark", "pyspark", "hadoop", "airflow", "kafka", "dbt", "snowflake",
    "databricks", "etl", "data pipeline", "data pipelines", "data warehouse",
    "bigquery", "redshift", "apache beam",
    # Backend / web
    "django", "flask", "fastapi", "spring", "node.js", "nodejs", "react",
    "angular", "vue", "rest", "graphql", "microservices", "grpc",
    # Cloud / DevOps
    "aws", "azure", "gcp", "google cloud", "docker", "kubernetes", "k8s",
    "terraform", "ci/cd", "jenkins", "github actions", "serverless", "lambda",
    # Databases
    "postgresql", "postgres", "mysql", "mongodb", "redis", "elasticsearch",
    "cassandra", "dynamodb",
    # Tooling / general
    "git", "linux", "tableau", "power bi", "excel", "jira", "agile", "scrum",
]

# Longer phrases first so "machine learning" is matched before "learning"-type
# substrings; sorting by length keeps skill display tidy.
_SKILL_VOCAB_SORTED = sorted(set(SKILL_VOCAB), key=len, reverse=True)

# Aliases → canonical form. Collapses singular/plural and common synonyms so a
# resume saying "LLM" and a JD saying "LLMs" count as the same skill, and the
# skill-match denominator isn't inflated by near-duplicates.
SKILL_ALIASES = {
    "embeddings": "embedding",
    "llms": "llm",
    "large language models": "llm",
    "natural language processing": "nlp",
    "recommendation systems": "recommendation",
    "sklearn": "scikit-learn",
    "nodejs": "node.js",
    "postgres": "postgresql",
    "k8s": "kubernetes",
    "golang": "go",
    "huggingface": "hugging face",
    "google cloud": "gcp",
    "pyspark": "spark",
}


def canonicalize_skill(skill):
    """Map a skill to its canonical form (see SKILL_ALIASES)."""
    return SKILL_ALIASES.get(skill.lower(), skill.lower())


# ── Text extraction ─────────────────────────────────────────────────────────
def extract_text(file_bytes, filename):
    """
    Extract plain text from an uploaded resume.

    Args:
        file_bytes (bytes): Raw file content.
        filename   (str):   Original filename (used to detect the extension).

    Returns:
        str: Extracted text (may be empty if the file is unreadable).
    """
    ext = os.path.splitext(filename or "")[1].lower()

    if ext == ".pdf":
        return _extract_pdf(file_bytes)
    if ext in (".docx", ".doc"):
        return _extract_docx(file_bytes)
    # Fallback: treat as plain text
    try:
        return file_bytes.decode("utf-8", errors="ignore")
    except Exception:
        return ""


def _extract_pdf(file_bytes):
    text = ""
    # Prefer pdfplumber (better layout handling); fall back to pypdf.
    try:
        import pdfplumber
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            text = "\n".join((page.extract_text() or "") for page in pdf.pages)
    except Exception:
        text = ""

    if text.strip():
        return text

    try:
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(file_bytes))
        text = "\n".join((page.extract_text() or "") for page in reader.pages)
    except Exception:
        text = ""

    return text


def _extract_docx(file_bytes):
    try:
        import docx
        document = docx.Document(io.BytesIO(file_bytes))
        parts = [p.text for p in document.paragraphs]
        # Also pull text out of tables (common in resumes).
        for table in document.tables:
            for row in table.rows:
                for cell in row.cells:
                    parts.append(cell.text)
        return "\n".join(parts)
    except Exception:
        return ""


# ── Field parsing ─────────────────────────────────────────────────────────────
def extract_skills(text, extra_skills=None):
    """
    Detect skills present in the resume text.

    Args:
        text         (str):  Resume text.
        extra_skills (list): Additional skill phrases (e.g. parsed from the JD)
                             to also look for.

    Returns:
        list[str]: Detected skills, lowercased, de-duplicated, order-stable.
    """
    low = " " + re.sub(r"[^\w\s+#.\-/]", " ", text.lower()) + " "
    vocab = _SKILL_VOCAB_SORTED
    if extra_skills:
        vocab = sorted(set(_SKILL_VOCAB_SORTED) | {s.lower() for s in extra_skills},
                       key=len, reverse=True)

    found = []
    seen = set()
    for skill in vocab:
        # Word-boundary-ish match to avoid matching "r" inside "react".
        pattern = r"(?<![\w])" + re.escape(skill) + r"(?![\w])"
        if re.search(pattern, low):
            canon = canonicalize_skill(skill)
            if canon not in seen:
                found.append(canon)
                seen.add(canon)
    return found


def extract_experience_years(text):
    """
    Best-effort estimate of total years of experience from resume text.

    Strategy:
        1. Look for explicit statements like "8 years of experience".
        2. Otherwise infer a span from the earliest and latest 4-digit years
           mentioned (capped so a graduation year in 2005 doesn't imply 20 yrs
           if the resume clearly starts later).

    Returns:
        float: Estimated years of experience (0 if undetermined).
    """
    if not text:
        return 0.0

    low = text.lower()

    # 1. Explicit "N years of experience"
    explicit = re.findall(
        r"(\d{1,2}(?:\.\d)?)\s*\+?\s*years?(?:\s+of)?\s+(?:experience|exp)",
        low,
    )
    if explicit:
        try:
            return max(float(x) for x in explicit)
        except ValueError:
            pass

    # 2. Infer from year ranges (e.g. "2016 - 2023", "2019 – present")
    current_year = _current_year_from_text(text)
    years = [int(y) for y in re.findall(r"\b(19[89]\d|20[0-4]\d)\b", text)]
    if years:
        earliest = min(years)
        latest = current_year if re.search(r"\b(present|current|now)\b", low) else max(years)
        span = latest - earliest
        if 0 < span <= 45:
            return float(span)

    return 0.0


def _current_year_from_text(text):
    """Derive 'current year' from the resume itself to avoid Date.now-style
    non-determinism. Falls back to the latest year seen, else 2025."""
    years = [int(y) for y in re.findall(r"\b(20[0-4]\d)\b", text or "")]
    return max(years) if years else 2025


def guess_name(text, filename):
    """
    Heuristic candidate name: first non-empty line that looks like a name,
    otherwise derive a readable label from the filename.
    """
    for line in (text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        # A name line: 1-4 words, mostly alphabetic, not an email/phone/heading.
        words = line.split()
        if (1 <= len(words) <= 4
                and "@" not in line
                and not re.search(r"\d{3,}", line)
                and sum(c.isalpha() or c.isspace() for c in line) / max(len(line), 1) > 0.8
                and line.lower() not in ("resume", "curriculum vitae", "cv")):
            return line.title() if line.isupper() or line.islower() else line
        break  # only inspect the very first content line

    base = os.path.splitext(os.path.basename(filename or "resume"))[0]
    base = re.sub(r"[_\-]+", " ", base).strip()
    return base.title() if base else "Candidate"


def parse_resume(file_bytes, filename, jd_skills=None):
    """
    Full parse of an uploaded resume into a structured record.

    Returns:
        dict: {
            "candidate_id": str,   # derived from filename
            "name": str,
            "filename": str,
            "text": str,           # full extracted text (raw)
            "skills": list[str],
            "experience_years": float,
            "parse_ok": bool,      # False if no text could be extracted
        }
    """
    text = extract_text(file_bytes, filename) or ""
    clean = re.sub(r"[ \t]+", " ", text).strip()

    skills = extract_skills(clean, extra_skills=jd_skills)
    exp = extract_experience_years(clean)
    name = guess_name(clean, filename)

    cand_id = os.path.splitext(os.path.basename(filename or "resume"))[0]
    cand_id = re.sub(r"[^\w\-]+", "_", cand_id)[:40] or "resume"

    return {
        "candidate_id": cand_id,
        "name": name,
        "filename": filename,
        "text": clean,
        "skills": skills,
        "experience_years": exp,
        "parse_ok": bool(clean.strip()),
    }
