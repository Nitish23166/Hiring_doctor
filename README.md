# 🩺 Hiring Doctor — AI Candidate Matching

AI-powered recruiting assistant with **two workflows**:

1. **📤 Match uploaded resumes → JD** — a recruiter uploads the resumes they
   actually received (PDF / DOCX / TXT) plus a job description, and the AI scores
   how well each candidate fits: a **fit score (0–100)**, a verdict, matched vs
   missing JD skills, and a plain-English explanation.
2. **🗄 Search candidate database** — paste a JD and semantically rank a built-in
   candidate database using semantic match + behavioral signals + fake-profile
   (honeypot) detection.

Both run **fully offline** on a local sentence-transformer (`all-MiniLM-L6-v2`)
— no API key required.

---

## Setup

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

The embedding model (~90MB) downloads automatically on first run.

## Run the app (recruiter dashboard)

```bash
streamlit run app.py
```

Pick **📤 Match uploaded resumes**, add a JD, drop in resumes, click **Match**.

## Run the REST API

```bash
uvicorn api:app --reload --port 8000
```

- Interactive docs: http://localhost:8000/docs
- `POST /match` — multipart: `jd_text` (form field) + one or more `resumes` files
- `POST /rank` — rank the internal candidate DB against a JD (see note below)

Example (`/match`):

```bash
curl -X POST http://localhost:8000/match \
  -F "jd_text=Senior AI Engineer with Python, RAG, retrieval, embeddings... (>=50 chars)" \
  -F "resumes=@candidate1.pdf" \
  -F "resumes=@candidate2.docx"
```

---

## Project layout

| Path | Purpose |
|------|---------|
| `app.py` | Streamlit recruiter dashboard (both workflows) |
| `api.py` | FastAPI REST server |
| `src/resume_parser.py` | Extracts text/skills/experience from PDF/DOCX/TXT |
| `src/resume_matcher.py` | Scores uploaded resumes against a JD |
| `src/pipeline.py` | Ranks the internal candidate database against a JD |
| `src/semantic_ranker.py` | Sentence-transformer embeddings + cosine similarity |
| `src/scorer.py`, `behavioral_ranker.py`, `honeypot_detector.py`, `explanation.py` | Scoring components for DB-ranking mode |
| `models/` | Pre-built embeddings + FAISS index for the candidate DB |

## Note on the candidate dataset

The **resume-upload workflow works out of the box** — it needs nothing but the
uploaded files and a JD.

The **database-search workflow** needs `data/candidates.jsonl` (the ~465MB
challenge dataset), which is **not committed** (it exceeds GitHub's file-size
limit). Place your own `candidates.jsonl` in `data/`, then regenerate artifacts:

```bash
python src/generate_embeddings.py   # builds models/embeddings.npy + candidate_ids.npy
python src/build_index.py           # builds models/candidate_index.faiss
```
