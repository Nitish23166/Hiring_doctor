# 🩺 Hiring Doctor — AI-Powered Candidate Matching & Ranking

> An intelligent AI recruiting assistant that helps recruiters find the best-fit candidates using semantic search, behavioral signals, and explainable AI — all running locally with no mandatory API key.

---

## 📋 Table of Contents

1. [What It Does](#-what-it-does)
2. [How It Works — Layer by Layer](#-how-it-works--layer-by-layer)
3. [Project Structure](#-project-structure)
4. [Installation & Setup](#-installation--setup)
5. [Running the App](#-running-the-app)
6. [Running the REST API](#-running-the-rest-api)
7. [Optional: Enable AI Explanations (Kimi K3)](#-optional-enable-ai-explanations-kimi-k3)
8. [Data & Model Files](#-data--model-files)
9. [Tech Stack](#-tech-stack)

---

## 🎯 What It Does

**Hiring Doctor** offers two different recruiting workflows in one app:

### Workflow 1 — Upload & Match Resumes
A recruiter uploads one or more resumes (PDF / DOCX / TXT) and pastes a Job Description (JD). The AI scores each resume against the JD and returns:
- ✅ A **fit score (0–100)**
- ✅ A hiring **verdict** (Shortlist / Interview / Consider / Pass)
- ✅ **Matched vs. missing JD skills**
- ✅ A **plain-English explanation** of why

### Workflow 2 — Search the Candidate Database
A recruiter pastes a JD and the system searches a built-in candidate database (~465,000 profiles) using semantic AI + behavioral signals + fake-profile detection, returning a ranked shortlist with full explanations.

Both workflows run **fully offline** using a local sentence-transformer model — no API key required.

---

## 🧱 How It Works — Layer by Layer

The system is built in **10 clearly defined layers (modules)**. Here is what each layer does:

---

### Layer 1 — Job Description (JD) Parser
**File:** `src/jd_parser.py`

The first step for both workflows. Takes a raw JD text and extracts structured information:

| What it extracts | Example |
|---|---|
| Job title | "Senior AI Engineer" |
| Seniority level | Senior / Mid / Junior |
| Experience required | 5–9 years |
| Mandatory skills | Python, PyTorch, RAG |
| Preferred / nice-to-have skills | Kubernetes, Spark |
| Domain | NLP / LLM, Search & Recommendation, etc. |
| Location | Bangalore, Remote, etc. |
| Work mode | Remote / Hybrid / On-site |

Uses **regex + keyword rules** by default. Optionally upgrades to **Kimi K3 LLM** for deeper understanding (implicit skills, culture signals, soft skills, holistic summary).

---

### Layer 2 — Resume Parser (Upload Workflow)
**File:** `src/resume_parser.py`

Reads uploaded resume files and extracts text + structured fields:
- Supports **PDF** (via pdfplumber/pypdf), **DOCX** (via python-docx), **TXT**
- Detects **skills** from a 100+ item vocabulary (languages, ML frameworks, cloud tools, etc.)
- Estimates **years of experience** from the resume text
- Converts the raw file into a standardized candidate record that the scoring engine understands

---

### Layer 3 — Semantic Ranker
**File:** `src/semantic_ranker.py`

The core AI matching engine:
- Uses `sentence-transformers/all-MiniLM-L6-v2` (~90 MB, auto-downloads on first run)
- Converts the JD into a **vector embedding**
- Compares it to each candidate's profile embedding using **cosine similarity**
- Produces a semantic match score (0–1) representing how closely the candidate's profile language matches the JD

For the database workflow, a **FAISS index** (`models/candidate_index.faiss`) enables fast similarity search across hundreds of thousands of candidates in seconds.

---

### Layer 4 — Behavioral Ranker
**File:** `src/behavioral_ranker.py`

Scores candidates based on real-world engagement signals (from the candidate database):

| Signal | What it measures |
|---|---|
| GitHub activity score | Open-source contributions |
| Recruiter response rate | How likely they are to respond |
| Interview completion rate | Do they follow through? |
| Offer acceptance rate | Do they convert? |
| Open-to-work flag | Actively job-seeking? |
| Notice period | How fast can they start? |
| Profile completeness | Is the profile trustworthy? |

Returns a **behavioral score (0–100)** used in the final ranking formula.

---

### Layer 5 — Feature Extractor
**File:** `src/feature_extractor.py`

A utility layer that parses raw candidate JSON records and extracts clean features:
- Total years of experience
- List of skill names
- Notice period (days)
- Open-to-work status
- Builds the candidate text blob used for embedding

---

### Layer 6 — Domain & Skill Scorer
**File:** `src/scorer.py`

Adds domain-specific scoring on top of the semantic match:
- **Retrieval score** — counts how many search/ranking/IR keywords appear in the profile
- **Production score** — counts how many production ML / deployment signals appear
- **Assessment score** — reads the candidate's platform test scores (if available)

---

### Layer 7 — Honeypot Detector (Fake Profile Guard)
**File:** `src/honeypot_detector.py`

Detects suspicious or fake profiles before they reach the shortlist. Checks for:

| Red flag | What it means |
|---|---|
| Too many skills (30+) | Keyword stuffing |
| Repeated keywords | Spamming skill terms |
| Impossible job timelines | Working at 5 companies simultaneously |
| Skill vs. experience mismatch | Claiming expert-level skills with 0 years |
| Inflated assessment scores | Scores that seem too perfect |
| Gibberish / filler text | Low-quality profile content |

Returns a **penalty score** that is subtracted from the final score.

---

### Layer 8 — Explainable AI Engine
**File:** `src/explanation.py`

Generates human-readable explanations so recruiters understand **why** a candidate ranked where they did. Provides two types of explanations:

**Why Selected** — For top-ranked candidates:
- "✓ Strong semantic alignment with the job description"
- "✓ Matches 5 mandatory JD skills: Python, PyTorch, RAG, FAISS, Transformers"
- "✓ Open to work with 15-day notice. Can start quickly."

**Why Not Selected** — For rejected candidates:
- "✗ Missing 3 mandatory JD skills: Kubernetes, Spark, MLflow"
- "✗ Insufficient experience: 2 yrs vs 5+ yrs required"
- "✗ Low engagement signals (22/100)"

Optionally upgraded to **Kimi K3 holistic narrative** with interview questions, risk flags, and a recruiter-quality assessment paragraph.

---

### Layer 9 — Scoring Formula & Pipeline
**File:** `src/pipeline.py`

Assembles all scores into a single **final score (0–100)** using weighted combination:

| Component | Weight | What it measures |
|---|---|---|
| Semantic Match | **35%** | JD-to-profile language similarity |
| Experience Fit | **20%** | Years of experience vs. JD requirement |
| Production Experience | **15%** | ML deployment / production signals |
| Behavioral Signals | **10%** | Engagement, response rate, availability |
| Assessments | **10%** | Platform test scores |
| Retrieval Domain | **5%** | Domain-specific IR/search expertise |
| (Honeypot penalty) | subtracted | Fake profile detection |

The pipeline runs the full chain: parse JD → embed → FAISS search → score → rank → explain.

---

### Layer 10 — Candidate Comparator & AI Chat
**Files:** `src/comparator.py`, `src/recruiter_chat.py`

**Comparator** — Side-by-side head-to-head comparison of any two candidates across all scoring dimensions (semantic, experience, production, behavioral, skills overlap), with a clear winner declared per dimension.

**Recruiter Chat** — A conversational Q&A assistant that answers natural language questions about the ranked results without needing an LLM:
- *"Why is candidate #1 ranked first?"*
- *"Show me candidates with Kubernetes experience"*
- *"Who has the shortest notice period?"*
- *"Are there any suspicious profiles?"*
- *"Compare candidate 1 and candidate 3"*

---

### UI & API Layer
**Files:** `app.py` (Streamlit), `api.py` (FastAPI)

- **`app.py`** — Full recruiter dashboard UI with both workflows, candidate cards, comparison tool, and chat interface
- **`api.py`** — REST API exposing `POST /match` and `POST /rank` endpoints for programmatic access

---

## 📁 Project Structure

```
Hiring_doctor/
│
├── app.py                        # Streamlit recruiter dashboard (UI)
├── api.py                        # FastAPI REST server
├── requirements.txt              # All Python dependencies
├── .env.example                  # Environment variable template (copy to .env)
│
├── src/                          # All core modules
│   ├── jd_parser.py              # Layer 1  — Job Description parser
│   ├── resume_parser.py          # Layer 2  — Resume file parser (PDF/DOCX/TXT)
│   ├── semantic_ranker.py        # Layer 3  — Sentence-transformer embeddings
│   ├── behavioral_ranker.py      # Layer 4  — Behavioral signals scorer
│   ├── feature_extractor.py      # Layer 5  — Candidate feature extraction
│   ├── scorer.py                 # Layer 6  — Domain & skill scorer
│   ├── honeypot_detector.py      # Layer 7  — Fake profile detection
│   ├── explanation.py            # Layer 8  — Explainable AI engine
│   ├── pipeline.py               # Layer 9  — End-to-end ranking pipeline
│   ├── comparator.py             # Layer 10 — Head-to-head candidate comparison
│   ├── recruiter_chat.py         # Layer 10 — AI recruiter chat engine
│   ├── kimi_client.py            # Kimi K3 API client (optional LLM)
│   ├── config.py                 # Paths, constants, keyword lists
│   ├── parser.py                 # Candidate JSONL loader
│   ├── candidate_filter.py       # Pre-filtering utilities
│   ├── generate_embeddings.py    # One-time: builds embeddings.npy
│   ├── build_index.py            # One-time: builds FAISS index
│   └── test_ranker.py            # Unit tests for the ranker
│
├── data/
│   └── candidates.jsonl          # Candidate database (~465 MB, not committed to git)
│
├── models/                       # Pre-built artifacts (auto-generated)
│   ├── embeddings.npy            # Candidate profile embeddings
│   ├── candidate_ids.npy         # ID mapping for FAISS results
│   └── candidate_index.faiss     # FAISS vector index for fast search
│
└── outputs/                      # Export folder for reports
```

---

## ⚙️ Installation & Setup

### Prerequisites
- Python 3.10 or higher
- ~2 GB disk space (for model + data)

### Step 1 — Create a virtual environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### Step 2 — Install dependencies

```bash
pip install -r requirements.txt
```

> 💡 The `all-MiniLM-L6-v2` sentence-transformer model (~90 MB) will download automatically on the first run.

### Step 3 — Copy the environment file (optional, for AI features)

```bash
cp .env.example .env
# Then open .env and fill in your KIMI_API_KEY if you want AI-powered explanations
```

---

## ▶️ Running the App

Start the Streamlit recruiter dashboard:

```bash
streamlit run app.py
```

Then open **http://localhost:8501** in your browser.

**Inside the app:**
1. Choose **📤 Match uploaded resumes** — upload PDFs/DOCXs and a JD to score them
2. Choose **🗄 Search candidate database** — paste a JD to rank the internal candidate DB

---

## 🔌 Running the REST API

Start the FastAPI server:

```bash
uvicorn api:app --reload --port 8000
```

- **Interactive docs:** http://localhost:8000/docs
- **`POST /match`** — Upload resumes against a JD

```bash
curl -X POST http://localhost:8000/match \
  -F "jd_text=Senior AI Engineer with Python, RAG, retrieval, embeddings..." \
  -F "resumes=@candidate1.pdf" \
  -F "resumes=@candidate2.docx"
```

- **`POST /rank`** — Rank the internal candidate database against a JD

```bash
curl -X POST http://localhost:8000/rank \
  -H "Content-Type: application/json" \
  -d '{"jd_text": "Senior ML Engineer with 5+ years Python...", "top_k": 20}'
```

---

## 🤖 Optional: Enable AI Explanations (Kimi K3)

By default, all explanations are generated by rule-based logic — **no API key needed**.

To unlock richer, LLM-powered explanations (holistic narratives, interview questions, implicit skill inference), you can enable **Kimi K3** (Moonshot AI):

1. Get a free API key at https://platform.kimi.ai
2. Copy `.env.example` to `.env`
3. Set your key:

```env
KIMI_API_KEY=your_key_here
KIMI_MODEL=kimi-k2-0711-preview
KIMI_ENABLED=true
```

**Estimated cost:** ~$0.01 per full pipeline run (~10K tokens)

If the key is missing or Kimi is unavailable, the system **automatically falls back** to rule-based explanations — nothing breaks.

---

## 🗄️ Data & Model Files

### Resume Upload Workflow
✅ Works out of the box — no extra data needed. Just upload resumes and a JD.

### Candidate Database Workflow
This workflow needs the candidate database file:

| File | Size | Status |
|---|---|---|
| `data/candidates.jsonl` | ~465 MB | ❌ Not included (too large for GitHub) |
| `models/embeddings.npy` | ~14 MB | ✅ Pre-built and included |
| `models/candidate_index.faiss` | ~14 MB | ✅ Pre-built and included |
| `models/candidate_ids.npy` | ~0.4 MB | ✅ Pre-built and included |

If you have the `candidates.jsonl` file, place it in `data/` and regenerate the indexes:

```bash
# Step 1: Build embeddings (may take a few minutes)
python src/generate_embeddings.py

# Step 2: Build FAISS index
python src/build_index.py
```

---

## 🛠️ Tech Stack

| Category | Library | Purpose |
|---|---|---|
| **UI** | Streamlit 1.36 | Recruiter dashboard |
| **API** | FastAPI + Uvicorn | REST endpoints |
| **Embeddings** | sentence-transformers 3.0 | Semantic matching |
| **Vector Search** | FAISS | Fast similarity search |
| **Resume Parsing** | pdfplumber, pypdf, python-docx | PDF/DOCX reading |
| **ML** | PyTorch, scikit-learn, numpy, pandas | Model inference & scoring |
| **LLM (optional)** | Kimi K3 (Moonshot AI) via OpenAI SDK | AI-powered explanations |
| **Fuzzy Matching** | rapidfuzz | Skill name normalization |
| **Export** | openpyxl, fpdf2 | Excel/PDF report export |
| **Config** | python-dotenv | Environment variable management |
