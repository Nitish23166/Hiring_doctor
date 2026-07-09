# app.py — Hiring Doctor | AI Recruiter Dashboard
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import streamlit as st
import pandas as pd
import time

from config import JD_PATH
from pipeline import run_pipeline
from resume_matcher import match_resumes

# ─────────────────────────────────────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Hiring Doctor — AI Candidate Ranking",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* Dark background */
.stApp { background: #0d0f14; color: #e2e8f0; }

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #111318;
    border-right: 1px solid #1e2130;
}

/* Metric cards */
.metric-card {
    background: linear-gradient(135deg, #1a1d27 0%, #1e2130 100%);
    border: 1px solid #2a2f45;
    border-radius: 12px;
    padding: 16px 20px;
    margin-bottom: 10px;
}
.metric-card h4 { margin: 0 0 4px 0; font-size: 12px; color: #7c8db5; text-transform: uppercase; letter-spacing: 0.8px; }
.metric-card .value { font-size: 28px; font-weight: 700; color: #e2e8f0; }

/* Candidate card */
.candidate-card {
    background: linear-gradient(135deg, #141720 0%, #1a1e2e 100%);
    border: 1px solid #252a40;
    border-radius: 16px;
    padding: 24px;
    margin-bottom: 16px;
    transition: border-color 0.2s;
}
.candidate-card:hover { border-color: #4f6ef7; }

/* Rank badge */
.rank-badge {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 36px; height: 36px;
    border-radius: 50%;
    font-weight: 700;
    font-size: 14px;
    margin-right: 12px;
}
.rank-1 { background: linear-gradient(135deg, #f59e0b, #f97316); color: #000; }
.rank-2 { background: linear-gradient(135deg, #94a3b8, #cbd5e1); color: #000; }
.rank-3 { background: linear-gradient(135deg, #92400e, #b45309); color: #fff; }
.rank-other { background: #1e2130; color: #7c8db5; border: 1px solid #2a2f45; }

/* Score pill */
.score-pill {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 600;
    margin: 2px;
}
.pill-green  { background: rgba(16,185,129,0.15); color: #10b981; border: 1px solid rgba(16,185,129,0.3); }
.pill-blue   { background: rgba(79,110,247,0.15); color: #4f6ef7; border: 1px solid rgba(79,110,247,0.3); }
.pill-orange { background: rgba(249,115,22,0.15); color: #f97316; border: 1px solid rgba(249,115,22,0.3); }
.pill-red    { background: rgba(239,68,68,0.15);  color: #ef4444; border: 1px solid rgba(239,68,68,0.3);  }
.pill-gray   { background: rgba(124,141,181,0.10); color: #7c8db5; border: 1px solid rgba(124,141,181,0.2); }

/* Skill tag */
.skill-tag {
    display: inline-block;
    background: rgba(79,110,247,0.1);
    color: #818cf8;
    border: 1px solid rgba(99,102,241,0.3);
    border-radius: 6px;
    padding: 2px 8px;
    font-size: 11px;
    margin: 2px;
}

/* Warning */
.honeypot-warn {
    background: rgba(239,68,68,0.08);
    border: 1px solid rgba(239,68,68,0.3);
    border-radius: 8px;
    padding: 8px 12px;
    font-size: 12px;
    color: #ef4444;
    margin-top: 8px;
}

/* Section header */
.section-header {
    font-size: 11px;
    font-weight: 600;
    color: #4f6ef7;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-bottom: 6px;
    margin-top: 12px;
}

/* Progress bar override */
.stProgress > div > div { background: linear-gradient(90deg, #4f6ef7, #818cf8); }

/* Button */
.stButton > button {
    background: linear-gradient(135deg, #4f6ef7, #6366f1);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 24px;
    font-weight: 600;
    font-size: 15px;
    transition: all 0.2s;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #3b5ae8, #4f46e5);
    transform: translateY(-1px);
    box-shadow: 0 4px 20px rgba(79,110,247,0.4);
}

/* Text area */
.stTextArea textarea {
    background: #111318 !important;
    border: 1px solid #2a2f45 !important;
    color: #e2e8f0 !important;
    border-radius: 10px !important;
}
.stTextArea textarea:focus {
    border-color: #4f6ef7 !important;
    box-shadow: 0 0 0 2px rgba(79,110,247,0.15) !important;
}

/* Slider */
.stSlider { color: #4f6ef7; }

/* Divider */
hr { border-color: #1e2130 !important; margin: 24px 0; }

/* Expander */
.streamlit-expanderHeader {
    background: #141720 !important;
    border-radius: 8px !important;
    color: #94a3b8 !important;
}

/* Logo area */
.logo-area {
    text-align: center;
    padding: 20px 0 24px 0;
    border-bottom: 1px solid #1e2130;
    margin-bottom: 24px;
}
.logo-title {
    font-size: 22px;
    font-weight: 700;
    background: linear-gradient(135deg, #4f6ef7, #818cf8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.logo-sub {
    font-size: 11px;
    color: #4a5568;
    margin-top: 2px;
    letter-spacing: 0.5px;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def score_color(score, max_score=100):
    pct = score / max_score if max_score > 0 else 0
    if pct >= 0.70: return "pill-green"
    if pct >= 0.45: return "pill-blue"
    if pct >= 0.25: return "pill-orange"
    return "pill-red"

def render_progress(label, value, max_val=100, color="#4f6ef7"):
    pct = min(value / max_val, 1.0) if max_val > 0 else 0
    st.markdown(f"""
    <div style="margin-bottom:8px;">
      <div style="display:flex;justify-content:space-between;font-size:12px;color:#7c8db5;margin-bottom:3px;">
        <span>{label}</span><span style="color:#e2e8f0;font-weight:600;">{value:.1f}</span>
      </div>
      <div style="height:6px;background:#1e2130;border-radius:3px;overflow:hidden;">
        <div style="height:100%;width:{pct*100:.1f}%;background:{color};border-radius:3px;transition:width 0.4s;"></div>
      </div>
    </div>
    """, unsafe_allow_html=True)

def render_candidate_card(rank, result):
    profile_scores = result["scores"]
    beh            = result["behavioral"]
    honeypot       = result["honeypot"]
    explanation    = result["explanation"]
    skills         = result["skills"][:10]
    career         = result["career_summary"]

    final  = profile_scores["final_score"]
    sem    = profile_scores["semantic"] * 100
    ret    = min(profile_scores["retrieval"]  / 15 * 100, 100)
    prod   = min(profile_scores["production"] / 10 * 100, 100)
    behav  = result["scores"]["behavioral"]
    assess = profile_scores["assessment"]

    badge_class = {1: "rank-1", 2: "rank-2", 3: "rank-3"}.get(rank, "rank-other")

    st.markdown(f'<div class="candidate-card">', unsafe_allow_html=True)

    # — Header row —
    col_rank, col_info, col_score = st.columns([0.5, 5, 2])

    with col_rank:
        st.markdown(f'<div class="rank-badge {badge_class}">{rank}</div>', unsafe_allow_html=True)

    with col_info:
        st.markdown(f"""
        <div>
          <span style="font-size:16px;font-weight:700;color:#e2e8f0;">{result['name']}</span>
          <span style="font-size:12px;color:#7c8db5;margin-left:10px;">{result['candidate_id']}</span>
        </div>
        <div style="font-size:13px;color:#94a3b8;margin-top:2px;">{result['headline']}</div>
        <div style="font-size:12px;color:#4a5568;margin-top:2px;">
          📍 {result['location']}, {result['country']} &nbsp;|&nbsp;
          💼 {result['experience_years']:.1f} yrs &nbsp;|&nbsp;
          ⏱ {beh['notice_period_days']}d notice &nbsp;|&nbsp;
          {'🟢 Open to work' if beh['open_to_work'] else '🔴 Not actively looking'}
        </div>
        """, unsafe_allow_html=True)

        # Skills
        skill_html = " ".join([f'<span class="skill-tag">{s}</span>' for s in skills])
        st.markdown(skill_html, unsafe_allow_html=True)

    with col_score:
        pill = score_color(final)
        st.markdown(f"""
        <div style="text-align:center;padding:12px;background:#0d0f14;border-radius:12px;border:1px solid #252a40;">
          <div style="font-size:11px;color:#7c8db5;text-transform:uppercase;letter-spacing:1px;">Match Score</div>
          <div style="font-size:36px;font-weight:800;background:linear-gradient(135deg,#4f6ef7,#818cf8);-webkit-background-clip:text;-webkit-text-fill-color:transparent;">{final:.1f}</div>
          <div style="font-size:11px;color:#4a5568;">out of 100</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<hr style='margin:16px 0;'>", unsafe_allow_html=True)

    # — Score breakdown + explanation —
    col_left, col_right = st.columns([3, 3])

    with col_left:
        st.markdown('<div class="section-header">Score Breakdown</div>', unsafe_allow_html=True)
        render_progress("Semantic Match",   sem,    100, "#4f6ef7")
        render_progress("Domain Depth",     ret,    100, "#10b981")
        render_progress("Production Exp.",  prod,   100, "#f59e0b")
        render_progress("Behavioral Score", behav,  100, "#8b5cf6")
        render_progress("Assessments",      assess, 100, "#06b6d4")
        if honeypot["penalty"] > 0:
            st.markdown(f'<div class="honeypot-warn">⚠ Penalty: -{honeypot["penalty"]:.1f} pts — {" | ".join(honeypot["flags"][:2])}</div>', unsafe_allow_html=True)

    with col_right:
        st.markdown('<div class="section-header">Why This Candidate?</div>', unsafe_allow_html=True)
        st.markdown(f'<p style="font-size:13px;color:#94a3b8;margin-bottom:8px;">{explanation["summary"]}</p>', unsafe_allow_html=True)
        for bullet in explanation["bullets"][:4]:
            st.markdown(f'<p style="font-size:12px;color:#7c8db5;margin:4px 0;">• {bullet}</p>', unsafe_allow_html=True)

    # — Expandable detail —
    with st.expander("View full profile →"):
        col_a, col_b = st.columns(2)

        with col_a:
            st.markdown('<div class="section-header">Behavioral Signals</div>', unsafe_allow_html=True)
            render_progress("Recruiter Response",   beh["recruiter_response"],   100, "#10b981")
            render_progress("Interview Completion", beh["interview_completion"],  100, "#4f6ef7")
            render_progress("Offer Acceptance",     beh["offer_acceptance"],      100, "#8b5cf6")
            render_progress("GitHub Activity",      beh["github_score"],          100, "#f59e0b")
            render_progress("Profile Completeness", beh["profile_completeness"],  100, "#06b6d4")
            st.markdown(f'<p style="font-size:12px;color:#4a5568;margin-top:6px;">Last active: {beh["last_active"]} | Saved by {beh["saved_by_recruiters"]} recruiters (30d)</p>', unsafe_allow_html=True)

        with col_b:
            st.markdown('<div class="section-header">Career History</div>', unsafe_allow_html=True)
            for j in career:
                months = j.get("duration", 0) or 0
                yrs = int(months) // 12
                mo  = int(months) % 12
                dur = f"{yrs}y {mo}m" if yrs else f"{mo}m"
                cur = " 🟢 Current" if j.get("current") else ""
                st.markdown(f"""
                <div style="margin-bottom:10px;padding:10px;background:#0d0f14;border-radius:8px;border:1px solid #1e2130;">
                  <div style="font-size:13px;font-weight:600;color:#e2e8f0;">{j['title']}{cur}</div>
                  <div style="font-size:12px;color:#7c8db5;">{j['company']} · {dur}</div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown('<div class="section-header">Summary</div>', unsafe_allow_html=True)
            summary_text = result.get("summary", "")
            if summary_text:
                st.markdown(f'<p style="font-size:12px;color:#7c8db5;line-height:1.6;">{summary_text[:500]}{"..." if len(summary_text) > 500 else ""}</p>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Resume-match card (for uploaded resumes matched against a JD)
# ─────────────────────────────────────────────────────────────────────────────
_VERDICT_PILL = {
    "green":  "pill-green",
    "blue":   "pill-blue",
    "orange": "pill-orange",
    "red":    "pill-red",
}

def render_match_card(rank, r):
    fit          = r["fit_score"]
    verdict      = r["verdict"]
    pill         = _VERDICT_PILL.get(r["verdict_color"], "pill-gray")
    scores       = r["scores"]
    matched      = r["matched_skills"]
    missing      = r["missing_skills"]
    explanation  = r["explanation"]

    badge_class = {1: "rank-1", 2: "rank-2", 3: "rank-3"}.get(rank, "rank-other")

    st.markdown('<div class="candidate-card">', unsafe_allow_html=True)

    col_rank, col_info, col_score = st.columns([0.5, 5, 2])

    with col_rank:
        st.markdown(f'<div class="rank-badge {badge_class}">{rank}</div>', unsafe_allow_html=True)

    with col_info:
        parse_note = "" if r["parse_ok"] else ' <span style="color:#ef4444;">⚠ could not read file text</span>'
        st.markdown(f"""
        <div>
          <span style="font-size:16px;font-weight:700;color:#e2e8f0;">{r['name']}</span>
          <span class="score-pill {pill}" style="margin-left:10px;">{verdict}</span>
        </div>
        <div style="font-size:12px;color:#4a5568;margin-top:2px;">
          📄 {r['filename']}{parse_note} &nbsp;|&nbsp; 💼 ~{r['experience_years']:.0f} yrs experience
        </div>
        """, unsafe_allow_html=True)

    with col_score:
        st.markdown(f"""
        <div style="text-align:center;padding:12px;background:#0d0f14;border-radius:12px;border:1px solid #252a40;">
          <div style="font-size:11px;color:#7c8db5;text-transform:uppercase;letter-spacing:1px;">Fit Score</div>
          <div style="font-size:36px;font-weight:800;background:linear-gradient(135deg,#4f6ef7,#818cf8);-webkit-background-clip:text;-webkit-text-fill-color:transparent;">{fit:.0f}</div>
          <div style="font-size:11px;color:#4a5568;">out of 100</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<hr style='margin:16px 0;'>", unsafe_allow_html=True)

    col_left, col_right = st.columns([3, 3])

    with col_left:
        st.markdown('<div class="section-header">Fit Breakdown</div>', unsafe_allow_html=True)
        render_progress("Semantic Alignment", scores["semantic_pct"],   100, "#4f6ef7")
        render_progress("Skill Match",        scores["skill_match_pct"], 100, "#10b981")
        render_progress("Experience Fit",     scores["experience_fit"],  100, "#8b5cf6")
        render_progress("Domain Depth",       min(scores["domain_hits"] * 10, 100), 100, "#06b6d4")

    with col_right:
        st.markdown('<div class="section-header">Assessment</div>', unsafe_allow_html=True)
        st.markdown(f'<p style="font-size:13px;color:#94a3b8;margin-bottom:8px;">{explanation["summary"]}</p>', unsafe_allow_html=True)
        for bullet in explanation["bullets"][:4]:
            st.markdown(f'<p style="font-size:12px;color:#7c8db5;margin:4px 0;">• {bullet}</p>', unsafe_allow_html=True)

    # Matched / missing skills
    if matched:
        st.markdown('<div class="section-header">✅ Matched Skills</div>', unsafe_allow_html=True)
        st.markdown(" ".join(f'<span class="skill-tag">{s}</span>' for s in matched), unsafe_allow_html=True)
    if missing:
        st.markdown('<div class="section-header">❌ Missing (required by JD)</div>', unsafe_allow_html=True)
        miss_html = " ".join(
            f'<span class="skill-tag" style="background:rgba(239,68,68,0.1);color:#f87171;border-color:rgba(239,68,68,0.3);">{s}</span>'
            for s in missing
        )
        st.markdown(miss_html, unsafe_allow_html=True)

    with st.expander("View extracted skills from resume →"):
        cand_skills = r.get("candidate_skills", [])
        if cand_skills:
            st.markdown(" ".join(f'<span class="skill-tag">{s}</span>' for s in cand_skills), unsafe_allow_html=True)
        else:
            st.markdown('<p style="font-size:12px;color:#4a5568;">No recognizable skills extracted from this resume.</p>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="logo-area">
      <div class="logo-title">🩺 Hiring Doctor</div>
      <div class="logo-sub">AI-POWERED CANDIDATE RANKING</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 🧭 Workflow")
    workflow = st.radio(
        "Workflow",
        ["📤 Match uploaded resumes", "🗄 Search candidate database"],
        label_visibility="collapsed",
        help="Upload the resumes you received and match them to your JD, or "
             "search the built-in candidate database.",
    )
    upload_mode = workflow.startswith("📤")

    st.markdown("---")
    st.markdown("### 📋 Job Description")
    jd_mode = st.radio("Input method", ["Use sample JD", "Paste your own JD"], label_visibility="collapsed")

    if jd_mode == "Use sample JD":
        with open(JD_PATH, "r", encoding="utf-8") as f:
            jd_text = f.read()
        st.success("Sample JD loaded (Senior AI Engineer)")
    else:
        jd_text = st.text_area(
            "Paste JD here",
            height=250,
            placeholder="Paste the full job description here...",
        )

    st.markdown("---")

    # Defaults so downstream code always has these names bound.
    uploaded_resumes = None
    top_n     = 20
    min_exp   = 0
    max_notice = 999
    open_only = False

    if upload_mode:
        st.markdown("### 📎 Candidate Resumes")
        uploaded_resumes = st.file_uploader(
            "Upload resumes",
            type=["pdf", "docx", "doc", "txt"],
            accept_multiple_files=True,
            label_visibility="collapsed",
            help="Drop the resumes you received (PDF, DOCX, or TXT). "
                 "The AI matches each one against the JD above.",
        )
        if uploaded_resumes:
            st.caption(f"{len(uploaded_resumes)} resume(s) ready to match.")
        run_btn = st.button("🤖 Match Resumes to JD", use_container_width=True)
    else:
        st.markdown("### 🎛 Filters")
        top_n = st.slider("Top candidates to show", 5, 50, 20, step=5)
        min_exp = st.slider("Min. experience (years)", 0, 15, 0, step=1)
        max_notice = st.selectbox(
            "Max notice period",
            [999, 15, 30, 60, 90],
            format_func=lambda x: "Any" if x == 999 else f"{x} days",
        )
        open_only = st.checkbox("Open to work only", value=False)
        st.markdown("---")
        run_btn = st.button("🚀 Rank Candidates", use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# Main Content
# ─────────────────────────────────────────────────────────────────────────────
if upload_mode:
    header_title = "Resume → JD Fit Analysis"
    header_sub   = "Upload the resumes you received · AI matches each candidate to your JD · Fit score + verdict + matched/missing skills"
else:
    header_title = "AI Candidate Ranking"
    header_sub   = "Semantic understanding · Behavioral signals · Fake profile detection · Human-readable explanations"

st.markdown(f"""
<div style="padding: 32px 0 16px 0;">
  <h1 style="font-size:28px;font-weight:800;color:#e2e8f0;margin:0;">
    {header_title}
  </h1>
  <p style="color:#7c8db5;margin-top:6px;font-size:14px;">
    {header_sub}
  </p>
</div>
""", unsafe_allow_html=True)

if "results" not in st.session_state:
    st.session_state.results = None
    st.session_state.last_jd  = ""
if "match_results" not in st.session_state:
    st.session_state.match_results = None

if run_btn:
    if not jd_text or len(jd_text.strip()) < 50:
        st.error("Please provide a job description (at least 50 characters).")
    elif upload_mode:
        if not uploaded_resumes:
            st.error("Please upload at least one resume (PDF, DOCX, or TXT).")
        else:
            files = [(f.getvalue(), f.name) for f in uploaded_resumes]
            with st.spinner(f"Matching {len(files)} resume(s) against the JD..."):
                t0 = time.time()
                match_out = match_resumes(jd_text, files)
                elapsed = time.time() - t0
            st.session_state.match_results = match_out
            st.session_state.match_elapsed = elapsed
    else:
        filters = {
            "min_experience":   min_exp if min_exp > 0 else None,
            "max_notice_days":  max_notice if max_notice < 999 else None,
            "open_to_work_only": open_only,
        }
        filters = {k: v for k, v in filters.items() if v is not None and v is not False}

        with st.spinner("Analyzing candidates..."):
            t0 = time.time()
            results = run_pipeline(jd_text, top_n=top_n, filters=filters)
            elapsed = time.time() - t0

        st.session_state.results = results
        st.session_state.elapsed = elapsed

# ── Display: uploaded-resume matching ─────────────────────────────────────────
if upload_mode and st.session_state.match_results is not None:
    match_out = st.session_state.match_results
    results   = match_out["results"]
    elapsed   = st.session_state.get("match_elapsed", 0)

    strong = sum(1 for r in results if r["fit_score"] >= 75)
    good   = sum(1 for r in results if 60 <= r["fit_score"] < 75)
    avg    = sum(r["fit_score"] for r in results) / len(results) if results else 0

    c1, c2, c3, c4, c5 = st.columns(5)
    for col, label, val in [
        (c1, "Resumes Analyzed", len(results)),
        (c2, "Strong Fits",      strong),
        (c3, "Good Fits",        good),
        (c4, "Avg Fit Score",    f"{avg:.0f}"),
        (c5, "Analysis Time",    f"{elapsed:.1f}s"),
    ]:
        with col:
            st.markdown(f"""
            <div class="metric-card">
              <h4>{label}</h4>
              <div class="value">{val}</div>
            </div>
            """, unsafe_allow_html=True)

    # JD skills the AI is matching against
    if match_out["jd_skills"]:
        st.markdown('<div class="section-header" style="margin-top:16px;">JD Requires These Skills</div>', unsafe_allow_html=True)
        st.markdown(" ".join(f'<span class="skill-tag">{s}</span>' for s in match_out["jd_skills"]), unsafe_allow_html=True)

    st.markdown("---")

    # Export
    col_export, _ = st.columns([2, 6])
    with col_export:
        rows = [{
            "Rank":            idx + 1,
            "Name":            r["name"],
            "File":            r["filename"],
            "Fit Score":       r["fit_score"],
            "Verdict":         r["verdict"],
            "Semantic %":      r["scores"]["semantic_pct"],
            "Skill Match %":   r["scores"]["skill_match_pct"],
            "Experience (yrs)": r["experience_years"],
            "Matched Skills":  ", ".join(r["matched_skills"]),
            "Missing Skills":  ", ".join(r["missing_skills"]),
            "Assessment":      r["explanation"]["summary"],
        } for idx, r in enumerate(results)]
        df = pd.DataFrame(rows)
        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇ Export Fit Report (CSV)",
            data=csv,
            file_name="resume_fit_report.csv",
            mime="text/csv",
            use_container_width=True,
        )

    st.markdown("---")
    st.markdown(f"### {len(results)} Candidate(s) — Ranked by Fit")

    for rank, result in enumerate(results, start=1):
        render_match_card(rank, result)

# ── Display: candidate-database ranking ───────────────────────────────────────
elif (not upload_mode) and st.session_state.results is not None:
    results = st.session_state.results
    elapsed = st.session_state.get("elapsed", 0)

    # ── Summary metrics ───────────────────────────────────────────────────────
    avg_score  = sum(r["scores"]["final_score"] for r in results) / len(results) if results else 0
    open_count = sum(1 for r in results if r["behavioral"]["open_to_work"])
    honeypots  = sum(1 for r in results if r["honeypot"]["is_honeypot"])

    c1, c2, c3, c4, c5 = st.columns(5)
    for col, label, val in [
        (c1, "Candidates Found",      len(results)),
        (c2, "Avg Match Score",       f"{avg_score:.1f}"),
        (c3, "Open to Work",          open_count),
        (c4, "Suspicious Profiles",   honeypots),
        (c5, "Analysis Time",         f"{elapsed:.1f}s"),
    ]:
        with col:
            st.markdown(f"""
            <div class="metric-card">
              <h4>{label}</h4>
              <div class="value">{val}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")

    # ── Export ────────────────────────────────────────────────────────────────
    col_export, _ = st.columns([2, 6])
    with col_export:
        rows = []
        for r in results:
            rows.append({
                "Rank":           results.index(r) + 1,
                "ID":             r["candidate_id"],
                "Name":           r["name"],
                "Headline":       r["headline"],
                "Location":       f"{r['location']}, {r['country']}",
                "Experience (yrs)": r["experience_years"],
                "Final Score":    r["scores"]["final_score"],
                "Semantic":       round(r["scores"]["semantic"] * 100, 1),
                "Behavioral":     r["scores"]["behavioral"],
                "Open to Work":   r["behavioral"]["open_to_work"],
                "Notice (days)":  r["behavioral"]["notice_period_days"],
                "Top Skills":     ", ".join(r["skills"][:5]),
                "Honeypot":       r["honeypot"]["is_honeypot"],
                "Summary":        r["explanation"]["summary"],
            })
        df = pd.DataFrame(rows)
        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇ Export to CSV",
            data=csv,
            file_name="hiring_doctor_results.csv",
            mime="text/csv",
            use_container_width=True,
        )

    st.markdown("---")
    st.markdown(f"### Top {len(results)} Candidates")

    # ── Candidate cards ───────────────────────────────────────────────────────
    for rank, result in enumerate(results, start=1):
        render_candidate_card(rank, result)

else:
    # Empty state
    if upload_mode:
        st.markdown("""
        <div style="text-align:center;padding:80px 40px;color:#4a5568;">
          <div style="font-size:64px;margin-bottom:20px;">📤</div>
          <h2 style="color:#7c8db5;font-size:20px;font-weight:600;">Match resumes to your job description</h2>
          <p style="font-size:14px;margin-top:8px;">
            1. Add your JD &nbsp;→&nbsp; 2. Upload the resumes you received &nbsp;→&nbsp;
            3. Click <strong style="color:#4f6ef7;">Match Resumes to JD</strong>
          </p>
          <div style="display:flex;justify-content:center;gap:32px;margin-top:40px;flex-wrap:wrap;">
            <div style="background:#141720;border:1px solid #252a40;border-radius:12px;padding:20px 28px;max-width:180px;">
              <div style="font-size:28px;">📄</div>
              <div style="font-size:13px;color:#7c8db5;margin-top:8px;">Reads PDF, DOCX & TXT resumes</div>
            </div>
            <div style="background:#141720;border:1px solid #252a40;border-radius:12px;padding:20px 28px;max-width:180px;">
              <div style="font-size:28px;">🎯</div>
              <div style="font-size:13px;color:#7c8db5;margin-top:8px;">Fit score + verdict per candidate</div>
            </div>
            <div style="background:#141720;border:1px solid #252a40;border-radius:12px;padding:20px 28px;max-width:180px;">
              <div style="font-size:28px;">✅</div>
              <div style="font-size:13px;color:#7c8db5;margin-top:8px;">Matched vs missing JD skills</div>
            </div>
            <div style="background:#141720;border:1px solid #252a40;border-radius:12px;padding:20px 28px;max-width:180px;">
              <div style="font-size:28px;">💬</div>
              <div style="font-size:13px;color:#7c8db5;margin-top:8px;">Plain-English fit explanation</div>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="text-align:center;padding:80px 40px;color:#4a5568;">
          <div style="font-size:64px;margin-bottom:20px;">🩺</div>
          <h2 style="color:#7c8db5;font-size:20px;font-weight:600;">Ready to find your best candidates</h2>
          <p style="font-size:14px;margin-top:8px;">
            Paste a job description in the sidebar and click <strong style="color:#4f6ef7;">Rank Candidates</strong>
          </p>
          <div style="display:flex;justify-content:center;gap:32px;margin-top:40px;flex-wrap:wrap;">
            <div style="background:#141720;border:1px solid #252a40;border-radius:12px;padding:20px 28px;max-width:180px;">
              <div style="font-size:28px;">🧠</div>
              <div style="font-size:13px;color:#7c8db5;margin-top:8px;">Semantic AI matching beyond keywords</div>
            </div>
            <div style="background:#141720;border:1px solid #252a40;border-radius:12px;padding:20px 28px;max-width:180px;">
              <div style="font-size:28px;">📊</div>
              <div style="font-size:13px;color:#7c8db5;margin-top:8px;">5-dimensional candidate scoring</div>
            </div>
            <div style="background:#141720;border:1px solid #252a40;border-radius:12px;padding:20px 28px;max-width:180px;">
              <div style="font-size:28px;">🛡️</div>
              <div style="font-size:13px;color:#7c8db5;margin-top:8px;">Fake & stuffed resume detection</div>
            </div>
            <div style="background:#141720;border:1px solid #252a40;border-radius:12px;padding:20px 28px;max-width:180px;">
              <div style="font-size:28px;">💬</div>
              <div style="font-size:13px;color:#7c8db5;margin-top:8px;">Human-readable explanations for every rank</div>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)