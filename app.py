# app.py — TalentMind AI v2.0 | Intelligent Recruiter Dashboard
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import streamlit as st
import pandas as pd
import json
import time
from collections import Counter

from config import JD_PATH
from pipeline import run_pipeline
from resume_matcher import match_resumes
from jd_parser import parse_jd
from comparator import compare_candidates
from recruiter_chat import chat

# ─────────────────────────────────────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="TalentMind AI — Intelligent Recruiter",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS — v2 Premium Dark Theme
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* ── Background ──────────────────────────────────────────────────── */
.stApp { background: #080a10; color: #e2e8f0; }

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d0f16 0%, #10121a 100%);
    border-right: 1px solid #1a1e2e;
}

/* ── Metric cards ────────────────────────────────────────────────── */
.metric-card {
    background: linear-gradient(135deg, #141720 0%, #1a1f30 100%);
    border: 1px solid #252a42;
    border-radius: 14px;
    padding: 18px 22px;
    margin-bottom: 10px;
    transition: border-color 0.2s, transform 0.2s;
}
.metric-card:hover { border-color: #4f6ef7; transform: translateY(-2px); }
.metric-card h4 { margin: 0 0 6px 0; font-size: 11px; color: #6b7db5; text-transform: uppercase; letter-spacing: 1px; }
.metric-card .value { font-size: 30px; font-weight: 800; color: #e2e8f0; }
.metric-card .sub   { font-size: 11px; color: #3d4a68; margin-top: 2px; }

/* ── Candidate card ──────────────────────────────────────────────── */
.candidate-card {
    background: linear-gradient(135deg, #101320 0%, #151a2b 100%);
    border: 1px solid #1e2538;
    border-radius: 18px;
    padding: 26px;
    margin-bottom: 18px;
    transition: border-color 0.25s, box-shadow 0.25s;
}
.candidate-card:hover {
    border-color: #4f6ef7;
    box-shadow: 0 0 32px rgba(79,110,247,0.08);
}

/* ── Rank badge ──────────────────────────────────────────────────── */
.rank-badge {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 40px; height: 40px;
    border-radius: 50%;
    font-weight: 800;
    font-size: 15px;
    margin-right: 14px;
}
.rank-1 { background: linear-gradient(135deg, #f59e0b, #ef4444); color: #000; }
.rank-2 { background: linear-gradient(135deg, #94a3b8, #cbd5e1); color: #000; }
.rank-3 { background: linear-gradient(135deg, #b45309, #d97706); color: #fff; }
.rank-other { background: #141820; color: #6b7db5; border: 1px solid #252a42; }

/* ── Score pills ─────────────────────────────────────────────────── */
.score-pill {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 600;
    margin: 2px;
}
.pill-green  { background: rgba(16,185,129,0.12); color: #10b981; border: 1px solid rgba(16,185,129,0.25); }
.pill-blue   { background: rgba(79,110,247,0.12); color: #6d8ef7; border: 1px solid rgba(79,110,247,0.25); }
.pill-orange { background: rgba(249,115,22,0.12); color: #fb923c; border: 1px solid rgba(249,115,22,0.25); }
.pill-red    { background: rgba(239,68,68,0.12);  color: #f87171; border: 1px solid rgba(239,68,68,0.25); }
.pill-gray   { background: rgba(100,116,139,0.10); color: #64748b; border: 1px solid rgba(100,116,139,0.2); }
.pill-purple { background: rgba(139,92,246,0.12); color: #a78bfa; border: 1px solid rgba(139,92,246,0.25); }
.pill-cyan   { background: rgba(6,182,212,0.12);  color: #22d3ee; border: 1px solid rgba(6,182,212,0.25); }

/* ── Skill tags ──────────────────────────────────────────────────── */
.skill-tag          { display:inline-block; background:rgba(79,110,247,0.08);  color:#818cf8; border:1px solid rgba(99,102,241,0.25); border-radius:6px; padding:2px 9px; font-size:11px; margin:2px; }
.skill-tag-match    { display:inline-block; background:rgba(16,185,129,0.10);  color:#34d399; border:1px solid rgba(16,185,129,0.25); border-radius:6px; padding:2px 9px; font-size:11px; margin:2px; }
.skill-tag-missing  { display:inline-block; background:rgba(239,68,68,0.10);   color:#f87171; border:1px solid rgba(239,68,68,0.25);  border-radius:6px; padding:2px 9px; font-size:11px; margin:2px; }
.skill-tag-preferred{ display:inline-block; background:rgba(245,158,11,0.10);  color:#fbbf24; border:1px solid rgba(245,158,11,0.25); border-radius:6px; padding:2px 9px; font-size:11px; margin:2px; }

/* ── Alerts ──────────────────────────────────────────────────────── */
.honeypot-warn {
    background: rgba(239,68,68,0.06);
    border: 1px solid rgba(239,68,68,0.25);
    border-radius: 10px;
    padding: 10px 14px;
    font-size: 12px;
    color: #f87171;
    margin-top: 10px;
}
.why-not-box {
    background: rgba(100,116,139,0.06);
    border: 1px solid rgba(100,116,139,0.18);
    border-radius: 10px;
    padding: 12px 16px;
    font-size: 12px;
    color: #94a3b8;
    margin-top: 10px;
}
.why-selected-box {
    background: rgba(16,185,129,0.05);
    border: 1px solid rgba(16,185,129,0.18);
    border-radius: 10px;
    padding: 12px 16px;
    font-size: 12px;
    color: #6ee7b7;
    margin-top: 10px;
}

/* ── Section header ──────────────────────────────────────────────── */
.section-header {
    font-size: 10px;
    font-weight: 700;
    color: #4f6ef7;
    text-transform: uppercase;
    letter-spacing: 1.2px;
    margin-bottom: 8px;
    margin-top: 14px;
}

/* ── JD info chip ────────────────────────────────────────────────── */
.jd-chip {
    display: inline-block;
    background: rgba(79,110,247,0.08);
    border: 1px solid rgba(79,110,247,0.2);
    border-radius: 8px;
    padding: 4px 12px;
    font-size: 12px;
    color: #818cf8;
    margin: 3px;
}

/* ── Compare table ───────────────────────────────────────────────── */
.compare-winner-a { color: #4ade80; font-weight: 700; }
.compare-winner-b { color: #60a5fa; font-weight: 700; }
.compare-tie      { color: #94a3b8; }

/* ── Chat message ────────────────────────────────────────────────── */
.chat-box {
    background: #101320;
    border: 1px solid #1e2538;
    border-radius: 14px;
    padding: 16px 20px;
    margin-bottom: 10px;
    font-size: 13px;
    line-height: 1.6;
}

/* ── Progress bar ────────────────────────────────────────────────── */
.stProgress > div > div { background: linear-gradient(90deg, #4f6ef7, #818cf8); }

/* ── Buttons ─────────────────────────────────────────────────────── */
.stButton > button {
    background: linear-gradient(135deg, #4f6ef7, #6366f1);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 24px;
    font-weight: 600;
    font-size: 14px;
    transition: all 0.2s;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #3b5ae8, #4f46e5);
    transform: translateY(-1px);
    box-shadow: 0 6px 24px rgba(79,110,247,0.35);
}

/* ── Text area ───────────────────────────────────────────────────── */
.stTextArea textarea {
    background: #0d1018 !important;
    border: 1px solid #1e2538 !important;
    color: #e2e8f0 !important;
    border-radius: 10px !important;
    font-size: 13px !important;
}
.stTextArea textarea:focus {
    border-color: #4f6ef7 !important;
    box-shadow: 0 0 0 3px rgba(79,110,247,0.12) !important;
}

/* ── Tabs ─────────────────────────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {
    background: #0d1018;
    border-radius: 12px;
    padding: 4px;
    gap: 2px;
    border: 1px solid #1a1e2e;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 9px;
    color: #6b7db5;
    font-weight: 500;
    font-size: 13px;
    padding: 8px 20px;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #1e2538, #252d45) !important;
    color: #e2e8f0 !important;
}

/* ── Sidebar logo ────────────────────────────────────────────────── */
.logo-area {
    text-align: center;
    padding: 24px 0 28px 0;
    border-bottom: 1px solid #1a1e2e;
    margin-bottom: 28px;
}
.logo-title {
    font-size: 20px;
    font-weight: 800;
    background: linear-gradient(135deg, #4f6ef7, #a78bfa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: -0.3px;
}
.logo-sub {
    font-size: 10px;
    color: #3d4a68;
    margin-top: 4px;
    letter-spacing: 1.5px;
    text-transform: uppercase;
}
.logo-version {
    display: inline-block;
    background: rgba(79,110,247,0.12);
    border: 1px solid rgba(79,110,247,0.2);
    border-radius: 8px;
    padding: 2px 8px;
    font-size: 10px;
    color: #6d8ef7;
    margin-top: 6px;
}

hr { border-color: #141820 !important; margin: 20px 0; }
.streamlit-expanderHeader { background: #101320 !important; border-radius: 10px !important; color: #6b7db5 !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Shared Helpers
# ─────────────────────────────────────────────────────────────────────────────

def score_color(score, max_score=100):
    pct = score / max_score if max_score > 0 else 0
    if pct >= 0.70: return "pill-green"
    if pct >= 0.50: return "pill-blue"
    if pct >= 0.35: return "pill-orange"
    return "pill-red"


def render_progress(label, value, max_val=100, color="#4f6ef7"):
    pct = min(value / max_val, 1.0) if max_val > 0 else 0
    st.markdown(f"""
    <div style="margin-bottom:9px;">
      <div style="display:flex;justify-content:space-between;font-size:12px;color:#6b7db5;margin-bottom:3px;">
        <span>{label}</span><span style="color:#e2e8f0;font-weight:700;">{value:.1f}</span>
      </div>
      <div style="height:5px;background:#141820;border-radius:3px;overflow:hidden;">
        <div style="height:100%;width:{pct*100:.1f}%;background:{color};border-radius:3px;transition:width 0.4s;"></div>
      </div>
    </div>
    """, unsafe_allow_html=True)


def render_skill_heatmap(skills, mandatory, preferred):
    """Module 5 — Skill heatmap rendering."""
    mandatory_set = {s.lower() for s in mandatory}
    preferred_set = {s.lower() for s in preferred}
    parts = []
    for s in skills:
        sl = s.lower()
        if sl in mandatory_set:
            parts.append(f'<span class="skill-tag-match">✓ {s}</span>')
        elif sl in preferred_set:
            parts.append(f'<span class="skill-tag-preferred">★ {s}</span>')
        else:
            parts.append(f'<span class="skill-tag">{s}</span>')
    if parts:
        st.markdown(" ".join(parts), unsafe_allow_html=True)


def render_jd_profile_chips(jd_profile):
    """Render parsed JD fields as chips."""
    chips = []
    if jd_profile.get("title") and jd_profile["title"] != "Not specified":
        chips.append(f'<span class="jd-chip">💼 {jd_profile["title"]}</span>')
    if jd_profile.get("seniority"):
        chips.append(f'<span class="jd-chip">🎯 {jd_profile["seniority"]}</span>')
    if jd_profile.get("experience_label") and jd_profile["experience_label"] != "Not specified":
        chips.append(f'<span class="jd-chip">📅 {jd_profile["experience_label"]}</span>')
    if jd_profile.get("domain"):
        chips.append(f'<span class="jd-chip">🔬 {jd_profile["domain"]}</span>')
    if jd_profile.get("location") and jd_profile["location"] != "Not specified":
        chips.append(f'<span class="jd-chip">📍 {jd_profile["location"]}</span>')
    if jd_profile.get("mode") and jd_profile["mode"] != "Not specified":
        chips.append(f'<span class="jd-chip">🏠 {jd_profile["mode"]}</span>')
    if chips:
        st.markdown(" ".join(chips), unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# DB-ranking candidate card (v2 — Module 5, 7)
# ─────────────────────────────────────────────────────────────────────────────

def render_candidate_card(rank, result, jd_profile=None):
    jd_profile     = jd_profile or {}
    profile_scores = result["scores"]
    beh            = result["behavioral"]
    honeypot       = result["honeypot"]
    explanation    = result["explanation"]
    why_not        = result.get("why_not_selected", {})
    skills         = result["skills"][:12]
    career         = result["career_summary"]
    mandatory      = jd_profile.get("mandatory_skills", [])
    preferred      = jd_profile.get("preferred_skills", [])

    final  = profile_scores["final_score"]
    sem    = profile_scores["semantic"] * 100
    ret    = min(profile_scores["retrieval"]  / 15 * 100, 100)
    prod   = min(profile_scores["production"] / 10 * 100, 100)
    behav  = profile_scores["behavioral"]
    assess = profile_scores["assessment"]
    exp_fit = profile_scores.get("experience_fit", 0) * 100

    badge_class = {1: "rank-1", 2: "rank-2", 3: "rank-3"}.get(rank, "rank-other")

    st.markdown('<div class="candidate-card">', unsafe_allow_html=True)

    # ── Header ────────────────────────────────────────────────────────────────
    col_rank, col_info, col_score = st.columns([0.5, 5, 2])

    with col_rank:
        st.markdown(f'<div class="rank-badge {badge_class}">{rank}</div>', unsafe_allow_html=True)

    with col_info:
        open_badge = '🟢 Open' if beh.get("open_to_work") else '🔴 Passive'
        hp_badge   = ' ⚠️ <span style="color:#f87171;font-size:11px;">Flagged</span>' if honeypot.get("is_honeypot") else ""
        st.markdown(f"""
        <div>
          <span style="font-size:17px;font-weight:800;color:#e2e8f0;">{result['name']}</span>
          <span style="font-size:11px;color:#3d4a68;margin-left:10px;">{result['candidate_id']}</span>{hp_badge}
        </div>
        <div style="font-size:13px;color:#7c8db5;margin-top:3px;">{result['headline']}</div>
        <div style="font-size:12px;color:#3d4a68;margin-top:3px;">
          📍 {result['location']}, {result['country']} &nbsp;|&nbsp;
          💼 {result['experience_years']:.1f} yrs &nbsp;|&nbsp;
          ⏱ {beh['notice_period_days']}d notice &nbsp;|&nbsp;
          {open_badge}
        </div>
        """, unsafe_allow_html=True)

        # Module 5 — Skill heatmap
        st.markdown('<div style="margin-top:6px;">', unsafe_allow_html=True)
        render_skill_heatmap(skills, mandatory, preferred)
        st.markdown('</div>', unsafe_allow_html=True)

    with col_score:
        pill = score_color(final)
        verdict = "Excellent" if final >= 65 else "Strong" if final >= 50 else "Consider" if final >= 35 else "Weak"
        st.markdown(f"""
        <div style="text-align:center;padding:14px;background:#080a10;border-radius:14px;border:1px solid #1e2538;">
          <div style="font-size:10px;color:#3d4a68;text-transform:uppercase;letter-spacing:1.2px;">Match Score</div>
          <div style="font-size:38px;font-weight:900;background:linear-gradient(135deg,#4f6ef7,#a78bfa);-webkit-background-clip:text;-webkit-text-fill-color:transparent;line-height:1.1;">{final:.1f}</div>
          <div style="font-size:10px;color:#3d4a68;">out of 100</div>
          <div style="margin-top:6px;"><span class="score-pill {pill}">{verdict}</span></div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<hr style='margin:16px 0;'>", unsafe_allow_html=True)

    # ── Score breakdown + explanation ─────────────────────────────────────────
    col_left, col_right = st.columns([3, 3])

    with col_left:
        st.markdown('<div class="section-header">Score Breakdown</div>', unsafe_allow_html=True)
        render_progress("Semantic Match",   sem,     100, "#4f6ef7")
        render_progress("Experience Fit",   exp_fit, 100, "#10b981")
        render_progress("Domain Depth",     ret,     100, "#06b6d4")
        render_progress("Production Exp.",  prod,    100, "#f59e0b")
        render_progress("Behavioral Score", behav,   100, "#8b5cf6")
        render_progress("Assessments",      assess,  100, "#ec4899")

        if honeypot["penalty"] > 0:
            flags_str = " | ".join(honeypot["flags"][:2])
            st.markdown(f'<div class="honeypot-warn">⚠ Penalty: -{honeypot["penalty"]:.1f} pts — {flags_str}</div>', unsafe_allow_html=True)

    with col_right:
        st.markdown('<div class="section-header">Why This Candidate?</div>', unsafe_allow_html=True)
        st.markdown(f'<p style="font-size:13px;color:#7c8db5;margin-bottom:10px;">{explanation["summary"]}</p>', unsafe_allow_html=True)
        positives = explanation.get("positives", explanation.get("bullets", []))
        for bullet in positives[:4]:
            st.markdown(f'<p style="font-size:12px;color:#6ee7b7;margin:5px 0;">{bullet}</p>', unsafe_allow_html=True)

        # Module 3 — Why Not (below threshold)
        if final < 50 and why_not.get("reasons"):
            st.markdown('<div class="section-header" style="margin-top:12px;">Key Gaps</div>', unsafe_allow_html=True)
            for reason in why_not["reasons"][:3]:
                st.markdown(f'<p style="font-size:12px;color:#f87171;margin:4px 0;">{reason}</p>', unsafe_allow_html=True)

    # ── Expandable full profile (Module 7) ────────────────────────────────────
    with st.expander("🔍 Full Profile →"):
        tab_beh, tab_career, tab_explain = st.tabs(["📊 Behavioral", "💼 Career & Education", "🧠 Full Analysis"])

        with tab_beh:
            col_b1, col_b2 = st.columns(2)
            with col_b1:
                st.markdown('<div class="section-header">Engagement Signals</div>', unsafe_allow_html=True)
                render_progress("Recruiter Response",   beh["recruiter_response"],   100, "#10b981")
                render_progress("Interview Completion", beh["interview_completion"],  100, "#4f6ef7")
                render_progress("Offer Acceptance",     beh["offer_acceptance"],      100, "#8b5cf6")
                render_progress("GitHub Activity",      beh["github_score"],          100, "#f59e0b")
                render_progress("Profile Completeness", beh["profile_completeness"],  100, "#06b6d4")
            with col_b2:
                st.markdown('<div class="section-header">Availability</div>', unsafe_allow_html=True)
                st.markdown(f"""
                <div style="font-size:13px;color:#94a3b8;line-height:2;">
                  🕐 Notice period: <strong style="color:#e2e8f0">{beh['notice_period_days']} days</strong><br>
                  🟢 Open to work: <strong style="color:#e2e8f0">{'Yes' if beh['open_to_work'] else 'No'}</strong><br>
                  📅 Last active: <strong style="color:#e2e8f0">{beh['last_active']}</strong><br>
                  💾 Saved by <strong style="color:#e2e8f0">{beh['saved_by_recruiters']}</strong> recruiters (30d)
                </div>
                """, unsafe_allow_html=True)

        with tab_career:
            col_c1, col_c2 = st.columns(2)
            with col_c1:
                st.markdown('<div class="section-header">Career Timeline</div>', unsafe_allow_html=True)
                for j in career:
                    months = j.get("duration", 0) or 0
                    yrs = int(months) // 12
                    mo  = int(months) % 12
                    dur = f"{yrs}y {mo}m" if yrs else f"{mo}m"
                    cur = " 🟢" if j.get("current") else ""
                    st.markdown(f"""
                    <div style="margin-bottom:12px;padding:12px;background:#080a10;border-radius:10px;border-left:3px solid {'#4f6ef7' if j.get('current') else '#1e2538'};">
                      <div style="font-size:13px;font-weight:700;color:#e2e8f0;">{j['title']}{cur}</div>
                      <div style="font-size:12px;color:#6b7db5;margin-top:2px;">{j['company']} · {dur}</div>
                    </div>
                    """, unsafe_allow_html=True)
            with col_c2:
                st.markdown('<div class="section-header">Summary</div>', unsafe_allow_html=True)
                summary_text = result.get("summary", "")
                if summary_text:
                    st.markdown(f'<p style="font-size:12px;color:#6b7db5;line-height:1.7;">{summary_text[:600]}{"..." if len(summary_text) > 600 else ""}</p>', unsafe_allow_html=True)

                edu = result.get("education", [])
                if edu:
                    st.markdown('<div class="section-header">Education</div>', unsafe_allow_html=True)
                    for e in edu[:3]:
                        deg = e.get("degree", "")
                        inst = e.get("institution", "")
                        yr  = e.get("year", "")
                        if deg or inst:
                            st.markdown(f'<div style="font-size:12px;color:#94a3b8;margin-bottom:4px;">🎓 {deg} — {inst} {yr}</div>', unsafe_allow_html=True)

        with tab_explain:
            col_e1, col_e2 = st.columns(2)
            with col_e1:
                st.markdown('<div class="section-header">Why Selected ✓</div>', unsafe_allow_html=True)
                positives = explanation.get("positives", [])
                if positives:
                    for p in positives:
                        st.markdown(f'<p style="font-size:12px;color:#6ee7b7;margin:5px 0;">{p}</p>', unsafe_allow_html=True)
                else:
                    for b in explanation.get("bullets", [])[:4]:
                        st.markdown(f'<p style="font-size:12px;color:#94a3b8;margin:5px 0;">• {b}</p>', unsafe_allow_html=True)

            with col_e2:
                st.markdown('<div class="section-header">Key Gaps ✗</div>', unsafe_allow_html=True)
                why_not_reasons = why_not.get("reasons", [])
                for r in why_not_reasons[:4]:
                    st.markdown(f'<p style="font-size:12px;color:#f87171;margin:5px 0;">{r}</p>', unsafe_allow_html=True)
                missing = why_not.get("missing_skills", [])
                if missing:
                    st.markdown('<div class="section-header">Missing Skills</div>', unsafe_allow_html=True)
                    st.markdown(" ".join(f'<span class="skill-tag-missing">{s}</span>' for s in missing), unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Resume-match card (v2 — kept from v1, enhanced)
# ─────────────────────────────────────────────────────────────────────────────
_VERDICT_PILL = {
    "green":  "pill-green",
    "blue":   "pill-blue",
    "orange": "pill-orange",
    "red":    "pill-red",
}

def render_match_card(rank, r, jd_profile=None):
    jd_profile   = jd_profile or {}
    fit          = r["fit_score"]
    verdict      = r["verdict"]
    pill         = _VERDICT_PILL.get(r["verdict_color"], "pill-gray")
    scores       = r["scores"]
    matched      = r["matched_skills"]
    missing      = r["missing_skills"]
    explanation  = r["explanation"]
    preferred    = jd_profile.get("preferred_skills", [])
    mandatory    = jd_profile.get("mandatory_skills", [])

    badge_class = {1: "rank-1", 2: "rank-2", 3: "rank-3"}.get(rank, "rank-other")

    st.markdown('<div class="candidate-card">', unsafe_allow_html=True)

    col_rank, col_info, col_score = st.columns([0.5, 5, 2])

    with col_rank:
        st.markdown(f'<div class="rank-badge {badge_class}">{rank}</div>', unsafe_allow_html=True)

    with col_info:
        parse_note = "" if r["parse_ok"] else ' <span style="color:#f87171;">⚠ could not read file</span>'
        st.markdown(f"""
        <div>
          <span style="font-size:17px;font-weight:800;color:#e2e8f0;">{r['name']}</span>
          <span class="score-pill {pill}" style="margin-left:10px;">{verdict}</span>
        </div>
        <div style="font-size:12px;color:#3d4a68;margin-top:3px;">
          📄 {r['filename']}{parse_note} &nbsp;|&nbsp; 💼 ~{r['experience_years']:.0f} yrs
        </div>
        """, unsafe_allow_html=True)

    with col_score:
        st.markdown(f"""
        <div style="text-align:center;padding:14px;background:#080a10;border-radius:14px;border:1px solid #1e2538;">
          <div style="font-size:10px;color:#3d4a68;text-transform:uppercase;letter-spacing:1.2px;">Fit Score</div>
          <div style="font-size:38px;font-weight:900;background:linear-gradient(135deg,#4f6ef7,#a78bfa);-webkit-background-clip:text;-webkit-text-fill-color:transparent;line-height:1.1;">{fit:.0f}</div>
          <div style="font-size:10px;color:#3d4a68;">out of 100</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<hr style='margin:16px 0;'>", unsafe_allow_html=True)

    col_left, col_right = st.columns([3, 3])

    with col_left:
        st.markdown('<div class="section-header">Fit Breakdown</div>', unsafe_allow_html=True)
        render_progress("Semantic Alignment", scores["semantic_pct"],    100, "#4f6ef7")
        render_progress("Skill Match",        scores["skill_match_pct"], 100, "#10b981")
        render_progress("Experience Fit",     scores["experience_fit"],  100, "#8b5cf6")
        render_progress("Domain Depth",       min(scores["domain_hits"] * 10, 100), 100, "#06b6d4")

    with col_right:
        st.markdown('<div class="section-header">Assessment</div>', unsafe_allow_html=True)
        st.markdown(f'<p style="font-size:13px;color:#7c8db5;margin-bottom:10px;">{explanation["summary"]}</p>', unsafe_allow_html=True)
        for bullet in explanation["bullets"][:3]:
            st.markdown(f'<p style="font-size:12px;color:#94a3b8;margin:4px 0;">• {bullet}</p>', unsafe_allow_html=True)

    # Skill heatmap — Module 5
    if matched:
        st.markdown('<div class="section-header">✅ Matched Skills</div>', unsafe_allow_html=True)
        st.markdown(" ".join(f'<span class="skill-tag-match">{s}</span>' for s in matched), unsafe_allow_html=True)
    if missing:
        st.markdown('<div class="section-header">❌ Missing Skills</div>', unsafe_allow_html=True)
        miss_html = " ".join(f'<span class="skill-tag-missing">{s}</span>' for s in missing)
        st.markdown(miss_html, unsafe_allow_html=True)

    with st.expander("View all extracted skills →"):
        cand_skills = r.get("candidate_skills", [])
        if cand_skills:
            st.markdown(" ".join(f'<span class="skill-tag">{s}</span>' for s in cand_skills), unsafe_allow_html=True)
        else:
            st.markdown('<p style="font-size:12px;color:#3d4a68;">No recognizable skills extracted.</p>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Analytics Tab — Module 6
# ─────────────────────────────────────────────────────────────────────────────

def render_analytics(results, jd_profile=None):
    jd_profile = jd_profile or {}
    if not results:
        st.info("Run a ranking first to see analytics.")
        return

    scores = [r["scores"]["final_score"] for r in results]
    avg    = sum(scores) / len(scores)
    shortlisted = sum(1 for s in scores if s >= 65)
    consider    = sum(1 for s in scores if 35 <= s < 65)
    rejected    = sum(1 for s in scores if s < 35)
    honeypots   = sum(1 for r in results if r.get("honeypot", {}).get("is_honeypot"))
    open_n      = sum(1 for r in results if r.get("behavioral", {}).get("open_to_work"))

    # ── Summary cards ─────────────────────────────────────────────────────────
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    for col, label, val, sub in [
        (c1, "Total Ranked",    len(results),    "candidates"),
        (c2, "Shortlisted",     shortlisted,     "score ≥ 65"),
        (c3, "Worth Considering", consider,      "score 35–64"),
        (c4, "Rejected",        rejected,        "score < 35"),
        (c5, "Open to Work",    open_n,          "actively looking"),
        (c6, "Suspicious",      honeypots,       "flagged profiles"),
    ]:
        with col:
            st.markdown(f"""
            <div class="metric-card">
              <h4>{label}</h4>
              <div class="value">{val}</div>
              <div class="sub">{sub}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")

    # ── Charts row ────────────────────────────────────────────────────────────
    col_a, col_b, col_c = st.columns(3)

    with col_a:
        st.markdown("#### 🏆 Top Skills Frequency")
        all_skills = [s for r in results for s in r.get("skills", [])]
        top_skills = Counter(all_skills).most_common(10)
        if top_skills:
            df_skills = pd.DataFrame(top_skills, columns=["Skill", "Count"])
            st.bar_chart(df_skills.set_index("Skill"), color="#4f6ef7")

    with col_b:
        st.markdown("#### 📅 Experience Distribution")
        exp_buckets = {"<2 yrs": 0, "2–4 yrs": 0, "4–7 yrs": 0, "7–10 yrs": 0, "10+ yrs": 0}
        for r in results:
            e = r.get("experience_years", 0)
            if e < 2:    exp_buckets["<2 yrs"]   += 1
            elif e < 4:  exp_buckets["2–4 yrs"]  += 1
            elif e < 7:  exp_buckets["4–7 yrs"]  += 1
            elif e < 10: exp_buckets["7–10 yrs"] += 1
            else:        exp_buckets["10+ yrs"]  += 1
        df_exp = pd.DataFrame(list(exp_buckets.items()), columns=["Range", "Count"])
        st.bar_chart(df_exp.set_index("Range"), color="#10b981")

    with col_c:
        st.markdown("#### ⏱ Notice Period Distribution")
        notice_buckets = {"<15d": 0, "15–30d": 0, "30–60d": 0, "60–90d": 0, ">90d": 0}
        for r in results:
            nd = r.get("behavioral", {}).get("notice_period_days", 999)
            if nd < 15:   notice_buckets["<15d"]   += 1
            elif nd < 30: notice_buckets["15–30d"] += 1
            elif nd < 60: notice_buckets["30–60d"] += 1
            elif nd < 90: notice_buckets["60–90d"] += 1
            else:         notice_buckets[">90d"]   += 1
        df_notice = pd.DataFrame(list(notice_buckets.items()), columns=["Period", "Count"])
        st.bar_chart(df_notice.set_index("Period"), color="#8b5cf6")

    # ── Score distribution ────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("#### 📊 Score Distribution")
    buckets = {f"{i*10}–{i*10+9}": sum(1 for s in scores if i*10 <= s < i*10+10) for i in range(10)}
    df_scores = pd.DataFrame(list(buckets.items()), columns=["Range", "Count"])
    st.bar_chart(df_scores.set_index("Range"), color="#f59e0b")

    # ── JD Profile parsed fields ──────────────────────────────────────────────
    if jd_profile.get("mandatory_skills"):
        st.markdown("---")
        st.markdown("#### 🎯 JD Mandatory Skills Coverage")
        mandatory = jd_profile["mandatory_skills"]
        all_cand_skills = [s for r in results for s in r.get("skills", [])]
        freq = Counter(all_cand_skills)
        rows = [{"Skill": sk, "Candidates with skill": freq.get(sk, 0),
                 "Coverage %": f"{freq.get(sk,0)/len(results)*100:.0f}%"} for sk in mandatory]
        st.dataframe(pd.DataFrame(rows), use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# Compare Tab — Module 4
# ─────────────────────────────────────────────────────────────────────────────

def render_compare(results, jd_profile):
    if not results or len(results) < 2:
        st.info("Run a ranking with at least 2 candidates first.")
        return

    names = [f"#{i+1} — {r['name']}" for i, r in enumerate(results)]

    col1, col2 = st.columns(2)
    with col1:
        sel_a = st.selectbox("Candidate A", names, key="compare_a")
    with col2:
        sel_b = st.selectbox("Candidate B", names, index=min(1, len(names)-1), key="compare_b")

    idx_a = names.index(sel_a)
    idx_b = names.index(sel_b)

    if idx_a == idx_b:
        st.warning("Please select two different candidates to compare.")
        return

    result_a = results[idx_a]
    result_b = results[idx_b]
    comparison = compare_candidates(result_a, result_b, jd_profile)

    rec   = comparison["recommendation"]
    reason = comparison["reason"]

    # ── Recommendation banner ─────────────────────────────────────────────────
    if rec == "A":
        st.success(f"🏆 **Recommendation: {result_a['name']}** — {reason}")
    elif rec == "B":
        st.success(f"🏆 **Recommendation: {result_b['name']}** — {reason}")
    else:
        st.info(f"⚖️ **Tie** — {reason}")

    st.markdown("---")

    # ── Header ────────────────────────────────────────────────────────────────
    hdr, col_a_h, col_b_h = st.columns([2, 3, 3])
    with hdr:
        st.markdown("**Metric**")
    with col_a_h:
        st.markdown(f"**{result_a['name']}** (#{idx_a+1})")
        st.caption(result_a.get("headline", "")[:60])
    with col_b_h:
        st.markdown(f"**{result_b['name']}** (#{idx_b+1})")
        st.caption(result_b.get("headline", "")[:60])

    st.markdown("---")

    # ── Metrics table ─────────────────────────────────────────────────────────
    for m in comparison["metrics"]:
        mcol, acol, bcol = st.columns([2, 3, 3])
        winner = m["winner"]

        a_style = "compare-winner-a" if winner == "A" else ""
        b_style = "compare-winner-b" if winner == "B" else ""
        tie_note = " 🤝" if winner == "Tie" else ""

        a_val = m["value_a"]
        b_val = m["value_b"]

        with mcol:
            st.markdown(f'<span style="font-size:13px;color:#6b7db5;">{m["metric"]}</span>', unsafe_allow_html=True)
        with acol:
            icon = " 🏆" if winner == "A" else ""
            st.markdown(f'<span class="{a_style}" style="font-size:13px;">{a_val}{m["unit"]}{icon}</span>', unsafe_allow_html=True)
        with bcol:
            icon = " 🏆" if winner == "B" else ""
            st.markdown(f'<span class="{b_style}" style="font-size:13px;">{b_val}{m["unit"]}{icon}</span>', unsafe_allow_html=True)

    st.markdown("---")

    # ── Skill comparison ──────────────────────────────────────────────────────
    col_sa, col_sb = st.columns(2)
    with col_sa:
        st.markdown(f"**{result_a['name']} — Matched Skills**")
        ma = comparison["candidate_a"]["matched_skills"]
        if ma:
            st.markdown(" ".join(f'<span class="skill-tag-match">{s}</span>' for s in ma), unsafe_allow_html=True)
        missing_a = comparison["candidate_a"]["missing_skills"]
        if missing_a:
            st.markdown("**Missing:**")
            st.markdown(" ".join(f'<span class="skill-tag-missing">{s}</span>' for s in missing_a), unsafe_allow_html=True)

    with col_sb:
        st.markdown(f"**{result_b['name']} — Matched Skills**")
        mb = comparison["candidate_b"]["matched_skills"]
        if mb:
            st.markdown(" ".join(f'<span class="skill-tag-match">{s}</span>' for s in mb), unsafe_allow_html=True)
        missing_b = comparison["candidate_b"]["missing_skills"]
        if missing_b:
            st.markdown("**Missing:**")
            st.markdown(" ".join(f'<span class="skill-tag-missing">{s}</span>' for s in missing_b), unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Chat Tab — Module 8
# ─────────────────────────────────────────────────────────────────────────────

def render_chat(results, jd_profile):
    if not results:
        st.info("Run a ranking first to start chatting about candidates.")
        return

    st.markdown("""
    <div style="background:#0d1018;border:1px solid #1e2538;border-radius:14px;padding:16px 20px;margin-bottom:20px;">
      <div style="font-size:13px;color:#6b7db5;">
        💬 Ask me anything about the ranked candidates. Examples:<br>
        <span style="color:#818cf8;">Why is candidate #1 ranked first?</span> &nbsp;·&nbsp;
        <span style="color:#818cf8;">Who has Kubernetes experience?</span> &nbsp;·&nbsp;
        <span style="color:#818cf8;">Show me the top 3</span> &nbsp;·&nbsp;
        <span style="color:#818cf8;">Who is open to work?</span> &nbsp;·&nbsp;
        <span style="color:#818cf8;">help</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Display conversation history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Input
    if prompt := st.chat_input("Ask a question about the candidates..."):
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = chat(prompt, results, jd_profile)
            st.markdown(response)
        st.session_state.chat_history.append({"role": "assistant", "content": response})

    if st.session_state.chat_history:
        if st.button("🗑 Clear Chat"):
            st.session_state.chat_history = []
            st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="logo-area">
      <div class="logo-title">🧠 TalentMind AI</div>
      <div class="logo-sub">Intelligent Recruiter</div>
      <div class="logo-version">v2.0</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 🧭 Workflow")
    workflow = st.radio(
        "Workflow",
        ["📤 Match uploaded resumes", "🗄 Search candidate database"],
        label_visibility="collapsed",
    )
    upload_mode = workflow.startswith("📤")

    st.markdown("---")
    st.markdown("### 📋 Job Description")
    jd_mode = st.radio("Input method", ["Use sample JD", "Paste your own JD"], label_visibility="collapsed")

    if jd_mode == "Use sample JD":
        with open(JD_PATH, "r", encoding="utf-8") as f:
            jd_text = f.read()
        st.success("Sample JD loaded")
    else:
        jd_text = st.text_area(
            "Paste JD here",
            height=240,
            placeholder="Paste the full job description here...",
        )

    # Module 1 — Live JD parsing preview
    if jd_text and len(jd_text.strip()) >= 50:
        with st.expander("🔍 JD Parsed Fields"):
            jd_profile_preview = parse_jd(jd_text)
            for k, v in jd_profile_preview.items():
                if k in ("mandatory_skills", "preferred_skills", "all_skills"):
                    continue
                if v and v != "Not specified":
                    st.markdown(f"**{k.replace('_',' ').title()}:** {v}")
            mand = jd_profile_preview.get("mandatory_skills", [])
            if mand:
                st.markdown(f"**Mandatory Skills:** {', '.join(mand[:8])}")
            pref = jd_profile_preview.get("preferred_skills", [])
            if pref:
                st.markdown(f"**Preferred Skills:** {', '.join(pref[:6])}")

    st.markdown("---")

    # Defaults
    uploaded_resumes = None
    top_n     = 20
    min_exp   = 0
    max_notice = 999
    open_only  = False

    if upload_mode:
        st.markdown("### 📎 Candidate Resumes")
        uploaded_resumes = st.file_uploader(
            "Upload resumes",
            type=["pdf", "docx", "doc", "txt"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )
        if uploaded_resumes:
            st.caption(f"{len(uploaded_resumes)} resume(s) ready.")
        run_btn = st.button("🤖 Match Resumes to JD", use_container_width=True)
    else:
        st.markdown("### 🎛 Filters")
        top_n = st.slider("Top candidates", 5, 50, 20, step=5)
        min_exp = st.slider("Min. experience (years)", 0, 15, 0)
        max_notice = st.selectbox(
            "Max notice period",
            [999, 15, 30, 60, 90],
            format_func=lambda x: "Any" if x == 999 else f"{x} days",
        )
        open_only = st.checkbox("Open to work only", value=False)
        st.markdown("---")
        run_btn = st.button("🚀 Rank Candidates", use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# Session State Init
# ─────────────────────────────────────────────────────────────────────────────
if "results" not in st.session_state:
    st.session_state.results       = None
    st.session_state.jd_profile    = {}
    st.session_state.elapsed       = 0
if "match_results" not in st.session_state:
    st.session_state.match_results  = None
    st.session_state.match_elapsed  = 0
    st.session_state.match_jd_profile = {}
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# ─────────────────────────────────────────────────────────────────────────────
# Main Header
# ─────────────────────────────────────────────────────────────────────────────
if upload_mode:
    header_title = "Resume → JD Fit Analysis"
    header_sub   = "Upload resumes · AI scores each candidate against your JD · Fit score + verdict + matched/missing skills"
else:
    header_title = "AI Candidate Ranking"
    header_sub   = "Semantic understanding · Experience fit · Behavioral signals · Fake profile detection · Explainable AI"

st.markdown(f"""
<div style="padding: 28px 0 12px 0;">
  <h1 style="font-size:30px;font-weight:900;color:#e2e8f0;margin:0;letter-spacing:-0.5px;">
    🧠 {header_title}
  </h1>
  <p style="color:#3d4a68;margin-top:6px;font-size:14px;">{header_sub}</p>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Run button handler
# ─────────────────────────────────────────────────────────────────────────────
if run_btn:
    if not jd_text or len(jd_text.strip()) < 50:
        st.error("Please provide a job description (at least 50 characters).")
    elif upload_mode:
        if not uploaded_resumes:
            st.error("Please upload at least one resume.")
        else:
            files = [(f.getvalue(), f.name) for f in uploaded_resumes]
            with st.spinner(f"Matching {len(files)} resume(s) against the JD..."):
                t0 = time.time()
                match_out = match_resumes(jd_text, files)
                elapsed = time.time() - t0
            st.session_state.match_results   = match_out
            st.session_state.match_elapsed   = elapsed
            st.session_state.match_jd_profile = parse_jd(jd_text)
    else:
        filters = {
            "min_experience":    min_exp if min_exp > 0 else None,
            "max_notice_days":   max_notice if max_notice < 999 else None,
            "open_to_work_only": open_only,
        }
        filters = {k: v for k, v in filters.items() if v is not None and v is not False}

        with st.spinner("Analyzing candidates with TalentMind AI v2.0..."):
            t0 = time.time()
            results = run_pipeline(jd_text, top_n=top_n, filters=filters)
            elapsed = time.time() - t0

        st.session_state.results    = results
        st.session_state.elapsed    = elapsed
        st.session_state.jd_profile = parse_jd(jd_text)
        st.session_state.chat_history = []  # Reset chat on new run


# ─────────────────────────────────────────────────────────────────────────────
# Display — Upload Mode
# ─────────────────────────────────────────────────────────────────────────────
if upload_mode and st.session_state.match_results is not None:
    match_out  = st.session_state.match_results
    results    = match_out["results"]
    elapsed    = st.session_state.match_elapsed
    jd_profile = st.session_state.match_jd_profile

    # ── JD parsed fields ──────────────────────────────────────────────────────
    if jd_profile:
        render_jd_profile_chips(jd_profile)
        st.markdown("")

    # ── Summary cards ─────────────────────────────────────────────────────────
    strong = sum(1 for r in results if r["fit_score"] >= 75)
    good   = sum(1 for r in results if 60 <= r["fit_score"] < 75)
    avg    = sum(r["fit_score"] for r in results) / len(results) if results else 0

    c1, c2, c3, c4, c5 = st.columns(5)
    for col, label, val, sub in [
        (c1, "Resumes Analyzed", len(results),       "total"),
        (c2, "Strong Fits",      strong,              "score ≥ 75"),
        (c3, "Good Fits",        good,                "score 60–74"),
        (c4, "Avg Fit Score",    f"{avg:.0f}",        "out of 100"),
        (c5, "Analysis Time",    f"{elapsed:.1f}s",   ""),
    ]:
        with col:
            st.markdown(f"""
            <div class="metric-card">
              <h4>{label}</h4>
              <div class="value">{val}</div>
              <div class="sub">{sub}</div>
            </div>
            """, unsafe_allow_html=True)

    # ── JD skills ─────────────────────────────────────────────────────────────
    if match_out["jd_skills"]:
        st.markdown('<div class="section-header" style="margin-top:16px;">JD Requires These Skills</div>', unsafe_allow_html=True)
        st.markdown(" ".join(f'<span class="skill-tag">{s}</span>' for s in match_out["jd_skills"]), unsafe_allow_html=True)

    st.markdown("---")

    # ── Tabs: Results / Analytics / Export ────────────────────────────────────
    tab_res, tab_analytics, tab_export = st.tabs(["📋 Results", "📊 Analytics", "📥 Export"])

    with tab_res:
        st.markdown(f"### {len(results)} Candidate(s) — Ranked by Fit")
        for rank, result in enumerate(results, start=1):
            render_match_card(rank, result, jd_profile)

    with tab_analytics:
        # Build minimal results-like structure for analytics
        fake_results = [{
            "scores": {"final_score": r["fit_score"]},
            "skills": r.get("candidate_skills", []),
            "experience_years": r["experience_years"],
            "behavioral": {"open_to_work": False, "notice_period_days": 30},
            "honeypot": {"is_honeypot": False},
        } for r in results]
        render_analytics(fake_results, jd_profile)

    with tab_export:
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
        col_csv, col_json, _ = st.columns([2, 2, 4])
        with col_csv:
            st.download_button(
                "⬇ Export CSV",
                data=df.to_csv(index=False).encode("utf-8"),
                file_name="resume_fit_report.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with col_json:
            st.download_button(
                "⬇ Export JSON",
                data=json.dumps(results, indent=2, default=str).encode("utf-8"),
                file_name="resume_fit_report.json",
                mime="application/json",
                use_container_width=True,
            )

# ─────────────────────────────────────────────────────────────────────────────
# Display — DB Ranking Mode
# ─────────────────────────────────────────────────────────────────────────────
elif (not upload_mode) and st.session_state.results is not None:
    results    = st.session_state.results
    elapsed    = st.session_state.elapsed
    jd_profile = st.session_state.jd_profile

    # ── JD parsed fields ──────────────────────────────────────────────────────
    if jd_profile:
        render_jd_profile_chips(jd_profile)
        st.markdown("")

    # ── Summary metrics ────────────────────────────────────────────────────────
    avg_score  = sum(r["scores"]["final_score"] for r in results) / len(results) if results else 0
    open_count = sum(1 for r in results if r["behavioral"]["open_to_work"])
    honeypots  = sum(1 for r in results if r["honeypot"]["is_honeypot"])
    shortlist  = sum(1 for r in results if r["scores"]["final_score"] >= 65)

    c1, c2, c3, c4, c5 = st.columns(5)
    for col, label, val, sub in [
        (c1, "Candidates Found",    len(results),         "total"),
        (c2, "Shortlisted",         shortlist,            "score ≥ 65"),
        (c3, "Avg Match Score",     f"{avg_score:.1f}",   "out of 100"),
        (c4, "Open to Work",        open_count,           "actively looking"),
        (c5, "Analysis Time",       f"{elapsed:.1f}s",    ""),
    ]:
        with col:
            st.markdown(f"""
            <div class="metric-card">
              <h4>{label}</h4>
              <div class="value">{val}</div>
              <div class="sub">{sub}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")

    # ── Main tabs ─────────────────────────────────────────────────────────────
    tab_results, tab_compare, tab_analytics, tab_chat, tab_export = st.tabs([
        "🏆 Rankings", "⚖️ Compare", "📊 Analytics", "💬 Chat", "📥 Export"
    ])

    with tab_results:
        st.markdown(f"### Top {len(results)} Candidates")
        for rank, result in enumerate(results, start=1):
            render_candidate_card(rank, result, jd_profile)

    with tab_compare:
        render_compare(results, jd_profile)

    with tab_analytics:
        render_analytics(results, jd_profile)

    with tab_chat:
        render_chat(results, jd_profile)

    with tab_export:
        rows = []
        for r in results:
            rows.append({
                "Rank":            results.index(r) + 1,
                "ID":              r["candidate_id"],
                "Name":            r["name"],
                "Headline":        r["headline"],
                "Location":        f"{r['location']}, {r['country']}",
                "Experience (yrs)": r["experience_years"],
                "Final Score":     r["scores"]["final_score"],
                "Semantic %":      round(r["scores"]["semantic"] * 100, 1),
                "Exp Fit %":       round(r["scores"].get("experience_fit", 0) * 100, 1),
                "Behavioral":      r["scores"]["behavioral"],
                "Assessment":      r["scores"]["assessment"],
                "Production":      r["scores"]["production"],
                "Open to Work":    r["behavioral"]["open_to_work"],
                "Notice (days)":   r["behavioral"]["notice_period_days"],
                "Top Skills":      ", ".join(r["skills"][:6]),
                "Honeypot":        r["honeypot"]["is_honeypot"],
                "Honeypot Penalty": r["scores"]["honeypot_penalty"],
                "Summary":         r["explanation"]["summary"],
                "Why Selected":    " | ".join(r["explanation"].get("positives", [])[:3]),
                "Key Gaps":        " | ".join(r["why_not_selected"].get("reasons", [])[:3]),
            })
        df = pd.DataFrame(rows)

        col_csv, col_json, col_txt, _ = st.columns([2, 2, 2, 2])
        with col_csv:
            st.download_button(
                "⬇ Export CSV",
                data=df.to_csv(index=False).encode("utf-8"),
                file_name="talentmind_results.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with col_json:
            export_data = [{
                k: v for k, v in r.items()
                if k not in ("why_not_selected",)  # keep it clean
            } for r in results]
            st.download_button(
                "⬇ Export JSON",
                data=json.dumps(export_data, indent=2, default=str).encode("utf-8"),
                file_name="talentmind_results.json",
                mime="application/json",
                use_container_width=True,
            )
        with col_txt:
            # Plain-text recruiter summary
            lines = ["TalentMind AI — Recruiter Shortlist Summary", "=" * 50, ""]
            jdp = st.session_state.jd_profile
            if jdp:
                lines += [
                    f"Role: {jdp.get('title', 'N/A')}",
                    f"Domain: {jdp.get('domain', 'N/A')}",
                    f"Required Experience: {jdp.get('experience_label', 'N/A')}",
                    f"Mandatory Skills: {', '.join(jdp.get('mandatory_skills', [])[:8])}",
                    "",
                ]
            lines += [f"Total Candidates Ranked: {len(results)}", ""]
            for r in results:
                sc = r["scores"]
                lines += [
                    f"#{results.index(r)+1} {r['name']} | Score: {sc['final_score']:.1f}/100",
                    f"   {r['headline']}",
                    f"   Experience: {r['experience_years']:.0f} yrs | Notice: {r['behavioral']['notice_period_days']}d",
                    f"   Skills: {', '.join(r['skills'][:5])}",
                    f"   {r['explanation']['summary']}",
                    "",
                ]
            txt_content = "\n".join(lines)
            st.download_button(
                "⬇ Recruiter Summary (TXT)",
                data=txt_content.encode("utf-8"),
                file_name="recruiter_summary.txt",
                mime="text/plain",
                use_container_width=True,
            )

        st.markdown("---")
        st.markdown("#### Preview (Top 10 rows)")
        st.dataframe(df.head(10), use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# Empty state
# ─────────────────────────────────────────────────────────────────────────────
else:
    if upload_mode:
        st.markdown("""
        <div style="text-align:center;padding:80px 40px;color:#3d4a68;">
          <div style="font-size:64px;margin-bottom:20px;">📤</div>
          <h2 style="color:#6b7db5;font-size:20px;font-weight:700;">Match resumes to your job description</h2>
          <p style="font-size:14px;margin-top:8px;">
            1. Add your JD &nbsp;→&nbsp; 2. Upload resumes &nbsp;→&nbsp; 3. Click <strong style="color:#4f6ef7;">Match Resumes to JD</strong>
          </p>
          <div style="display:flex;justify-content:center;gap:24px;margin-top:40px;flex-wrap:wrap;">
            <div style="background:#101320;border:1px solid #1e2538;border-radius:14px;padding:22px 30px;max-width:180px;">
              <div style="font-size:28px;">📄</div>
              <div style="font-size:13px;color:#6b7db5;margin-top:8px;">PDF, DOCX & TXT resumes</div>
            </div>
            <div style="background:#101320;border:1px solid #1e2538;border-radius:14px;padding:22px 30px;max-width:180px;">
              <div style="font-size:28px;">🎯</div>
              <div style="font-size:13px;color:#6b7db5;margin-top:8px;">Fit score + verdict per candidate</div>
            </div>
            <div style="background:#101320;border:1px solid #1e2538;border-radius:14px;padding:22px 30px;max-width:180px;">
              <div style="font-size:28px;">🗺️</div>
              <div style="font-size:13px;color:#6b7db5;margin-top:8px;">Skill heatmap (matched vs missing)</div>
            </div>
            <div style="background:#101320;border:1px solid #1e2538;border-radius:14px;padding:22px 30px;max-width:180px;">
              <div style="font-size:28px;">💬</div>
              <div style="font-size:13px;color:#6b7db5;margin-top:8px;">Plain-English explanation</div>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="text-align:center;padding:80px 40px;color:#3d4a68;">
          <div style="font-size:64px;margin-bottom:20px;">🧠</div>
          <h2 style="color:#6b7db5;font-size:20px;font-weight:700;">TalentMind AI v2.0 — Ready</h2>
          <p style="font-size:14px;margin-top:8px;">
            Paste a job description in the sidebar and click <strong style="color:#4f6ef7;">Rank Candidates</strong>
          </p>
          <div style="display:flex;justify-content:center;gap:24px;margin-top:40px;flex-wrap:wrap;">
            <div style="background:#101320;border:1px solid #1e2538;border-radius:14px;padding:22px 30px;max-width:180px;">
              <div style="font-size:28px;">🔍</div>
              <div style="font-size:13px;color:#6b7db5;margin-top:8px;">Intelligent JD parsing</div>
            </div>
            <div style="background:#101320;border:1px solid #1e2538;border-radius:14px;padding:22px 30px;max-width:180px;">
              <div style="font-size:28px;">📊</div>
              <div style="font-size:13px;color:#6b7db5;margin-top:8px;">7-dimensional candidate scoring</div>
            </div>
            <div style="background:#101320;border:1px solid #1e2538;border-radius:14px;padding:22px 30px;max-width:180px;">
              <div style="font-size:28px;">⚖️</div>
              <div style="font-size:13px;color:#6b7db5;margin-top:8px;">Candidate-vs-candidate comparison</div>
            </div>
            <div style="background:#101320;border:1px solid #1e2538;border-radius:14px;padding:22px 30px;max-width:180px;">
              <div style="font-size:28px;">💬</div>
              <div style="font-size:13px;color:#6b7db5;margin-top:8px;">AI recruiter chat</div>
            </div>
            <div style="background:#101320;border:1px solid #1e2538;border-radius:14px;padding:22px 30px;max-width:180px;">
              <div style="font-size:28px;">🛡️</div>
              <div style="font-size:13px;color:#6b7db5;margin-top:8px;">Enhanced fake profile detection</div>
            </div>
            <div style="background:#101320;border:1px solid #1e2538;border-radius:14px;padding:22px 30px;max-width:180px;">
              <div style="font-size:28px;">📥</div>
              <div style="font-size:13px;color:#6b7db5;margin-top:8px;">CSV · JSON · Recruiter Summary</div>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)