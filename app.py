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
from jd_parser import parse_jd, parse_jd_with_kimi
from comparator import compare_candidates
from recruiter_chat import chat, chat_with_kimi
from kimi_client import kimi_status as _kimi_status

# OpenRouter / LLM status — evaluated once at startup
_KIMI = _kimi_status()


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
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:ital,wght@0,300;0,400;0,500;0,600;0,700;0,800;1,400&display=swap');

html, body, [class*="css"] { font-family: 'Plus Jakarta Sans', sans-serif; }

/* ── Background ──────────────────────────────────────────────────────────── */
.stApp {
    background: radial-gradient(ellipse at 15% 5%,  rgba(79,110,247,0.05) 0%, transparent 50%),
                radial-gradient(ellipse at 85% 95%, rgba(139,92,246,0.04) 0%, transparent 50%),
                #07090f;
    color: #e2e8f0;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #090b13 0%, #0b0e1a 100%);
    border-right: 1px solid rgba(79,110,247,0.08);
}

/* ── Metric cards ────────────────────────────────────────────────────────── */
.metric-card {
    background: linear-gradient(135deg, rgba(18,21,32,0.95) 0%, rgba(22,27,44,0.95) 100%);
    border: 1px solid rgba(255,255,255,0.04);
    border-top: 2px solid #4f6ef7;
    border-radius: 16px;
    padding: 20px 18px;
    margin-bottom: 10px;
    transition: border-color 0.25s, transform 0.25s, box-shadow 0.25s;
    position: relative;
    overflow: hidden;
}
.metric-card:hover {
    border-color: rgba(79,110,247,0.25);
    transform: translateY(-3px);
    box-shadow: 0 16px 48px rgba(0,0,0,0.5), 0 0 0 1px rgba(79,110,247,0.08);
}
.metric-card.green  { border-top-color: #10b981; }
.metric-card.cyan   { border-top-color: #22d3ee; }
.metric-card.red    { border-top-color: #f87171; }
.metric-card.purple { border-top-color: #a78bfa; }
.metric-card.amber  { border-top-color: #fbbf24; }
.metric-card h4 { margin: 0 0 8px 0; font-size: 10px; color: #3a4a6b; text-transform: uppercase; letter-spacing: 1.2px; font-weight: 700; }
.metric-card .value { font-size: 30px; font-weight: 800; color: #fff; line-height: 1; }
.metric-card .sub   { font-size: 11px; color: #25304a; margin-top: 5px; font-weight: 500; }

/* ── Hero header ─────────────────────────────────────────────────────────── */
.hero-header {
    padding: 28px 32px 22px 32px;
    background: linear-gradient(135deg, rgba(79,110,247,0.07) 0%, rgba(139,92,246,0.04) 50%, transparent 100%);
    border: 1px solid rgba(79,110,247,0.1);
    border-radius: 20px;
    margin-bottom: 24px;
    position: relative;
    overflow: hidden;
}
.hero-header::before {
    content: '';
    position: absolute;
    top: -80px; left: -60px;
    width: 350px; height: 350px;
    background: radial-gradient(circle, rgba(79,110,247,0.07) 0%, transparent 65%);
    pointer-events: none;
}
.hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(79,110,247,0.1);
    border: 1px solid rgba(79,110,247,0.22);
    border-radius: 100px;
    padding: 4px 14px;
    font-size: 11px;
    color: #818cf8;
    font-weight: 700;
    margin-bottom: 14px;
    letter-spacing: 0.3px;
}
.hero-title {
    font-size: 30px;
    font-weight: 800;
    background: linear-gradient(135deg, #ffffff 0%, #c4b5fd 60%, #818cf8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: -0.8px;
    line-height: 1.15;
    margin-bottom: 10px;
}
.hero-sub {
    font-size: 13px;
    color: #3a4a6b;
    line-height: 1.7;
    max-width: 640px;
    font-weight: 500;
}

/* ── Candidate card ──────────────────────────────────────────────────────── */
.candidate-card {
    background: linear-gradient(135deg, rgba(11,14,22,0.97) 0%, rgba(15,19,30,0.97) 100%);
    border: 1px solid rgba(255,255,255,0.04);
    border-radius: 20px;
    padding: 26px;
    margin-bottom: 16px;
    transition: border-color 0.3s, box-shadow 0.3s, transform 0.3s;
}
.candidate-card:hover {
    border-color: rgba(79,110,247,0.18);
    box-shadow: 0 12px 56px rgba(0,0,0,0.5), 0 0 0 1px rgba(79,110,247,0.06);
    transform: translateY(-2px);
}

/* ── Rank badge ──────────────────────────────────────────────────────────── */
.rank-badge {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 42px; height: 42px;
    border-radius: 50%;
    font-weight: 800;
    font-size: 15px;
    margin-right: 14px;
}
.rank-1 { background: linear-gradient(135deg, #fbbf24, #f59e0b); color: #000; box-shadow: 0 4px 20px rgba(251,191,36,0.35); }
.rank-2 { background: linear-gradient(135deg, #cbd5e1, #94a3b8); color: #000; box-shadow: 0 4px 16px rgba(148,163,184,0.2); }
.rank-3 { background: linear-gradient(135deg, #d97706, #b45309); color: #fff; box-shadow: 0 4px 16px rgba(180,83,9,0.3); }
.rank-other { background: rgba(18,22,34,0.8); color: #6b7db5; border: 1px solid rgba(30,37,56,0.8); }

/* ── Score pills ─────────────────────────────────────────────────────────── */
.score-pill {
    display: inline-flex;
    align-items: center;
    padding: 4px 14px;
    border-radius: 100px;
    font-size: 11px;
    font-weight: 700;
    margin: 2px;
    letter-spacing: 0.4px;
    text-transform: uppercase;
}
.pill-green  { background: rgba(16,185,129,0.12); color: #10b981; border: 1px solid rgba(16,185,129,0.25); }
.pill-blue   { background: rgba(79,110,247,0.12); color: #818cf8; border: 1px solid rgba(79,110,247,0.25); }
.pill-orange { background: rgba(249,115,22,0.12); color: #fb923c; border: 1px solid rgba(249,115,22,0.25); }
.pill-red    { background: rgba(239,68,68,0.12);  color: #f87171; border: 1px solid rgba(239,68,68,0.25); }
.pill-gray   { background: rgba(100,116,139,0.10); color: #64748b; border: 1px solid rgba(100,116,139,0.2); }
.pill-purple { background: rgba(139,92,246,0.12); color: #a78bfa; border: 1px solid rgba(139,92,246,0.25); }
.pill-cyan   { background: rgba(6,182,212,0.12);  color: #22d3ee; border: 1px solid rgba(6,182,212,0.25); }

/* ── Skill tags ──────────────────────────────────────────────────────────── */
.skill-tag          { display:inline-flex;align-items:center;background:rgba(79,110,247,0.08);color:#818cf8;border:1px solid rgba(99,102,241,0.18);border-radius:100px;padding:3px 10px;font-size:11px;margin:2px;font-weight:500; }
.skill-tag-match    { display:inline-flex;align-items:center;background:rgba(16,185,129,0.09);color:#34d399;border:1px solid rgba(16,185,129,0.2);border-radius:100px;padding:3px 10px;font-size:11px;margin:2px;font-weight:500; }
.skill-tag-missing  { display:inline-flex;align-items:center;background:rgba(239,68,68,0.09);color:#f87171;border:1px solid rgba(239,68,68,0.2);border-radius:100px;padding:3px 10px;font-size:11px;margin:2px;font-weight:500; }
.skill-tag-preferred{ display:inline-flex;align-items:center;background:rgba(245,158,11,0.09);color:#fbbf24;border:1px solid rgba(245,158,11,0.2);border-radius:100px;padding:3px 10px;font-size:11px;margin:2px;font-weight:500; }

/* ── Alerts ──────────────────────────────────────────────────────────────── */
.honeypot-warn {
    background: rgba(239,68,68,0.05);
    border: 1px solid rgba(239,68,68,0.18);
    border-left: 3px solid #ef4444;
    border-radius: 10px;
    padding: 10px 14px;
    font-size: 12px;
    color: #f87171;
    margin-top: 10px;
}
.why-not-box {
    background: rgba(100,116,139,0.05);
    border: 1px solid rgba(100,116,139,0.15);
    border-left: 3px solid #475569;
    border-radius: 10px;
    padding: 12px 16px;
    font-size: 12px;
    color: #94a3b8;
    margin-top: 10px;
}
.why-selected-box {
    background: rgba(16,185,129,0.04);
    border: 1px solid rgba(16,185,129,0.15);
    border-left: 3px solid #10b981;
    border-radius: 10px;
    padding: 12px 16px;
    font-size: 12px;
    color: #6ee7b7;
    margin-top: 10px;
}

/* ── Section header ──────────────────────────────────────────────────────── */
.section-header {
    font-size: 10px;
    font-weight: 700;
    color: #4f6ef7;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    margin-bottom: 10px;
    margin-top: 16px;
    display: flex;
    align-items: center;
    gap: 8px;
}
.section-header::after {
    content: '';
    flex: 1;
    height: 1px;
    background: linear-gradient(90deg, rgba(79,110,247,0.3), transparent);
    border-radius: 2px;
}

/* ── JD info chip ────────────────────────────────────────────────────────── */
.jd-chip {
    display: inline-flex;
    align-items: center;
    background: rgba(79,110,247,0.07);
    border: 1px solid rgba(79,110,247,0.15);
    border-radius: 100px;
    padding: 5px 14px;
    font-size: 12px;
    color: #818cf8;
    margin: 3px;
    font-weight: 500;
}

/* ── Compare table ───────────────────────────────────────────────────────── */
.compare-winner-a { color: #4ade80; font-weight: 700; }
.compare-winner-b { color: #60a5fa; font-weight: 700; }
.compare-tie      { color: #94a3b8; }

/* ── Chat message ────────────────────────────────────────────────────────── */
.chat-box {
    background: rgba(11,14,22,0.85);
    border: 1px solid rgba(255,255,255,0.04);
    border-radius: 16px;
    padding: 16px 20px;
    margin-bottom: 10px;
    font-size: 13px;
    line-height: 1.7;
}

/* ── Progress bar ────────────────────────────────────────────────────────── */
.stProgress > div > div { background: linear-gradient(90deg, #4f6ef7, #818cf8); border-radius: 8px; }

/* ── Buttons ─────────────────────────────────────────────────────────────── */
.stButton > button {
    background: linear-gradient(135deg, #4f6ef7 0%, #6366f1 100%);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 12px 28px;
    font-weight: 700;
    font-size: 14px;
    font-family: 'Plus Jakarta Sans', sans-serif;
    letter-spacing: 0.2px;
    transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1);
    box-shadow: 0 4px 24px rgba(79,110,247,0.25);
}
.stButton > button:hover {
    background: linear-gradient(135deg, #3b5ae8 0%, #4f46e5 100%);
    transform: translateY(-2px);
    box-shadow: 0 8px 36px rgba(79,110,247,0.4);
}
.stButton > button:active { transform: translateY(0); }

/* ── Text area ───────────────────────────────────────────────────────────── */
.stTextArea textarea {
    background: rgba(9,11,19,0.8) !important;
    border: 1px solid rgba(255,255,255,0.06) !important;
    color: #e2e8f0 !important;
    border-radius: 12px !important;
    font-size: 13px !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    line-height: 1.7 !important;
}
.stTextArea textarea:focus {
    border-color: rgba(79,110,247,0.45) !important;
    box-shadow: 0 0 0 3px rgba(79,110,247,0.1) !important;
}

/* ── Tabs ─────────────────────────────────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {
    background: rgba(9,11,19,0.85);
    border-radius: 14px;
    padding: 5px;
    gap: 3px;
    border: 1px solid rgba(255,255,255,0.05);
}
.stTabs [data-baseweb="tab"] {
    border-radius: 10px;
    color: #3a4a6b;
    font-weight: 600;
    font-size: 13px;
    padding: 9px 22px;
    font-family: 'Plus Jakarta Sans', sans-serif;
    transition: color 0.2s;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, rgba(79,110,247,0.18), rgba(99,102,241,0.12)) !important;
    color: #e2e8f0 !important;
    box-shadow: 0 2px 16px rgba(79,110,247,0.15), inset 0 1px 0 rgba(255,255,255,0.05);
}

/* ── Sidebar logo ────────────────────────────────────────────────────────── */
.logo-area {
    text-align: center;
    padding: 28px 0 32px 0;
    border-bottom: 1px solid rgba(79,110,247,0.08);
    margin-bottom: 24px;
}
.logo-icon {
    font-size: 46px;
    margin-bottom: 10px;
    display: block;
    filter: drop-shadow(0 0 24px rgba(79,110,247,0.5));
    animation: float 4s ease-in-out infinite;
}
@keyframes float {
    0%, 100% { transform: translateY(0px); }
    50%       { transform: translateY(-7px); }
}
.logo-title {
    font-size: 21px;
    font-weight: 800;
    background: linear-gradient(135deg, #e2e8f0 0%, #818cf8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: -0.5px;
}
.logo-sub {
    font-size: 10px;
    color: #25304a;
    margin-top: 4px;
    letter-spacing: 2px;
    text-transform: uppercase;
    font-weight: 600;
}
.logo-version {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    background: rgba(79,110,247,0.1);
    border: 1px solid rgba(79,110,247,0.18);
    border-radius: 100px;
    padding: 3px 12px;
    font-size: 10px;
    color: #6d8ef7;
    margin-top: 8px;
    font-weight: 700;
}

hr { border-color: rgba(255,255,255,0.04) !important; margin: 20px 0; }
.streamlit-expanderHeader {
    background: rgba(11,14,22,0.8) !important;
    border-radius: 12px !important;
    color: #6b7db5 !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-weight: 600 !important;
}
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
          <div style="font-size:38px;font-weight:900;background:linear-gradient(135deg,#4f6ef7,#a78bfa);-webkit-background-clip:text;-webkit-text-fill-color:transparent;line-height:1.1;">{final/10:.1f}</div>
          <div style="font-size:10px;color:#3d4a68;">out of 10</div>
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
            holistic = result.get("holistic_explanation")

            # ── Kimi K3 Holistic Panel (shown when Kimi is enabled) ─────────────
            if holistic:
                # Recommendation badge
                rec = holistic.get("recommendation", "Consider")
                rec_colors = {
                    "Shortlist": ("#10b981", "rgba(16,185,129,0.1)"),
                    "Interview": ("#4f6ef7", "rgba(79,110,247,0.1)"),
                    "Consider":  ("#fbbf24", "rgba(251,191,36,0.1)"),
                    "Pass":      ("#f87171", "rgba(239,68,68,0.1)"),
                }
                rc, rbg = rec_colors.get(rec, ("#94a3b8", "rgba(100,116,139,0.1)"))
                st.markdown(f"""
                <div style="display:flex;align-items:center;gap:14px;margin-bottom:18px;">
                  <div style="background:{rbg};border:1px solid {rc};border-radius:100px;
                              padding:6px 20px;font-size:13px;font-weight:800;color:{rc};
                              letter-spacing:0.5px;">
                    ✦ {rec}
                  </div>
                  <div style="font-size:14px;font-weight:600;color:#c4cfe8;">
                    {holistic.get('headline', '')}
                  </div>
                  <div style="margin-left:auto;display:inline-flex;align-items:center;gap:5px;
                              background:rgba(139,92,246,0.1);border:1px solid rgba(139,92,246,0.25);
                              border-radius:100px;padding:4px 12px;font-size:10px;font-weight:700;
                              color:#a78bfa;letter-spacing:0.5px;">✨ Kimi K3 Analysis</div>
                </div>
                """, unsafe_allow_html=True)

                # Narrative
                narrative = holistic.get("narrative", "")
                if narrative:
                    st.markdown(f'<div style="font-size:13px;color:#94a3b8;line-height:1.8;">'
                                + narrative.replace("\n", "<br>")
                                + "</div>", unsafe_allow_html=True)

                kh1, kh2, kh3 = st.columns(3)
                with kh1:
                    strengths = holistic.get("strengths", [])
                    if strengths:
                        st.markdown('<div class="section-header" style="margin-top:16px;">Key Strengths</div>',
                                    unsafe_allow_html=True)
                        for s in strengths[:5]:
                            st.markdown(f'<p style="font-size:12px;color:#6ee7b7;margin:4px 0;">✓ {s}</p>',
                                        unsafe_allow_html=True)
                with kh2:
                    risks = holistic.get("risk_flags", [])
                    if risks:
                        st.markdown('<div class="section-header" style="margin-top:16px;">Risk Flags</div>',
                                    unsafe_allow_html=True)
                        for r_item in risks[:4]:
                            st.markdown(f'<p style="font-size:12px;color:#f87171;margin:4px 0;">⚠ {r_item}</p>',
                                        unsafe_allow_html=True)
                with kh3:
                    qs = holistic.get("interview_questions", [])
                    if qs:
                        st.markdown('<div class="section-header" style="margin-top:16px;">Interview Questions</div>',
                                    unsafe_allow_html=True)
                        for q_item in qs[:3]:
                            st.markdown(f'<p style="font-size:12px;color:#818cf8;margin:4px 0;">❓ {q_item}</p>',
                                        unsafe_allow_html=True)

                st.markdown("<hr style='border-color:rgba(255,255,255,0.04);margin:18px 0;'>",
                            unsafe_allow_html=True)

            # ── Classic rule-based explanation (always shown as reference) ────────
            col_e1, col_e2 = st.columns(2)
            with col_e1:
                header_label = "Why Selected ✓" if not holistic else "Rule-based: Why Selected ✓"
                st.markdown(f'<div class="section-header">{header_label}</div>', unsafe_allow_html=True)
                positives = explanation.get("positives", [])
                if positives:
                    for p in positives:
                        st.markdown(f'<p style="font-size:12px;color:#6ee7b7;margin:5px 0;">{p}</p>', unsafe_allow_html=True)
                else:
                    for b in explanation.get("bullets", [])[:4]:
                        st.markdown(f'<p style="font-size:12px;color:#94a3b8;margin:5px 0;">• {b}</p>', unsafe_allow_html=True)

            with col_e2:
                header_label = "Key Gaps ✗" if not holistic else "Rule-based: Key Gaps ✗"
                st.markdown(f'<div class="section-header">{header_label}</div>', unsafe_allow_html=True)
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
          <div style="font-size:38px;font-weight:900;background:linear-gradient(135deg,#4f6ef7,#a78bfa);-webkit-background-clip:text;-webkit-text-fill-color:transparent;line-height:1.1;">{fit/10:.1f}</div>
          <div style="font-size:10px;color:#3d4a68;">out of 10</div>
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

    # Holistic AI assessment (shown when OpenRouter LLM is enabled)
    holistic_m = r.get("holistic_explanation")
    if holistic_m:
        with st.expander("✨ AI Holistic Assessment →"):
            rec_m = holistic_m.get("recommendation", "Consider")
            conf_m = holistic_m.get("confidence_score", 0)
            rec_colors_m = {
                "Shortlist": ("#10b981", "rgba(16,185,129,0.1)"),
                "Interview": ("#4f6ef7", "rgba(79,110,247,0.1)"),
                "Consider":  ("#fbbf24", "rgba(251,191,36,0.1)"),
                "Pass":      ("#f87171", "rgba(239,68,68,0.1)"),
            }
            rc_m, rbg_m = rec_colors_m.get(rec_m, ("#94a3b8", "rgba(100,116,139,0.1)"))
            st.markdown(f"""
            <div style="display:flex;align-items:center;gap:10px;margin-bottom:10px;flex-wrap:wrap;">
              <div style="background:{rbg_m};border:1px solid {rc_m};border-radius:100px;
                          padding:4px 14px;font-size:12px;font-weight:800;color:{rc_m};">
                {rec_m}
              </div>
              <div style="font-size:12px;color:#c4cfe8;flex:1;">{holistic_m.get('headline','')}</div>
              <div style="font-size:10px;color:#a78bfa;">{conf_m}% confidence</div>
            </div>
            """, unsafe_allow_html=True)

            exec_s = holistic_m.get("executive_summary", "")
            if exec_s:
                st.markdown(f'<div style="font-size:12px;color:#94a3b8;line-height:1.7;margin-bottom:10px;">{exec_s}</div>', unsafe_allow_html=True)

            tech_a = holistic_m.get("technical_assessment", "")
            if tech_a:
                st.markdown('<div class="section-header">Technical Assessment</div>', unsafe_allow_html=True)
                st.markdown(f'<div style="font-size:12px;color:#7c8db5;line-height:1.7;">{tech_a.replace(chr(10),"<br>")}</div>', unsafe_allow_html=True)

            hm1, hm2, hm3 = st.columns(3)
            with hm1:
                for s_h in holistic_m.get("strengths", [])[:5]:
                    st.markdown(f'<p style="font-size:11px;color:#6ee7b7;margin:3px 0;">&#10003; {s_h}</p>', unsafe_allow_html=True)
            with hm2:
                for g_h in holistic_m.get("gaps", [])[:4]:
                    st.markdown(f'<p style="font-size:11px;color:#f87171;margin:3px 0;">&#10007; {g_h}</p>', unsafe_allow_html=True)
            with hm3:
                for q_h in holistic_m.get("interview_questions", [])[:4]:
                    st.markdown(f'<p style="font-size:11px;color:#818cf8;margin:3px 0;">&#10067; {q_h}</p>', unsafe_allow_html=True)

            for ns_h in holistic_m.get("next_steps", []):
                st.markdown(f'<p style="font-size:11px;color:#fbbf24;margin:3px 0;">&#8594; {ns_h}</p>', unsafe_allow_html=True)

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
    for col, label, val, sub, color in [
        (c1, "Total Ranked",      len(results),  "candidates",       "blue"),
        (c2, "Shortlisted",       shortlisted,   "score ≥ 65",       "green"),
        (c3, "Worth Considering", consider,      "score 35–64",      "cyan"),
        (c4, "Rejected",          rejected,      "score < 35",        "red"),
        (c5, "Open to Work",      open_n,        "actively looking",  "purple"),
        (c6, "Suspicious",        honeypots,     "flagged profiles",  "amber"),
    ]:
        with col:
            st.markdown(f"""
            <div class="metric-card {color}">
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
        st.dataframe(pd.DataFrame(rows), width='stretch')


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
      <div class="logo-icon">🧠</div>
      <div class="logo-title">TalentMind AI</div>
      <div class="logo-sub">Intelligent Recruiter</div>
      <div class="logo-version">✶ v2.0</div>
    </div>
    """, unsafe_allow_html=True)

    # ── Kimi K3 Status Badge ───────────────────────────────────────────────────
    if _KIMI.get("enabled"):
        st.markdown(f"""
        <div style="display:flex;align-items:center;gap:8px;background:rgba(139,92,246,0.08);
                    border:1px solid rgba(139,92,246,0.2);border-radius:10px;padding:8px 12px;
                    margin-bottom:12px;">
          <div style="width:7px;height:7px;border-radius:50%;background:#a78bfa;
                      box-shadow:0 0 6px rgba(167,139,250,0.6);flex-shrink:0;"></div>
          <div>
            <div style="font-size:10px;font-weight:800;color:#a78bfa;letter-spacing:0.5px;">
              ✨ KIMI K3 ACTIVE
            </div>
            <div style="font-size:10px;color:#3d4a68;margin-top:1px;">{_KIMI.get('model','')}</div>
          </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div style="display:flex;align-items:center;gap:8px;background:rgba(100,116,139,0.06);
                    border:1px solid rgba(100,116,139,0.15);border-radius:10px;padding:8px 12px;
                    margin-bottom:12px;">
          <div style="width:7px;height:7px;border-radius:50%;background:#64748b;flex-shrink:0;"></div>
          <div>
            <div style="font-size:10px;font-weight:700;color:#64748b;letter-spacing:0.5px;">
              KIMI K3 OFFLINE
            </div>
            <div style="font-size:10px;color:#2d3a55;margin-top:1px;">
              {_KIMI.get('reason','Set KIMI_API_KEY in .env')}
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<p style="font-size:10px;font-weight:700;color:#2d3a55;text-transform:uppercase;letter-spacing:1.5px;margin-bottom:8px;margin-top:0;">⚡ Workflow Mode</p>', unsafe_allow_html=True)
    workflow = st.radio(
        "Workflow",
        ["📤 Match uploaded resumes", "🗄 Search candidate database"],
        label_visibility="collapsed",
    )
    upload_mode = workflow.startswith("📤")

    st.markdown("""
    <div style="margin:16px 0 8px 0;padding:14px 14px;background:rgba(79,110,247,0.04);border:1px solid rgba(79,110,247,0.08);border-radius:14px;">
      <div style="font-size:10px;color:#2d3a55;text-transform:uppercase;letter-spacing:1.5px;font-weight:700;margin-bottom:14px;">How it works</div>
      <div style="display:flex;flex-direction:column;gap:12px;">
        <div style="display:flex;align-items:flex-start;gap:10px;">
          <div style="min-width:22px;height:22px;border-radius:50%;background:linear-gradient(135deg,#10b981,#059669);display:flex;align-items:center;justify-content:center;font-size:11px;font-weight:800;color:#fff;flex-shrink:0;">1</div>
          <div><div style="font-size:12px;font-weight:700;color:#c4cfe8;">Choose workflow</div><div style="font-size:11px;color:#3a4a6b;margin-top:2px;">Upload resumes or search DB</div></div>
        </div>
        <div style="display:flex;align-items:flex-start;gap:10px;">
          <div style="min-width:22px;height:22px;border-radius:50%;background:linear-gradient(135deg,#4f6ef7,#6366f1);display:flex;align-items:center;justify-content:center;font-size:11px;font-weight:800;color:#fff;flex-shrink:0;">2</div>
          <div><div style="font-size:12px;font-weight:700;color:#c4cfe8;">Add job description</div><div style="font-size:11px;color:#3a4a6b;margin-top:2px;">Paste or use sample JD</div></div>
        </div>
        <div style="display:flex;align-items:flex-start;gap:10px;">
          <div style="min-width:22px;height:22px;border-radius:50%;background:linear-gradient(135deg,#a78bfa,#8b5cf6);display:flex;align-items:center;justify-content:center;font-size:11px;font-weight:800;color:#fff;flex-shrink:0;">3</div>
          <div><div style="font-size:12px;font-weight:700;color:#c4cfe8;">Run AI analysis</div><div style="font-size:11px;color:#3a4a6b;margin-top:2px;">Get ranked candidates + insights</div></div>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<hr style="border-color:rgba(255,255,255,0.04)!important;margin:16px 0;">', unsafe_allow_html=True)
    st.markdown('<p style="font-size:10px;font-weight:700;color:#2d3a55;text-transform:uppercase;letter-spacing:1.5px;margin-bottom:8px;">📋 Job Description</p>', unsafe_allow_html=True)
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
        run_btn = st.button("🤖 Match Resumes to JD", width='stretch')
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
        run_btn = st.button("🚀 Rank Candidates", width='stretch')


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
<div class="hero-header">
  <div class="hero-badge">✨ AI-Powered Recruiting</div>
  <div class="hero-title">{header_title}</div>
  <div class="hero-sub">{header_sub}</div>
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
    for col, label, val, sub, color in [
        (c1, "Resumes Analyzed", len(results),          "total",        "blue"),
        (c2, "Strong Fits",      strong,                 "score >= 7.5", "green"),
        (c3, "Good Fits",        good,                   "score 6.0-7.4","cyan"),
        (c4, "Avg Fit Score",    f"{avg/10:.1f}",        "out of 10",    "purple"),
        (c5, "Analysis Time",    f"{elapsed:.1f}s",      "",             "amber"),
    ]:
        with col:
            st.markdown(f"""
            <div class="metric-card {color}">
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
                width='stretch',
            )
        with col_json:
            st.download_button(
                "⬇ Export JSON",
                data=json.dumps(results, indent=2, default=str).encode("utf-8"),
                file_name="resume_fit_report.json",
                mime="application/json",
                width='stretch',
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
                width='stretch',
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
                width='stretch',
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
                width='stretch',
            )

        st.markdown("---")
        st.markdown("#### Preview (Top 10 rows)")
        st.dataframe(df.head(10), width='stretch')

# ─────────────────────────────────────────────────────────────────────────────
# Empty state — Onboarding
# ─────────────────────────────────────────────────────────────────────────────
else:
    if upload_mode:
        st.markdown("""
        <div style="padding:60px 20px;text-align:center;">
          <div style="max-width:760px;margin:0 auto;">
            <div style="font-size:68px;margin-bottom:20px;filter:drop-shadow(0 0 32px rgba(79,110,247,0.5));">📤</div>
            <h2 style="font-size:26px;font-weight:800;color:#e2e8f0;letter-spacing:-0.5px;margin-bottom:10px;">Match Resumes to Your Job Description</h2>
            <p style="font-size:14px;color:#3a4a6b;line-height:1.7;margin-bottom:36px;max-width:480px;margin-left:auto;margin-right:auto;">
              Upload resumes and let TalentMind AI instantly score each candidate against your JD with skill heatmaps and AI explanations.
            </p>
            <div style="display:flex;align-items:center;justify-content:center;gap:10px;margin-bottom:48px;flex-wrap:wrap;">
              <span style="background:rgba(79,110,247,0.1);border:1px solid rgba(79,110,247,0.22);border-radius:100px;padding:8px 18px;font-size:12px;font-weight:700;color:#818cf8;">① Add JD in sidebar</span>
              <span style="color:#1e2a40;font-size:20px;">→</span>
              <span style="background:rgba(79,110,247,0.1);border:1px solid rgba(79,110,247,0.22);border-radius:100px;padding:8px 18px;font-size:12px;font-weight:700;color:#818cf8;">② Upload resumes</span>
              <span style="color:#1e2a40;font-size:20px;">→</span>
              <span style="background:rgba(16,185,129,0.08);border:1px solid rgba(16,185,129,0.22);border-radius:100px;padding:8px 18px;font-size:12px;font-weight:700;color:#10b981;">③ Click Match 🚀</span>
            </div>
            <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:14px;">
              <div style="background:rgba(11,14,22,0.9);border:1px solid rgba(255,255,255,0.04);border-radius:16px;padding:22px 14px;">
                <div style="font-size:28px;margin-bottom:10px;">📄</div>
                <div style="font-size:13px;font-weight:700;color:#c4cfe8;margin-bottom:4px;">Multi-format</div>
                <div style="font-size:11px;color:#3a4a6b;line-height:1.5;">PDF, DOCX & TXT supported</div>
              </div>
              <div style="background:rgba(11,14,22,0.9);border:1px solid rgba(255,255,255,0.04);border-radius:16px;padding:22px 14px;">
                <div style="font-size:28px;margin-bottom:10px;">🎯</div>
                <div style="font-size:13px;font-weight:700;color:#c4cfe8;margin-bottom:4px;">Fit Score</div>
                <div style="font-size:11px;color:#3a4a6b;line-height:1.5;">0–100 score + verdict</div>
              </div>
              <div style="background:rgba(11,14,22,0.9);border:1px solid rgba(255,255,255,0.04);border-radius:16px;padding:22px 14px;">
                <div style="font-size:28px;margin-bottom:10px;">🗺️</div>
                <div style="font-size:13px;font-weight:700;color:#c4cfe8;margin-bottom:4px;">Skill Heatmap</div>
                <div style="font-size:11px;color:#3a4a6b;line-height:1.5;">Matched vs missing</div>
              </div>
              <div style="background:rgba(11,14,22,0.9);border:1px solid rgba(255,255,255,0.04);border-radius:16px;padding:22px 14px;">
                <div style="font-size:28px;margin-bottom:10px;">💬</div>
                <div style="font-size:13px;font-weight:700;color:#c4cfe8;margin-bottom:4px;">AI Explanation</div>
                <div style="font-size:11px;color:#3a4a6b;line-height:1.5;">Plain-English assessment</div>
              </div>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="padding:60px 20px;text-align:center;">
          <div style="max-width:900px;margin:0 auto;">
            <div style="font-size:68px;margin-bottom:20px;filter:drop-shadow(0 0 32px rgba(79,110,247,0.5));">🧠</div>
            <h2 style="font-size:26px;font-weight:800;color:#e2e8f0;letter-spacing:-0.5px;margin-bottom:10px;">TalentMind AI — Ready to Rank</h2>
            <p style="font-size:14px;color:#3a4a6b;line-height:1.7;margin-bottom:36px;max-width:480px;margin-left:auto;margin-right:auto;">
              Paste a job description in the sidebar and click <strong style="color:#818cf8;">Rank Candidates</strong> to score your entire talent database instantly.
            </p>
            <div style="display:flex;align-items:center;justify-content:center;gap:10px;margin-bottom:48px;flex-wrap:wrap;">
              <span style="background:rgba(79,110,247,0.1);border:1px solid rgba(79,110,247,0.22);border-radius:100px;padding:8px 18px;font-size:12px;font-weight:700;color:#818cf8;">① Paste JD</span>
              <span style="color:#1e2a40;font-size:20px;">→</span>
              <span style="background:rgba(79,110,247,0.1);border:1px solid rgba(79,110,247,0.22);border-radius:100px;padding:8px 18px;font-size:12px;font-weight:700;color:#818cf8;">② Set filters</span>
              <span style="color:#1e2a40;font-size:20px;">→</span>
              <span style="background:rgba(16,185,129,0.08);border:1px solid rgba(16,185,129,0.22);border-radius:100px;padding:8px 18px;font-size:12px;font-weight:700;color:#10b981;">③ Rank Candidates 🚀</span>
            </div>
            <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:14px;">
              <div style="background:rgba(11,14,22,0.9);border:1px solid rgba(255,255,255,0.04);border-radius:16px;padding:22px 14px;">
                <div style="font-size:28px;margin-bottom:10px;">🔍</div>
                <div style="font-size:13px;font-weight:700;color:#c4cfe8;margin-bottom:4px;">Smart JD Parsing</div>
                <div style="font-size:11px;color:#3a4a6b;line-height:1.5;">Extracts skills, seniority & domain</div>
              </div>
              <div style="background:rgba(11,14,22,0.9);border:1px solid rgba(255,255,255,0.04);border-radius:16px;padding:22px 14px;">
                <div style="font-size:28px;margin-bottom:10px;">📊</div>
                <div style="font-size:13px;font-weight:700;color:#c4cfe8;margin-bottom:4px;">7D Scoring</div>
                <div style="font-size:11px;color:#3a4a6b;line-height:1.5;">Semantic · Experience · Behavioral</div>
              </div>
              <div style="background:rgba(11,14,22,0.9);border:1px solid rgba(255,255,255,0.04);border-radius:16px;padding:22px 14px;">
                <div style="font-size:28px;margin-bottom:10px;">⚖️</div>
                <div style="font-size:13px;font-weight:700;color:#c4cfe8;margin-bottom:4px;">Comparison</div>
                <div style="font-size:11px;color:#3a4a6b;line-height:1.5;">Side-by-side candidate battle</div>
              </div>
              <div style="background:rgba(11,14,22,0.9);border:1px solid rgba(255,255,255,0.04);border-radius:16px;padding:22px 14px;">
                <div style="font-size:28px;margin-bottom:10px;">💬</div>
                <div style="font-size:13px;font-weight:700;color:#c4cfe8;margin-bottom:4px;">AI Chat</div>
                <div style="font-size:11px;color:#3a4a6b;line-height:1.5;">Ask anything about any candidate</div>
              </div>
              <div style="background:rgba(11,14,22,0.9);border:1px solid rgba(255,255,255,0.04);border-radius:16px;padding:22px 14px;">
                <div style="font-size:28px;margin-bottom:10px;">🛡️</div>
                <div style="font-size:13px;font-weight:700;color:#c4cfe8;margin-bottom:4px;">Fake Detection</div>
                <div style="font-size:11px;color:#3a4a6b;line-height:1.5;">Honeypot scoring for suspicious CVs</div>
              </div>
              <div style="background:rgba(11,14,22,0.9);border:1px solid rgba(255,255,255,0.04);border-radius:16px;padding:22px 14px;">
                <div style="font-size:28px;margin-bottom:10px;">📥</div>
                <div style="font-size:13px;font-weight:700;color:#c4cfe8;margin-bottom:4px;">Export</div>
                <div style="font-size:11px;color:#3a4a6b;line-height:1.5;">CSV · JSON · Recruiter Summary</div>
              </div>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)
