"""Redrob Ranker — Streamlit sandbox demo.

A recruiter-facing demo: rank a 100-candidate sample for the Senior AI
Engineer role, with scores, reasoning, and which traps fired.

Run locally:
    cd sandbox && streamlit run app.py

Deploy to a free HuggingFace Space:
    1. Create a new Space (SDK: Streamlit).
    2. Upload ranker/, sandbox/app.py, sandbox/sample_100.jsonl,
       ../data/jd_model.json, ../requirements.txt.
    3. Set the main file to sandbox/app.py.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

# Make the ranker package importable whether run from sandbox/ or repo root.
_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent
for p in (_REPO, _HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from ranker.jd_model import load_or_build
from ranker.features import extract_features
from ranker.trap_detection import detect_traps
from ranker.scoring import score_candidate
from ranker.reasoning import build_reasoning


@st.cache_resource
def _jd():
    cache = _REPO / "data" / "jd_model.json"
    if not cache.exists():
        cache = _HERE / "jd_model.json"
    return load_or_build(cache)


def _load_sample(path: Path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _rank(candidates, jd, top_n=20):
    scored = []
    for cand in candidates:
        f = extract_features(cand, jd)
        trap = detect_traps(f)
        score, breakdown = score_candidate(f, jd, trap)
        f["_score"] = score
        f["_trap"] = trap
        f["_breakdown"] = breakdown
        scored.append(f)
    scored.sort(key=lambda x: (-x["_score"], x["candidate_id"]))
    return scored[:top_n], scored


def _trap_badges(trap):
    badges = []
    if trap.is_honeypot:
        badges.append(("HONEYPOT", "[CRITICAL]"))
    if trap.keyword_stuffer:
        badges.append(("Keyword stuffer", "[HIGH]"))
    if trap.behavioral_twin:
        badges.append(("Behavioral twin", "[MEDIUM]"))
    if trap.consulting_only:
        badges.append(("Consulting-only", "[HIGH]"))
    return badges


st.set_page_config(page_title="Redrob Ranker", layout="wide")
st.title("Redrob Ranker - Evidence-Based Candidate Ranking")
st.markdown(
    "Ranks candidates for the **Senior AI Engineer** role by *profile evidence* "
    "(trust-weighted skills, shipped systems, company type, availability) - "
    "**not** keyword counting. Traps are caught and flagged."
)

jd = _jd()

# ---- Sidebar: data source + controls ----
st.sidebar.header("Demo controls")
default_sample = _HERE / "sample_100.jsonl"
uploaded = st.sidebar.file_uploader("Upload a candidates.jsonl", type=["jsonl"])
top_n = st.sidebar.slider("Shortlist size", 5, 100, 20, 5)

source = uploaded if uploaded is not None else default_sample
if uploaded is not None:
    # streamlit file uploader -> bytes; write to a temp path-like
    import io
    raw = uploaded.read().decode("utf-8")
    candidates = [json.loads(l) for l in raw.splitlines() if l.strip()]
else:
    candidates = _load_sample(default_sample)

st.sidebar.caption(f"Loaded **{len(candidates)}** candidates.")

# ---- Rank ----
with st.spinner("Ranking..."):
    shortlist, full = _rank(candidates, jd, top_n=top_n)

# ---- Composition summary ----
st.subheader("Pool composition")
col1, col2, col3, col4, col5 = st.columns(5)
n_hp = sum(1 for c in full if c["_trap"].is_honeypot)
n_kw = sum(1 for c in full if c["_trap"].keyword_stuffer)
n_beh = sum(1 for c in full if c["_trap"].behavioral_twin)
n_consult = sum(1 for c in full if c["_trap"].consulting_only)
col1.metric("Candidates", len(full))
col2.metric("Honeypots (critical)", n_hp)
col3.metric("Keyword-stuffers (high)", n_kw)
col4.metric("Behavioral twins (medium)", n_beh)
col5.metric("Consulting-only (high)", n_consult)

# ---- Shortlist table ----
st.subheader(f"Top {top_n} shortlist")
rows = []
for i, c in enumerate(shortlist, start=1):
    badges = " ".join(f"{emoji} {label}" for label, emoji in _trap_badges(c["_trap"]))
    rows.append({
        "Rank": i,
        "Candidate": c["candidate_id"],
        "Score": round(c["_score"], 4),
        "Title": c.get("current_title", ""),
        "Company": c.get("current_company", ""),
        "YOE": c.get("years_of_experience", ""),
        "Location": c.get("location", ""),
        "Flags": badges,
        "Reasoning": build_reasoning(c, c["_trap"], i, c["_score"]),
    })
st.dataframe(rows, use_container_width=True, hide_index=True)

# ---- Per-candidate detail expander ----
st.subheader("Inspect any shortlisted candidate")
sel = st.selectbox(
    "Candidate",
    options=[f"{c['candidate_id']} — {c.get('current_title','')}" for c in shortlist],
)
idx = [f"{c['candidate_id']} — {c.get('current_title','')}" for c in shortlist].index(sel)
c = shortlist[idx]
bd = c["_breakdown"]
trap = c["_trap"]

with st.expander(f"{c['candidate_id']} — score {c['_score']:.4f}", expanded=True):
    left, right = st.columns([1, 1])
    with left:
        st.markdown(f"**{c.get('current_title','')}** at **{c.get('current_company','')}**  ")
        st.markdown(f"{c.get('years_of_experience','')} yrs · {c.get('location','')}")
        st.markdown("**Score breakdown**")
        if "components" in bd:
            for k, v in bd["components"].items():
                st.progress(min(1.0, v), text=f"{k}: {v:.3f}")
            st.caption(
                f"raw={bd.get('raw')} × availability={bd.get('availability')} "
                f"× trap={bd.get('trap_multiplier')} = **{bd.get('final')}**"
            )
    with right:
        st.markdown("**Top trust-weighted skills**")
        for s in c.get("top_skills", [])[:6]:
            st.text(f"{s['name']:28s} {s.get('proficiency',''):12s} "
                    f"{int(s.get('duration_months',0)):3d}mo  contrib={s.get('contrib',0):.3f}")
        st.markdown("**Trap flags**")
        if trap.is_honeypot or trap.keyword_stuffer or trap.behavioral_twin or trap.consulting_only:
            for r in trap.honeypot_reasons:
                st.error(f"CRITICAL: {r}")
            for r in trap.consistency_concerns:
                st.warning(f"WARNING: {r}")
        else:
            st.success("No trap flags.")
        st.markdown(f"**Reasoning:** {build_reasoning(c, trap, idx+1, c['_score'])}")

st.caption(
    "Redrob Ranker · evidence over keywords · built for the India Runs on Data & AI Challenge"
)
