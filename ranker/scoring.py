"""Scoring: combines feature signals into a final composite score.

The composite encodes the JD's actual priorities as interpretable weights:

    raw = 0.30*skill_match + 0.30*career_role + 0.12*company_type
          + 0.08*exp_fit + 0.08*domain + 0.07*location + 0.05*signals_presence
    score = raw * availability_modifier * (1 - disqualifier_penalty)
    honeypots -> 0.0  (forced tier 0)

Component weights sum to 1.0 and are tuned to NDCG@10 (top-of-list quality):
the skill_match and career_role components together carry 60% of the weight,
because those are the two independent signals that survive every trap
(keyword-stuffers fail skill_match's trust weighting; behavioral twins fail
availability_modifier; consulting-only fails the disqualifier).

Every component is in [0,1] and normalized so the final score is comparable
across candidates and monotonically meaningful for the CSV.
"""

from __future__ import annotations

import math
from typing import Dict, Any, Tuple

from .jd_model import JDModel
from .trap_detection import TrapResult


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def _sat(x: float, k: float = 1.0) -> float:
    """Saturating function in [0,1): x/(x+k)."""
    x = max(0.0, x)
    return x / (x + k)


def _skill_component(f: Dict[str, Any]) -> float:
    """Trust-weighted skill match. Must-have concepts dominate; nice-to-have
    adds a smaller bonus. Both already normalized to [0,1] in features."""
    must = f.get("skill_must_score", 0.0)
    nice = f.get("skill_nice_score", 0.0)
    # 70% must-have, 30% nice-to-have. A candidate strong on core retrieval/
    # ranking beats one strong only on RAG/langchain (the trap surface).
    return _clamp(0.70 * must + 0.30 * nice)


def _career_component(f: Dict[str, Any]) -> float:
    """Career-role affinity: evidence of shipped ranking/search/recommendation
    systems, weighted by company type. Independent of the skills list."""
    shipped = f.get("career_shipped_score", 0.0)
    title_aff = f.get("title_affinity", 0.0)
    product_ratio = f.get("career_product_ratio", 0.0)
    # Title is a strong prior; shipped-evidence confirms/refutes it.
    # Company product-ratio adds a "did this happen at a real product shop"
    # guardrail.
    raw = 0.45 * shipped + 0.40 * title_aff + 0.15 * product_ratio
    return _clamp(raw)


def _company_component(f: Dict[str, Any]) -> float:
    """Company type for the *current* role, with a bonus for AI-native shops."""
    ctype = f.get("current_company_type", "other")
    table = {
        "product_ai": 1.0,
        "product": 0.85,
        "other": 0.35,
        "consulting": 0.15,
    }
    return table.get(ctype, 0.35)


def _exp_component(f: Dict[str, Any]) -> float:
    """Experience-band fit (gaussian peaked at 7y per the JD)."""
    return _clamp(f.get("exp_fit", 0.0))


def _domain_component(f: Dict[str, Any]) -> float:
    """NLP/IR domain exposure (penalizes pure CV/speech/robotics)."""
    if f.get("cv_speech_dominant", False):
        return 0.1
    n_nlp = f.get("n_nlp_ir_skills", 0)
    cue = f.get("nlp_ir_cue_hits", 0)
    # combine skill count and text-cue evidence with saturation
    return _clamp(_sat(n_nlp, 2.0) * 0.6 + _sat(cue, 2.0) * 0.4)


def _location_component(f: Dict[str, Any], jd: JDModel) -> float:
    """Location fit. Target city > India+relo > India > outside-India."""
    if f.get("in_target_location", False):
        return 1.0
    if f.get("in_india", False) and f.get("willing_to_relocate", False):
        return 0.7
    if f.get("in_india", False):
        return 0.6
    # outside India: JD says case-by-case, no sponsorship -> strong downweight
    return 0.15


def _signals_presence_component(f: Dict[str, Any]) -> float:
    """Mild positive for demonstrable platform presence / market activity:
    saves by recruiters, search appearances, applications, assessments present.
    This rewards candidates who are concretely in the hiring market."""
    saved = _sat(f.get("saved_by_recruiters_30d", 0), 10.0)
    search = _sat(f.get("search_appearance_30d", 0), 50.0)
    apps = _sat(f.get("applications_submitted_30d", 0), 5.0)
    github = f.get("github_activity_score", -1)
    github_f = _sat(max(0.0, github), 40.0) if github >= 0 else 0.0
    return _clamp(0.35 * saved + 0.25 * search + 0.20 * apps + 0.20 * github_f)


def availability_modifier(f: Dict[str, Any]) -> Tuple[float, Dict[str, float]]:
    """Multiplicative availability score in [0,1] and its parts (for reasoning).

    Calibrated against pool percentiles:
      resp_rate p50=0.44, notice p50=90d, github median=-1, saved p50=7.
    A perfect-on-paper candidate who is stale + unresponsive gets a small
    multiplier -- exactly the JD's "not actually available" rule.
    """
    parts: Dict[str, float] = {}

    # Recency: fresh within 30d, decays to ~0.2 by 180d, floor after.
    days = f.get("days_since_active", 10_000)
    if days <= 30:
        parts["recency"] = 1.0
    elif days <= 90:
        parts["recency"] = 0.85
    elif days <= 150:
        parts["recency"] = 0.55
    elif days <= 240:
        parts["recency"] = 0.25
    else:
        parts["recency"] = 0.10

    # Responsiveness
    resp = f.get("recruiter_response_rate", 0.0)
    parts["response"] = _clamp(resp)  # already 0..1

    # Notice period (JD: <30 ideal, buyout to 30, >30 higher bar, >120 concern)
    notice = f.get("notice_period_days", 0)
    if notice <= 30:
        parts["notice"] = 1.0
    elif notice <= 60:
        parts["notice"] = 0.85
    elif notice <= 90:
        parts["notice"] = 0.7
    else:
        parts["notice"] = 0.45

    # Open-to-work / actively applying boost (mild)
    otw = 1.0 if f.get("open_to_work", False) else 0.9
    apps = f.get("applications_submitted_30d", 0)
    parts["activity"] = otw if apps > 0 else max(0.8, otw - 0.05)

    # Verification (mild trust bump)
    v = 1.0
    if not f.get("verified_email", False):
        v -= 0.02
    if not f.get("verified_phone", False):
        v -= 0.02
    parts["verification"] = max(0.9, v)

    # Geometric mean so a single catastrophic dimension (e.g. recency=0.10)
    # meaningfully drags the score, but no single factor can zero it alone.
    vals = list(parts.values())
    geo = math.exp(sum(math.log(max(0.001, v)) for v in vals) / len(vals))
    return _clamp(geo), parts


# Composite component weights (sum to 1.0).
WEIGHTS = {
    "skill": 0.30,
    "career": 0.30,
    "company": 0.12,
    "experience": 0.08,
    "domain": 0.08,
    "location": 0.07,
    "signals": 0.05,
}


def score_candidate(f: Dict[str, Any], jd: JDModel, trap: TrapResult) -> Tuple[float, Dict[str, Any]]:
    """Compute the final composite score and a breakdown for reasoning.

    Returns (score_in_0_1, breakdown_dict).
    """
    if trap.is_honeypot:
        return 0.0, {"honeypot": True, "reasons": trap.honeypot_reasons}

    comp = {
        "skill": _skill_component(f),
        "career": _career_component(f),
        "company": _company_component(f),
        "experience": _exp_component(f),
        "domain": _domain_component(f),
        "location": _location_component(f, jd),
        "signals": _signals_presence_component(f),
    }
    raw = sum(WEIGHTS[k] * comp[k] for k in WEIGHTS)
    raw = _clamp(raw)

    avail, avail_parts = availability_modifier(f)

    score = raw * avail * trap.score_multiplier
    score = _clamp(score)

    breakdown = {
        "components": {k: round(v, 4) for k, v in comp.items()},
        "weights": WEIGHTS,
        "raw": round(raw, 4),
        "availability": round(avail, 4),
        "availability_parts": {k: round(v, 3) for k, v in avail_parts.items()},
        "trap_multiplier": round(trap.score_multiplier, 3),
        "final": round(score, 4),
    }
    return score, breakdown
