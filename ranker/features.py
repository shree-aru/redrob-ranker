"""Feature extraction: turns a raw candidate dict into a feature record.

All features are derived deterministically in a single streaming pass. The
feature record is a plain dict so scoring/trap-detection/reasoning can each
read what they need without re-parsing the (large) raw record.

Design principles:
  - TRUST over presence: every skill signal is scaled by proficiency x
    duration x endorsements x assessment. An HR Manager who pasted "RAG"
    at beginner/0-months/0-endorsements contributes ~0 here.
  - EVIDENCE over keywords: career-role affinity is read from
    career_history *descriptions* (did they ship a ranking system?), which
    is independent of the (trap-laden) skills list.
  - No external calls, pure-Python arithmetic -> fits the 5-min CPU budget
    for 100K candidates with enormous headroom.
"""

from __future__ import annotations

import math
from datetime import date
from typing import Dict, List, Any

from .jd_model import JDModel, REFERENCE_TODAY
from .skill_taxonomy import map_skill, SkillMapping
from .company_taxonomy import (
    classify_company, career_company_types, is_product, is_consulting,
    CompanyType,
)

_REF_DATE = date.fromisoformat(REFERENCE_TODAY)

# Proficiency -> numeric factor. A skill at "expert" with 0 duration/endorsements
# still means little (honeypot tell), so proficiency alone is a mild multiplier.
_PROFICIENCY_FACTOR = {
    "beginner": 0.25,
    "intermediate": 0.55,
    "advanced": 0.85,
    "expert": 1.0,
}

# Title affinity buckets. The controlled vocabulary has 47 titles; we group
# them by relevance to a Senior AI Engineer role.
_TITLE_AFFINITY = {
    # Direct role titles -- strongest title signal.
    "senior ai engineer": 1.0,
    "ai engineer": 1.0,
    "lead ai engineer": 0.95,
    "ml engineer": 1.0,
    "machine learning engineer": 1.0,
    "senior machine learning engineer": 1.0,
    "staff machine learning engineer": 0.95,
    "applied ml engineer": 0.95,
    "search engineer": 0.95,
    "recommendation systems engineer": 1.0,
    "nlp engineer": 0.9,
    "senior nlp engineer": 0.95,
    "ai specialist": 0.85,
    "senior applied scientist": 0.85,
    # Adjacent-but-relevant data titles.
    "data scientist": 0.7,
    "senior data scientist": 0.8,
    "ai research engineer": 0.55,        # "research" -> watch for research-only
    "analytics engineer": 0.45,
    "senior software engineer (ml)": 0.7,
    "senior software engineer": 0.3,
    "software engineer": 0.25,
    "backend engineer": 0.2,
    "data engineer": 0.3,
    "senior data engineer": 0.35,
    "data analyst": 0.15,
    "junior ml engineer": 0.5,           # relevant but below the exp band
    "computer vision engineer": 0.25,    # wrong domain (CV)
    # Off-domain titles -- explicit negatives.
    "full stack developer": 0.1,
    "cloud engineer": 0.1,
    "devops engineer": 0.1,
    "java developer": 0.08,
    ".net developer": 0.05,
    "mobile developer": 0.05,
    "frontend engineer": 0.05,
    "qa engineer": 0.05,
    "business analyst": 0.02,
    "hr manager": 0.0,
    "mechanical engineer": 0.0,
    "accountant": 0.0,
    "project manager": 0.02,
    "customer support": 0.0,
    "operations manager": 0.0,
    "content writer": 0.0,
    "sales executive": 0.0,
    "civil engineer": 0.0,
    "graphic designer": 0.0,
    "marketing manager": 0.0,
}
_DEFAULT_TITLE_AFFINITY = 0.1


def _days_since(d_str: str) -> int:
    """Days between a date string and the reference 'today'. Large if stale."""
    try:
        return (_REF_DATE - date.fromisoformat(d_str)).days
    except (ValueError, TypeError):
        return 10_000  # unknown / unparseable -> treat as very stale


def _gauss(x: float, mu: float, sigma: float) -> float:
    """Unnormalized gaussian; used for the experience-band fit curve."""
    return math.exp(-0.5 * ((x - mu) / sigma) ** 2)


def _safe_log1p(x: float) -> float:
    try:
        return math.log1p(max(0.0, float(x)))
    except (ValueError, TypeError):
        return 0.0


def extract_features(candidate: Dict[str, Any], jd: JDModel) -> Dict[str, Any]:
    """Extract a feature record from one candidate dict.

    Returns a flat dict with all signals needed by scoring/trap/reasoning.
    """
    profile: Dict[str, Any] = candidate.get("profile", {}) or {}
    signals: Dict[str, Any] = candidate.get("redrob_signals", {}) or {}
    skills: List[Dict[str, Any]] = candidate.get("skills", []) or []
    career: List[Dict[str, Any]] = candidate.get("career_history", []) or []
    education: List[Dict[str, Any]] = candidate.get("education", []) or []

    f: Dict[str, Any] = {"candidate_id": candidate.get("candidate_id", "")}

    # -----------------------------------------------------------------
    # 1. TRUST-WEIGHTED SKILL SCORE (the anti-keyword-stuffer core)
    # -----------------------------------------------------------------
    # For each skill: contribution = concept_weight * proficiency
    #   * min(duration,48)/48  (cap so 4y+ = full credit)
    #   * (1 + log1p(endorsements))  (diminishing returns)
    #   * assessment_factor (1.0 if no assessment, else score/100,
    #      but only when the skill name is in the candidate's assessments)
    assessments: Dict[str, float] = signals.get("skill_assessment_scores", {}) or {}

    concept_mass: Dict[str, float] = {}   # concept -> accumulated trust-mass
    top_skills: List[Dict[str, Any]] = []  # for reasoning (name, prof, dur, end, contrib)
    n_ai_keywords_raw = 0                  # raw count of NLP/IR/LLM skills (trap surface)
    n_cv_speech = 0
    n_nlp_ir = 0
    n_expert_zero_dur = 0                  # honeypot tell
    n_expert = 0

    for s in skills:
        name = (s.get("name") or "").strip()
        if not name:
            continue
        nm_lower = name.lower()
        mapping: SkillMapping = map_skill(nm_lower)
        prof = _PROFICIENCY_FACTOR.get((s.get("proficiency") or "").lower(), 0.3)
        dur = float(s.get("duration_months") or 0)
        end = int(s.get("endorsements") or 0)
        dur_factor = min(dur, 48.0) / 48.0
        end_factor = 1.0 + _safe_log1p(end)

        # assessment factor: 1.0 neutral if no assessment for this skill.
        ass_factor = 1.0
        for ak, av in assessments.items():
            if ak.lower() == nm_lower:
                ass_factor = max(0.0, min(1.0, float(av) / 100.0))
                # assessments are strong evidence: give them up-weighted influence
                ass_factor = 0.5 + 0.5 * ass_factor  # [0.5, 1.0]
                break

        contrib = mapping.weight * prof * dur_factor * end_factor * ass_factor
        concept_mass[mapping.concept] = concept_mass.get(mapping.concept, 0.0) + contrib

        # domain tallies
        if mapping.domain == "nlp_ir":
            n_nlp_ir += 1
        elif mapping.domain == "cv_speech":
            n_cv_speech += 1
        # raw keyword count over the trap-relevant concepts
        if mapping.concept in {
            "embeddings_retrieval", "vector_db", "hybrid_search", "ranking_eval",
            "llm_app", "llm_finetuning", "ltr_models",
        }:
            n_ai_keywords_raw += 1

        # honeypot tells
        if (s.get("proficiency") or "").lower() == "expert":
            n_expert += 1
            if dur == 0:
                n_expert_zero_dur += 1

        top_skills.append({
            "name": name, "proficiency": s.get("proficiency", ""),
            "duration_months": dur, "endorsements": end,
            "concept": mapping.concept, "weight": mapping.weight,
            "contrib": contrib,
        })

    # Aggregate per-concept mass into a single skill_score in [0,1].
    # We sum must-have and nice-to-have concept masses with saturation.
    def _concept_score(concepts: Dict[str, float]) -> float:
        total = 0.0
        for concept, weight in concepts.items():
            mass = concept_mass.get(concept, 0.0)
            # saturate each concept so one over-endorsed skill can't dominate
            sat = mass / (mass + 3.0)  # -> 0.5 at mass=3, 0.75 at mass=9
            total += weight * sat
        return total

    must_score = _concept_score(jd.must_have_concepts)   # weight sum ~ 4.5
    nice_score = _concept_score(jd.nice_to_have_concepts)  # weight sum ~ 2.6
    # Normalize by the max possible (sum of weights) for a comparable [0,1].
    must_norm = must_score / sum(jd.must_have_concepts.values())
    nice_norm = nice_score / sum(jd.nice_to_have_concepts.values())

    f["skill_must_score"] = must_norm
    f["skill_nice_score"] = nice_norm
    f["n_ai_keywords_raw"] = n_ai_keywords_raw
    f["n_nlp_ir_skills"] = n_nlp_ir
    f["n_cv_speech_skills"] = n_cv_speech
    f["n_expert_skills"] = n_expert
    f["n_expert_zero_duration"] = n_expert_zero_dur
    f["top_skills"] = sorted(top_skills, key=lambda x: x["contrib"], reverse=True)[:6]

    # -----------------------------------------------------------------
    # 2. CAREER-ROLE AFFINITY (evidence of shipped systems)
    # -----------------------------------------------------------------
    # Read career_history descriptions + titles for shipped-system evidence,
    # weighted by company type. This is INDEPENDENT of the skills list, so
    # it survives keyword-stuffer traps and catches the JD's "Tier 5 who
    # built a recommendation system at a product company" case.
    shipped_hits = 0
    shipped_at_product = 0
    career_types = career_company_types(career)
    f["career_company_types"] = [t.value for t in career_types]
    n_product_roles = sum(1 for t in career_types if is_product(t))
    n_consulting_roles = sum(1 for t in career_types if is_consulting(t))
    f["n_product_roles"] = n_product_roles
    f["n_consulting_roles"] = n_consulting_roles
    f["career_all_consulting"] = (len(career_types) > 0 and n_consulting_roles == len(career_types))
    f["career_all_consulting_long"] = (
        f["career_all_consulting"] and sum(c.get("duration_months", 0) for c in career) >= 60
    )

    total_career_months = 0
    career_text = []
    for c, ctype in zip(career, career_types):
        desc = (c.get("description") or "").lower()
        title = (c.get("title") or "").lower()
        total_career_months += int(c.get("duration_months") or 0)
        career_text.append(f"{title} {desc}")
        for cue in jd.shipped_evidence_cues:
            if cue in desc or cue in title:
                shipped_hits += 1
                if is_product(ctype):
                    shipped_at_product += 1
                break  # one cue per role max (avoid one verbose description dominating)
    # saturate
    f["shipped_hits"] = shipped_hits
    f["shipped_at_product"] = shipped_at_product
    f["career_shipped_score"] = (shipped_at_product / (shipped_at_product + 2.0)) * 0.7 + \
                                (shipped_hits / (shipped_hits + 3.0)) * 0.3
    f["total_career_months"] = total_career_months

    # -----------------------------------------------------------------
    # 3. COMPANY TYPE (current)
    # -----------------------------------------------------------------
    cur_company = profile.get("current_company", "")
    cur_ctype = classify_company(cur_company)
    f["current_company_type"] = cur_ctype.value
    f["current_company"] = cur_company
    f["current_company_is_ai"] = (cur_ctype == CompanyType.PRODUCT_AI)
    # Career product ratio
    n_roles = max(1, len(career_types))
    f["career_product_ratio"] = n_product_roles / n_roles

    # -----------------------------------------------------------------
    # 4. EXPERIENCE FIT
    # -----------------------------------------------------------------
    yoe = float(profile.get("years_of_experience") or 0)
    f["years_of_experience"] = yoe
    # gaussian peaked at the JD's ideal midpoint, soft tails
    mu = (jd.exp_ideal_min + jd.exp_ideal_max) / 2.0  # 7.0
    f["exp_fit"] = _gauss(yoe, mu, 2.6)
    # career-duration vs stated YOE consistency (honeypot tell handled in traps)
    f["yoe_implied_months"] = yoe * 12.0

    # -----------------------------------------------------------------
    # 5. DOMAIN (NLP/IR vs CV/speech/robotics)
    # -----------------------------------------------------------------
    # Scan summary + headline + career text for domain cues.
    blob = " ".join([
        (profile.get("summary") or "").lower(),
        (profile.get("headline") or "").lower(),
    ] + career_text)
    nlp_ir_cues = sum(1 for c in jd.nlp_ir_cues if c in blob)
    non_nlp_cues = sum(1 for c in jd.non_nlp_domains if c in blob)
    f["nlp_ir_cue_hits"] = nlp_ir_cues
    f["non_nlp_cue_hits"] = non_nlp_cues
    f["nlp_ir_dominant"] = n_nlp_ir > 0 or nlp_ir_cues >= 1
    f["cv_speech_dominant"] = (non_nlp_cues >= 2 and nlp_ir_cues == 0 and n_nlp_ir == 0)

    # -----------------------------------------------------------------
    # 6. LOCATION
    # -----------------------------------------------------------------
    loc = (profile.get("location") or "").lower()
    country = (profile.get("country") or "").lower()
    f["location"] = profile.get("location", "")
    f["country"] = profile.get("country", "")
    f["in_target_location"] = any(t in loc for t in jd.target_locations)
    f["in_india"] = ("india" in country) or f["in_target_location"]
    f["willing_to_relocate"] = bool(signals.get("willing_to_relocate", False))

    # -----------------------------------------------------------------
    # 7. AVAILABILITY / BEHAVIORAL SIGNALS
    # -----------------------------------------------------------------
    f["last_active_date"] = signals.get("last_active_date", "")
    f["days_since_active"] = _days_since(signals.get("last_active_date", ""))
    f["signup_date"] = signals.get("signup_date", "")
    f["open_to_work"] = bool(signals.get("open_to_work_flag", False))
    f["recruiter_response_rate"] = float(signals.get("recruiter_response_rate") or 0.0)
    f["avg_response_time_hours"] = float(signals.get("avg_response_time_hours") or 0.0)
    f["notice_period_days"] = int(signals.get("notice_period_days") or 0)
    f["applications_submitted_30d"] = int(signals.get("applications_submitted_30d") or 0)
    f["profile_views_received_30d"] = int(signals.get("profile_views_received_30d") or 0)
    f["saved_by_recruiters_30d"] = int(signals.get("saved_by_recruiters_30d") or 0)
    f["search_appearance_30d"] = int(signals.get("search_appearance_30d") or 0)
    f["interview_completion_rate"] = float(signals.get("interview_completion_rate") or 0.0)
    oar = signals.get("offer_acceptance_rate", -1)
    f["offer_acceptance_rate"] = float(oar) if oar is not None else -1.0
    f["github_activity_score"] = float(signals.get("github_activity_score") or -1)
    f["profile_completeness_score"] = float(signals.get("profile_completeness_score") or 0.0)
    f["connection_count"] = int(signals.get("connection_count") or 0)
    f["endorsements_received"] = int(signals.get("endorsements_received") or 0)
    f["verified_email"] = bool(signals.get("verified_email", False))
    f["verified_phone"] = bool(signals.get("verified_phone", False))
    f["linkedin_connected"] = bool(signals.get("linkedin_connected", False))

    # -----------------------------------------------------------------
    # 8. TITLE AFFINITY
    # -----------------------------------------------------------------
    title = (profile.get("current_title") or "").lower()
    f["current_title"] = profile.get("current_title", "")
    f["title_affinity"] = _TITLE_AFFINITY.get(title, _DEFAULT_TITLE_AFFINITY)
    f["is_technical_title"] = f["title_affinity"] >= 0.2

    # -----------------------------------------------------------------
    # 9. EDUCATION (mild signal)
    # -----------------------------------------------------------------
    f["education"] = education
    f["has_tier1"] = any((e.get("tier") == "tier_1") for e in education)

    # stash profile bits reasoning needs
    f["headline"] = profile.get("headline", "")
    f["summary"] = profile.get("summary", "")
    f["current_industry"] = profile.get("current_industry", "")
    f["current_company_size"] = profile.get("current_company_size", "")

    # raw salary expectation (for reasoning only)
    sal = signals.get("expected_salary_range_inr_lpa", {}) or {}
    f["salary_min_lpa"] = float(sal.get("min") or 0)
    f["salary_max_lpa"] = float(sal.get("max") or 0)
    f["preferred_work_mode"] = signals.get("preferred_work_mode", "")

    return f
