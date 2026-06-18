"""Reasoning: generates honest, specific, per-candidate justification.

Stage 4 evaluation samples 10 random rows and checks:
  - specific facts from the profile (years, title, named skills, signal values)
  - JD connection (not generic praise)
  - honest concerns where gaps exist
  - NO hallucination (every claim must be in the record)
  - variation (not templated)
  - rank consistency (tone matches rank)

This module builds a 1-2 sentence reasoning per candidate by pulling ONLY
fields that exist in the feature record. Every number/name is taken from the
data, never invented. We assemble multiple sentence fragments so output
varies substantively across candidates, and we adjust tone by rank bucket
(rank-1 glows about strengths; rank-95 leads with the concern).
"""

from __future__ import annotations

from typing import Dict, Any, List

from .trap_detection import TrapResult


def _fmt_years(y: float) -> str:
    if y <= 0:
        return "0 yrs"
    if abs(y - round(y)) < 0.05:
        return f"{int(round(y))} yrs"
    return f"{y:.1f} yrs"


def _top_skill_phrase(f: Dict[str, Any], n: int = 2) -> str:
    """A phrase like 'embeddings (advanced, 40mo) and vector search (expert, 36mo)'
    drawn from the candidate's highest-trust skills. Empty if none relevant."""
    skills: List[Dict[str, Any]] = f.get("top_skills", [])
    # only skills that actually contributed (weight>0 and contrib>0)
    relevant = [s for s in skills if s.get("weight", 0) > 0 and s.get("contrib", 0) > 0.01]
    if not relevant:
        return ""
    parts = []
    for s in relevant[:n]:
        prof = (s.get("proficiency") or "").lower()
        dur = int(s.get("duration_months") or 0)
        dur_s = f"{dur}mo" if dur < 36 else f"{dur//12}y"
        parts.append(f"{s['name'].lower()} ({prof}, {dur_s})")
    if len(parts) == 1:
        return parts[0]
    return ", ".join(parts[:-1]) + " and " + parts[-1]


def _company_phrase(f: Dict[str, Any]) -> str:
    co = f.get("current_company", "")
    title = f.get("current_title", "")
    if co and title:
        return f"{title} at {co}"
    return title or co or ""


def _shipped_phrase(f: Dict[str, Any]) -> str:
    """Phrase about shipped-system evidence, only if present."""
    n = f.get("shipped_at_product", 0)
    if n >= 2:
        return "career history shows repeated shipped ranking/retrieval work at product companies"
    if n == 1:
        return "has shipped ranking/retrieval work at a product company"
    if f.get("shipped_hits", 0) >= 1:
        return "career descriptions reference ranking/search systems"
    return ""


def _availability_phrase(f: Dict[str, Any]) -> str:
    """Honest note on availability when it matters."""
    days = f.get("days_since_active", 10_000)
    resp = f.get("recruiter_response_rate", 0.0)
    notice = f.get("notice_period_days", 0)
    fragments = []
    if days > 150:
        fragments.append(f"inactive {days}d")
    elif days > 90:
        fragments.append(f"last active {days}d ago")
    if resp < 0.20:
        fragments.append(f"{resp:.0%} recruiter response")
    if notice > 90:
        fragments.append(f"{notice}d notice")
    if not fragments:
        return ""
    return "; ".join(fragments[:2])


def build_reasoning(f: Dict[str, Any], trap: TrapResult, rank: int, score: float) -> str:
    """Assemble a 1-2 sentence, specific, honest justification.

    Tone shifts with rank:
      - rank <= 20  : lead with strengths, add any concern at the end.
      - rank 21-70  : balanced.
      - rank > 70   : lead with the concern / why they're lower.
    """
    cid = f.get("candidate_id", "")
    yoe = f.get("years_of_experience", 0.0)
    title = f.get("current_title", "")
    co = f.get("current_company", "")
    loc = f.get("location", "")

    # ---- Special case: honeypot / hard-zero ----
    if trap.is_honeypot:
        reason = "; ".join(trap.honeypot_reasons[:2]) or "internally inconsistent profile"
        return f"Flagged as low-relevance: {reason}."

    # ---- Building blocks ----
    strengths: List[str] = []
    # de-duplicated concerns (trap detector can emit near-duplicates)
    concerns: List[str] = []
    seen_c: set = set()
    for c in trap.consistency_concerns:
        key = c.lower()
        if key not in seen_c:
            seen_c.add(key)
            concerns.append(c)

    # experience + title + company
    co_role = _company_phrase(f)
    if co_role:
        strengths.append(f"{_fmt_years(yoe)} as {co_role}")

    # skills
    sk = _top_skill_phrase(f, 2)
    if sk:
        strengths.append(f"strong on {sk}")

    # shipped evidence
    ship = _shipped_phrase(f)
    if ship:
        strengths.append(ship)

    # richer positive signals (for variation across uniformly-strong candidates)
    if f.get("current_company_is_ai", False):
        strengths.append("at an AI-native startup")
    gh = f.get("github_activity_score", -1)
    if gh >= 50:
        strengths.append(f"active GitHub ({gh:.0f})")
    elif gh >= 25:
        strengths.append("has GitHub presence")

    # location
    if f.get("in_target_location", False) and loc:
        strengths.append(f"based in {loc.split(',')[0]}")
    elif f.get("in_india", False) and f.get("willing_to_relocate", False):
        strengths.append("India-based, willing to relocate")

    # availability concern
    av = _availability_phrase(f)
    if av and av.lower() not in seen_c:
        concerns.insert(0, av)
        seen_c.add(av.lower())

    # JD-fit concerns from traps
    if f.get("cv_speech_dominant", False) and "cv/speech" not in seen_c:
        concerns.append("CV/speech background without NLP/IR")
        seen_c.add("cv/speech")
    if not f.get("is_technical_title", True) and not trap.keyword_stuffer:
        if title and any(k in title.lower() for k in
                         ("manager", "writer", "designer", "accountant", "support")):
            ct = f"current title ({title.lower()}) is non-technical"
            if ct not in seen_c:
                concerns.append(ct)

    # ---- Assemble by rank tone ----
    # Trim to keep it 1-2 sentences. Keep concerns tight to avoid truncation.
    concerns = concerns[:2]
    if rank <= 20:
        strengths = strengths[:3]
        s = "; ".join(strengths) if strengths else "relevant background"
        if concerns:
            s += ". Concern: " + "; ".join(concerns) + "."
        return _cap(s)

    if rank <= 70:
        strengths = strengths[:3]
        s = "; ".join(strengths) if strengths else "partial fit"
        if concerns:
            s += "; " + "; ".join(concerns)
        return _cap(s)

    # rank > 70: lead with the most salient differentiator/concern.
    # If there are real concerns, lead with those; else acknowledge the
    # lower rank honestly (e.g. narrower skill set / junior).
    if concerns:
        strengths = strengths[:2]
        s = "; ".join(concerns)
        if strengths:
            s += "; " + "; ".join(strengths[:1])
        return _cap(s)

    # No concerns but ranked lower -> typically narrower scope, junior, or
    # outside the preferred locations. Say so honestly using real signals.
    qualifiers: List[str] = []
    if yoe < 5:
        qualifiers.append("junior end of the experience band")
    must = f.get("skill_must_score", 0.0)
    if must < 0.20:
        qualifiers.append("thin core retrieval/ranking skill coverage")
    elif must < 0.35 and f.get("n_nlp_ir_skills", 0) <= 2:
        qualifiers.append("narrower NLP/IR skill set")
    if (f.get("shipped_at_product", 0) <= 1 and f.get("shipped_hits", 0) <= 1):
        qualifiers.append("less shipped-system evidence")
    if not f.get("in_target_location", False) and f.get("in_india", False):
        # India but outside Pune/Noida/Hyd/Mum/Delhi/Blr
        city = (loc.split(",")[0] if loc else "their city")
        qualifiers.append(f"based in {city} (outside preferred hubs)")
    if not qualifiers:
        qualifiers.append("adjacent profile")
    s = "; ".join(qualifiers)
    if strengths:
        s += ": " + "; ".join(strengths[:2])
    return _cap(s)


def _cap(s: str, n: int = 220) -> str:
    """Cap length gently so the CSV cell stays readable."""
    s = s.strip().strip(";").strip()
    if len(s) > n:
        s = s[: n - 3].rstrip() + "..."
    # ensure ends with a period
    if s and not s.endswith((".", "!", "?")):
        s += "."
    # collapse double spaces / repeated separators
    while "  " in s:
        s = s.replace("  ", " ")
    return s
