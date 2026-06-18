"""Trap detection: identifies seeded adversarial candidates.

The challenge seeds four kinds of traps. Each detector returns a structured
TrapResult so scoring can apply the right penalty (or force tier 0 for
honeypots) and reasoning can explain *why* a candidate was penalized --
which is itself a Stage-4 evaluation criterion ("honest concerns").

Detectors
---------
1. HONEYPOT          -> force score 0 (these are ground-truth tier 0 and the
                        >10% top-100 rule disqualifies the submission).
                        Subtly impossible/inconsistent profiles.
2. KEYWORD_STUFFER   -> heavy multiplicative penalty. Non-technical title
                        but the skills list is stuffed with AI keywords.
3. BEHAVIORAL_TWIN   -> heavy availability penalty. Great on paper, but dead
                        on the platform (stale + low response).
4. CONSULTING_ONLY   -> disqualifier per the JD when the ENTIRE career is
                        IT-services firms.
5. CONSISTENCY       -> internal inconsistency signals (subset of honeypot
                        tells, but we surface them independently so reasoning
                        can flag "concerns" even when not severe enough to
                        zero the candidate).

Thresholds were calibrated against the full 100K pool (see data analysis):
  - ~64 candidates have >=8 "expert" skills; only honeypots stack expert+0dur.
  - "expert with 0 duration AND <3 endorsements" is a rare, sharp tell
    (60 such skill-rows vs ~1183 legit expert rows).
  - career-duration exceeding stated YOE by >=18 months is anomalous.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Any, List

from .company_taxonomy import is_consulting


@dataclass
class TrapResult:
    is_honeypot: bool = False                 # force tier 0
    honeypot_reasons: List[str] = field(default_factory=list)
    keyword_stuffer: bool = False             # heavy skill-score penalty
    behavioral_twin: bool = False             # heavy availability penalty
    consulting_only: bool = False             # JD disqualifier
    consistency_concerns: List[str] = field(default_factory=list)  # soft flags
    score_multiplier: float = 1.0             # product of all penalties

    def apply_penalty(self, mult: float) -> None:
        self.score_multiplier *= max(0.0, min(1.0, mult))


def detect_traps(f: Dict[str, Any]) -> TrapResult:
    """Run all trap detectors on a feature record. Returns TrapResult."""
    res = TrapResult()

    # -----------------------------------------------------------------
    # 1. HONEYPOT (force tier 0)
    # -----------------------------------------------------------------
    # Signal A: many "expert" skills with ZERO duration. A real expert has
    # months of use; stacking expert+0mo is the classic fabricated-profile tell.
    n_expert0 = f.get("n_expert_zero_duration", 0)
    if n_expert0 >= 3:
        res.is_honeypot = True
        res.honeypot_reasons.append(
            f"{n_expert0} skills marked 'expert' with 0 months of use"
        )

    # Signal B: career_history duration vastly exceeds stated years_of_experience.
    # Impossibly long careers are a seeded inconsistency.
    total_months = f.get("total_career_months", 0)
    yoe_months = f.get("yoe_implied_months", 0)
    if total_months > yoe_months + 18 and yoe_months > 0:
        # only flag as a hard honeypot when the gap is large (>=2 extra years)
        if total_months > yoe_months + 24:
            res.is_honeypot = True
            res.honeypot_reasons.append(
                f"career history ({total_months//12}y) far exceeds stated "
                f"experience ({yoe_months/12:.1f}y)"
            )
        else:
            res.consistency_concerns.append(
                f"career history slightly longer than stated experience"
            )

    # Signal C: absurd number of "expert" skills (the pool has only ~64 such
    # candidates; real seniors rarely claim 10+ expertises).
    n_expert = f.get("n_expert_skills", 0)
    if n_expert >= 9:
        res.is_honeypot = True
        res.honeypot_reasons.append(f"{n_expert} skills claimed at 'expert' level")

    # -----------------------------------------------------------------
    # 2. KEYWORD STUFFER
    # -----------------------------------------------------------------
    # Definition: non-technical current title BUT many AI/IR keywords in the
    # skills list. The trap: their skills look perfect but they've never done
    # the job. We catch this by comparing raw keyword count against the
    # *trust-weighted* skill score -- a stuffer has high raw count, low trust.
    n_ai_raw = f.get("n_ai_keywords_raw", 0)
    skill_must = f.get("skill_must_score", 0.0)
    title_aff = f.get("title_affinity", 0.0)
    is_tech_title = f.get("is_technical_title", False)
    if (not is_tech_title) and n_ai_raw >= 5 and skill_must < 0.18:
        res.keyword_stuffer = True
        res.apply_penalty(0.05)  # near-total: skill score is unreliable
        res.consistency_concerns.append(
            "non-technical title with many AI keywords listed but little "
            "demonstrated depth (possible keyword stuffing)"
        )
    elif (not is_tech_title) and n_ai_raw >= 6:
        # title isn't AI but they list lots of AI skills -- at least flag it
        res.consistency_concerns.append(
            "current title is non-technical despite AI skills listed"
        )

    # -----------------------------------------------------------------
    # 3. BEHAVIORAL TWIN
    # -----------------------------------------------------------------
    # Great profile, dead candidate. Stale + unresponsive = not actually
    # hireable, per the JD ("not actually available").
    days_inactive = f.get("days_since_active", 10_000)
    resp_rate = f.get("recruiter_response_rate", 0.0)
    open_to_work = f.get("open_to_work", False)
    if days_inactive > 150 and resp_rate < 0.20 and not open_to_work:
        res.behavioral_twin = True
        res.consistency_concerns.append(
            f"inactive {days_inactive}d with {resp_rate:.0%} recruiter response"
        )
    elif days_inactive > 120 and resp_rate < 0.15:
        res.behavioral_twin = True
        res.consistency_concerns.append(
            f"inactive {days_inactive}d with {resp_rate:.0%} response rate"
        )

    # -----------------------------------------------------------------
    # 4. CONSULTING-ONLY CAREER (JD disqualifier)
    # -----------------------------------------------------------------
    if f.get("career_all_consulting_long", False):
        res.consulting_only = True
        res.apply_penalty(0.15)  # severe: JD explicitly excludes this profile
        res.consistency_concerns.append(
            "entire career in IT-services/consulting firms (JD excludes this)"
        )

    # -----------------------------------------------------------------
    # 5. CV/SPEECH/ROBOTICS WITHOUT NLP/IR (JD disqualifier-adjacent)
    # -----------------------------------------------------------------
    if f.get("cv_speech_dominant", False):
        res.apply_penalty(0.5)
        res.consistency_concerns.append(
            "background is computer vision/speech with no NLP/IR exposure"
        )

    # -----------------------------------------------------------------
    # 6. SOFT CONSISTENCY FLAGS (for reasoning honesty, not penalties)
    # -----------------------------------------------------------------
    notice = f.get("notice_period_days", 0)
    if notice > 120:
        res.consistency_concerns.append(f"long {notice}d notice period")
    elif notice > 90:
        res.consistency_concerns.append(f"{notice}d notice period (above ideal)")

    if f.get("github_activity_score", -1) == -1 and f.get("title_affinity", 0) >= 0.7:
        # an AI engineer with no GitHub is mildly worth noting, not penalizing
        res.consistency_concerns.append("no GitHub linked")

    return res
