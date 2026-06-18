"""Test that synthetic trap profiles are correctly caught by trap_detection.

We construct minimal fake candidates that exhibit each trap pattern and
verify the detector flags them as expected. These guard against regressions
in the thresholds that protect the top-100.
"""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from ranker.jd_model import JDModel
from ranker.features import extract_features
from ranker.trap_detection import detect_traps
from ranker.scoring import score_candidate

JD = JDModel.default()


def _candidate(**overrides):
    """A baseline legitimate AI-engineer candidate. Overrides mutate fields."""
    base = {
        "candidate_id": "CAND_TEST",
        "profile": {
            "current_title": "Senior AI Engineer",
            "current_company": "Swiggy",
            "current_company_size": "1000+",
            "current_industry": "Consumer Tech",
            "years_of_experience": 7,
            "location": "Pune, Maharashtra",
            "country": "India",
            "headline": "AI Engineer",
            "summary": "Building retrieval and ranking systems.",
        },
        "skills": [
            {"name": "embeddings", "proficiency": "expert", "duration_months": 48, "endorsements": 30},
            {"name": "pinecone", "proficiency": "advanced", "duration_months": 36, "endorsements": 12},
            {"name": "elasticsearch", "proficiency": "advanced", "duration_months": 40, "endorsements": 10},
            {"name": "python", "proficiency": "expert", "duration_months": 84, "endorsements": 40},
        ],
        "career_history": [
            {"company": "Swiggy", "title": "Senior AI Engineer", "duration_months": 48,
             "industry": "Consumer Tech", "description": "Built ranking and retrieval systems for search."},
            {"company": "Flipkart", "title": "ML Engineer", "duration_months": 36,
             "industry": "E-commerce", "description": "Recommendation systems and embeddings."},
        ],
        "education": [{"institution": "IIT Bombay", "degree": "B.Tech", "start_year": 2012, "end_year": 2016}],
        "redrob_signals": {
            "last_active_date": "2026-05-20",
            "signup_date": "2022-01-10",
            "open_to_work_flag": True,
            "recruiter_response_rate": 0.7,
            "avg_response_time_hours": 12,
            "notice_period_days": 30,
            "applications_submitted_30d": 3,
            "profile_views_received_30d": 50,
            "saved_by_recruiters_30d": 10,
            "search_appearance_30d": 100,
            "interview_completion_rate": 0.8,
            "offer_acceptance_rate": 0.5,
            "github_activity_score": 60,
            "profile_completeness_score": 0.9,
            "connection_count": 500,
            "endorsements_received": 100,
            "verified_email": True,
            "verified_phone": True,
            "linkedin_connected": True,
            "willing_to_relocate": True,
            "skill_assessment_scores": {"embeddings": 90, "python": 95},
            "preferred_work_mode": "hybrid",
            "expected_salary_range_inr_lpa": {"min": 40, "max": 60},
        },
    }
    # deep-ish merge of overrides
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            base[k].update(v)
        else:
            base[k] = v
    return base


def _score(cand):
    f = extract_features(cand, JD)
    trap = detect_traps(f)
    score, _ = score_candidate(f, JD, trap)
    return f, trap, score


def test_baseline_legitimate_scores_high():
    """A clean, on-target candidate should score well and pass no traps."""
    _, trap, score = _score(_candidate())
    assert not trap.is_honeypot
    assert not trap.keyword_stuffer
    assert not trap.behavioral_twin
    assert not trap.consulting_only
    assert score > 0.5, f"legitimate candidate scored too low: {score}"


def test_honeypot_expert_zero_duration():
    """Expert skills with 0 months => honeypot => score 0."""
    skills = [
        {"name": s, "proficiency": "expert", "duration_months": 0, "endorsements": 0}
        for s in ["rag", "langchain", "pinecone", "embeddings", "vector search"]
    ]
    cand = _candidate(skills=skills)
    _, trap, score = _score(cand)
    assert trap.is_honeypot, "expert+0mo not flagged as honeypot"
    assert score == 0.0


def test_honeypot_career_duration_exceeds_yoe():
    """Career history far exceeding stated YOE => honeypot."""
    # 6 years claimed, but 20 years of career history
    career = [
        {"company": "Swiggy", "title": "AI Engineer", "duration_months": 120,
         "industry": "Tech", "description": "ranking systems"},
        {"company": "Flipkart", "title": "ML Engineer", "duration_months": 120,
         "industry": "Tech", "description": "retrieval"},
    ]
    cand = _candidate(profile={"years_of_experience": 6}, career_history=career)
    _, trap, score = _score(cand)
    assert trap.is_honeypot, "career>>yoe not flagged"
    assert score == 0.0


def test_keyword_stuffer():
    """Non-technical title + many AI keywords + low trust => penalized."""
    skills = [
        {"name": s, "proficiency": "beginner", "duration_months": 0, "endorsements": 0}
        for s in ["rag", "langchain", "pinecone", "embeddings", "llms", "prompt engineering"]
    ]
    cand = _candidate(
        profile={"current_title": "HR Manager", "current_company": "Acme Corp"},
        skills=skills,
    )
    f, trap, score = _score(cand)
    assert trap.keyword_stuffer, "keyword stuffer not flagged"
    assert trap.score_multiplier <= 0.1


def test_behavioral_twin():
    """Strong title but inactive + unresponsive => behavioral twin."""
    cand = _candidate(
        redrob_signals={
            "last_active_date": "2025-09-01",  # ~9 months stale
            "recruiter_response_rate": 0.10,
            "open_to_work_flag": False,
        }
    )
    _, trap, score = _score(cand)
    assert trap.behavioral_twin, "behavioral twin not flagged"


def test_consulting_only_career():
    """Entire career in IT-services => consulting-only penalty."""
    career = [
        {"company": "TCS", "title": "ML Engineer", "duration_months": 40,
         "industry": "IT Services", "description": "NLP work"},
        {"company": "Infosys", "title": "AI Engineer", "duration_months": 32,
         "industry": "IT Services", "description": "ranking"},
    ]
    cand = _candidate(
        profile={"current_company": "Wipro", "current_title": "AI Engineer"},
        career_history=career,
    )
    _, trap, score = _score(cand)
    assert trap.consulting_only, "consulting-only career not flagged"
    assert trap.score_multiplier <= 0.2


def test_cv_speech_without_nlp():
    """CV/speech domain with no NLP/IR => penalty."""
    cand = _candidate(
        profile={
            "current_title": "Computer Vision Engineer",
            "summary": "computer vision, object detection, image classification",
        },
        skills=[
            {"name": "computer vision", "proficiency": "expert", "duration_months": 60, "endorsements": 20},
            {"name": "opencv", "proficiency": "advanced", "duration_months": 48, "endorsements": 10},
            {"name": "yolo", "proficiency": "advanced", "duration_months": 36, "endorsements": 8},
        ],
        career_history=[
            {"company": "Wayne Enterprises", "title": "CV Engineer", "duration_months": 60,
             "industry": "Tech", "description": "object detection and image classification"},
        ],
    )
    _, trap, score = _score(cand)
    assert trap.score_multiplier <= 0.6, "CV/speech penalty not applied"


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    for fn in fns:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"  FAIL  {fn.__name__}: {e}")
            sys.exit(1)
    print(f"\n{passed}/{len(fns)} tests passed.")
