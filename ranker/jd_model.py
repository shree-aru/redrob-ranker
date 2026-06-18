"""JD model: a structured representation of what the role *actually* needs.

This is the "actually understand the role" requirement. We parse the job
description once into a structured role model and cache it as JSON so the
ranking step can load it in milliseconds (the 5-min budget is for ranking,
not for re-reading the JD).

The JD is unusually explicit: it states disqualifiers, an ideal experience
band, target locations, and a notice-period preference. We capture all of
that here so the ranker can apply them as interpretable rules.

The ground truth ("reference today") for the synthetic dataset is ~2026-05-27
(the max last_active_date observed in the pool). We use 2026-05-27 as the
reference date so "days inactive" is computed correctly.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Set

# Reference "today" in the synthetic dataset (max last_active_date in the pool).
# Used to compute recency of last_active_date / signup_date.
REFERENCE_TODAY = "2026-05-27"


@dataclass
class JDModel:
    role_title: str = "Senior AI Engineer - Founding Team"
    company: str = "Redrob AI"
    stage: str = "Series A AI-native talent intelligence platform"

    # ---- Experience band -------------------------------------------------
    # JD: "5-9 years". Wider soft band where we still give decent credit.
    exp_ideal_min: float = 5.0
    exp_ideal_max: float = 9.0
    exp_hard_min: float = 3.0   # below this is too junior unless other signals are exceptional
    exp_hard_max: float = 14.0  # above this drifts into "architect/management only" territory

    # ---- Must-have concepts (core IR / ranking / retrieval) ---------------
    # These are the things the JD says you "absolutely need". Each maps to one
    # or more skills in the controlled vocabulary. The ranker's skill_taxonomy
    # owns the skill->concept mapping; this list is the set of concepts that
    # matter and their relative weight.
    must_have_concepts: Dict[str, float] = field(default_factory=lambda: {
        "embeddings_retrieval": 1.0,   # sentence-transformers / embeddings / semantic search
        "vector_db": 1.0,              # pinecone / faiss / qdrant / weaviate / milvus / pgvector
        "hybrid_search": 0.9,          # elasticsearch / opensearch / bm25 / search
        "ranking_eval": 0.9,           # learning to rank / ranking / information retrieval
        "strong_python": 0.7,          # python (the JD is explicit: "Strong Python")
    })

    # ---- Nice-to-have concepts ------------------------------------------
    nice_to_have_concepts: Dict[str, float] = field(default_factory=lambda: {
        "llm_finetuning": 0.6,         # lora / qlora / peft / fine-tuning llms
        "ltr_models": 0.6,             # learning to rank (xgboost/neural)
        "hrtech_exposure": 0.3,        # recruiting/marketplace domain
        "distributed": 0.3,            # large-scale inference
        "oss_contributions": 0.3,      # open-source ML
        "llm_app": 0.5,               # rag / langchain / llms (as a plus, not the core)
    })

    # ---- Hard disqualifiers (JD "things we explicitly do NOT want") ------
    # These become multiplicative penalties, not instant zeros, except where
    # the JD is absolute ("we will not move forward"):
    #   - pure-research-only (no production deployment)
    #   - consulting-only career (TCS/Infosys/Wipro/...)
    disqualifier_concepts: List[str] = field(default_factory=lambda: [
        "research_only",
        "consulting_only_career",
        "recent_llmchain_only",   # <12mo LangChain, no pre-LLM-era ML
        "no_recent_prod_code",    # architect/tech-lead only, no code in 18mo
        "cv_speech_robotics_only",
    ])

    # ---- Location --------------------------------------------------------
    # JD: Pune/Noida preferred; Hyderabad, Pune, Mumbai, Delhi NCR welcome.
    # Outside India: case-by-case, no visa sponsorship.
    target_locations: List[str] = field(default_factory=lambda: [
        "pune", "noida", "hyderabad", "mumbai", "delhi", "gurgaon",
        "bangalore", "bengaluru",
    ])
    india_country: str = "India"

    # ---- Notice period ---------------------------------------------------
    # JD: sub-30 ideal, can buy out to 30, 30+ still in scope but higher bar.
    notice_ideal_max: int = 30
    notice_acceptable_max: int = 60
    notice_hard_max: int = 120  # beyond this is a real concern

    # ---- Shipped-system evidence cues -----------------------------------
    # Words in career_history descriptions that indicate the candidate has
    # actually *built and shipped* a ranking/search/recommendation system --
    # the JD's most important "reading between the lines" signal, independent
    # of the skills list (which is the trap surface).
    shipped_evidence_cues: List[str] = field(default_factory=lambda: [
        "ranking", "ranked", "ranker", "retrieval", "retrieved", "retrieve",
        "recommendation", "recommender", "search", "discovery", "relevance",
        "embedding", "vector", "ndcg", "mrr", "map", "precision", "recall",
        "a/b test", "ab test", "online metric", "offline metric", "hybrid search",
        "shipped", "deployed", "production", "served", "inference", "index",
        "retrieval quality", "click-through", "ctr", "conversion",
    ])

    # ---- NLP/IR domain cues (to reward and to counter CV/speech/robotics) -
    nlp_ir_cues: List[str] = field(default_factory=lambda: [
        "nlp", "natural language", "retrieval", "search", "ranking",
        "recommendation", "language model", "embedding", "semantic",
        "information retrieval", "text",
    ])
    non_nlp_domains: List[str] = field(default_factory=lambda: [
        "computer vision", "image", "object detection", "opencv", "yolo",
        "speech", "asr", "tts", "voice", "robotics", "cnn", "gan", "diffusion",
        "video",
    ])

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def default(cls) -> "JDModel":
        return cls()


def build_jd_model() -> JDModel:
    """Construct the JD model.

    The JD is a fixed, hand-encoded representation of
    job_description.docx. We encode it directly (rather than parsing free
    text with an LLM at runtime) because:
      (a) the JD is static for the whole competition,
      (b) it must run offline with no network in the ranking sandbox,
      (c) a hand-encoded rubric is exactly what we can defend in the
          Stage 5 interview ("here is what the JD asks for, here is how
          we score it").
    The source JD text is included in the repo (../job_description.docx)
    and the README documents how each field maps to a JD passage.
    """
    return JDModel.default()


def load_or_build(cache_path: Path) -> JDModel:
    """Load the JD model from cache, or build and cache it.

    The cache is a committed artifact (data/jd_model.json) so the ranking
    step never needs to re-derive it.
    """
    if cache_path.exists():
        with open(cache_path, "r", encoding="utf-8") as f:
            return JDModel(**json.load(f))
    model = build_jd_model()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(model.to_dict(), f, indent=2)
    return model


if __name__ == "__main__":
    # CLI: (re)build the cached JD model.
    import argparse

    ap = argparse.ArgumentParser(description="Build the cached JD model JSON.")
    ap.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parent.parent / "data" / "jd_model.json"),
        help="Output path for jd_model.json",
    )
    args = ap.parse_args()
    model = build_jd_model()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(model.to_dict(), f, indent=2)
    print(f"Wrote JD model -> {out}  ({len(model.must_have_concepts)} must-have, "
          f"{len(model.nice_to_have_concepts)} nice-to-have concepts)")
