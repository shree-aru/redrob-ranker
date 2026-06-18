"""Skill taxonomy: maps the controlled-vocabulary skills to role concepts.

The dataset uses a *fixed* vocabulary of 133 skill names (verified by
streaming the full 100K pool). That makes a hand-curated mapping both
feasible and high-precision -- far better than fuzzy string matching.

Why this matters (the core anti-trap defense):
  The challenge seeds "keyword stuffer" candidates whose title is unrelated
  to AI (HR Manager, Civil Engineer, Graphic Designer) but whose skills list
  contains RAG / Pinecone / LangChain. A naive keyword counter ranks them
  highly. We instead score each skill by:
    - concept relevance weight (below): RAG is only "nice-to-have", not core.
    - the candidate's *trust* in that skill (proficiency x duration x
      endorsements x assessment), which lives in features.py.

So an HR Manager with "RAG (beginner, 0 months, 0 endorsements)" contributes
almost nothing, while an ML Engineer with "embeddings (advanced, 40 months,
30 endorsements, assessment 88)" dominates. That is the entire point.

Concept weights are aligned to the JD:
  - must-have (core IR/retrieval/ranking) concepts get weight ~1.0
  - LLM-app concepts (rag/langchain) are deliberately nice-to-have (~0.5)
    because the JD warns against "recent-LangChain-only" candidates.
  - CV/speech/robotics concepts get a small positive weight (they are real
    ML) but contribute toward the cv_speech_robotics domain flag, which the
    JD treats as a negative when there is no NLP/IR exposure.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

# ---------------------------------------------------------------------------
# Concept weights (role relevance). See module docstring.
# Aligned 1:1 with jd_model.must_have_concepts / nice_to_have_concepts.
# ---------------------------------------------------------------------------
CONCEPT_WEIGHTS: Dict[str, float] = {
    # --- Core must-have (production retrieval / ranking) ---
    "embeddings_retrieval": 1.00,   # the JD's #1 ask
    "vector_db":            1.00,
    "hybrid_search":        0.90,
    "ranking_eval":         0.90,
    "strong_python":        0.70,
    # --- Nice-to-have ---
    "llm_app":              0.50,   # rag / langchain / llms / prompt eng
    "llm_finetuning":       0.55,   # lora/qlora/peft/fine-tuning
    "ltr_models":           0.60,
    "ml_core":              0.45,   # general ML/DL/scikit -- breadth, not core
    "mlops":                0.40,
    "data_eng":             0.25,   # pipelines/spark/airflow -- adjacent
    "hrtech_exposure":      0.20,
    # --- Non-NLP/IR ML domains (real skills but JD-downweighted) ---
    "cv":                   0.20,
    "speech":               0.20,
    # --- Generic software engineering (broadly useful, low signal) ---
    "backend":              0.15,
    "frontend":             0.05,
    "devops":               0.15,
    "data":                 0.15,
    "mobile":               0.05,
    # --- Clearly off-domain (near-zero signal for this role) ---
    "nontech":              0.00,
}


@dataclass(frozen=True)
class SkillMapping:
    concept: str        # canonical concept key (see CONCEPT_WEIGHTS)
    weight: float       # role-relevance weight for this concept
    domain: str         # one of: nlp_ir, cv_speech, general_eng, generic, nontech


# ---------------------------------------------------------------------------
# The 133-skill controlled vocabulary -> SkillMapping.
# Verified against the full pool dump (see data/skill_dump.txt).
# ---------------------------------------------------------------------------
SKILL_MAP: Dict[str, SkillMapping] = {
    # ===== CORE: embeddings / retrieval / semantic search =====
    "embeddings":               SkillMapping("embeddings_retrieval", CONCEPT_WEIGHTS["embeddings_retrieval"], "nlp_ir"),
    "sentence transformers":    SkillMapping("embeddings_retrieval", CONCEPT_WEIGHTS["embeddings_retrieval"], "nlp_ir"),
    "semantic search":          SkillMapping("embeddings_retrieval", CONCEPT_WEIGHTS["embeddings_retrieval"], "nlp_ir"),
    "vector search":            SkillMapping("embeddings_retrieval", CONCEPT_WEIGHTS["embeddings_retrieval"], "nlp_ir"),
    "information retrieval":    SkillMapping("ranking_eval",         CONCEPT_WEIGHTS["ranking_eval"],         "nlp_ir"),
    "information retrieval systems": SkillMapping("ranking_eval",    CONCEPT_WEIGHTS["ranking_eval"],         "nlp_ir"),
    "vector representations":   SkillMapping("embeddings_retrieval", CONCEPT_WEIGHTS["embeddings_retrieval"], "nlp_ir"),
    "text encoders":            SkillMapping("embeddings_retrieval", CONCEPT_WEIGHTS["embeddings_retrieval"], "nlp_ir"),

    # ===== CORE: vector DB / indexes =====
    "pinecone":                 SkillMapping("vector_db", CONCEPT_WEIGHTS["vector_db"], "nlp_ir"),
    "faiss":                    SkillMapping("vector_db", CONCEPT_WEIGHTS["vector_db"], "nlp_ir"),
    "qdrant":                   SkillMapping("vector_db", CONCEPT_WEIGHTS["vector_db"], "nlp_ir"),
    "weaviate":                 SkillMapping("vector_db", CONCEPT_WEIGHTS["vector_db"], "nlp_ir"),
    "milvus":                   SkillMapping("vector_db", CONCEPT_WEIGHTS["vector_db"], "nlp_ir"),
    "pgvector":                 SkillMapping("vector_db", CONCEPT_WEIGHTS["vector_db"], "nlp_ir"),

    # ===== CORE: hybrid search / lexical =====
    "elasticsearch":            SkillMapping("hybrid_search", CONCEPT_WEIGHTS["hybrid_search"], "nlp_ir"),
    "opensearch":               SkillMapping("hybrid_search", CONCEPT_WEIGHTS["hybrid_search"], "nlp_ir"),
    "bm25":                     SkillMapping("hybrid_search", CONCEPT_WEIGHTS["hybrid_search"], "nlp_ir"),
    "search backend":           SkillMapping("hybrid_search", CONCEPT_WEIGHTS["hybrid_search"], "nlp_ir"),
    "search & discovery":       SkillMapping("hybrid_search", CONCEPT_WEIGHTS["hybrid_search"], "nlp_ir"),
    "search infrastructure":    SkillMapping("hybrid_search", CONCEPT_WEIGHTS["hybrid_search"], "nlp_ir"),
    "indexing algorithms":      SkillMapping("hybrid_search", CONCEPT_WEIGHTS["hybrid_search"], "nlp_ir"),

    # ===== CORE: ranking / LTR =====
    "learning to rank":         SkillMapping("ltr_models",   CONCEPT_WEIGHTS["ltr_models"],   "nlp_ir"),
    "ranking systems":          SkillMapping("ranking_eval", CONCEPT_WEIGHTS["ranking_eval"], "nlp_ir"),
    "recommendation systems":   SkillMapping("ranking_eval", CONCEPT_WEIGHTS["ranking_eval"], "nlp_ir"),

    # ===== CORE: python =====
    "python":                   SkillMapping("strong_python", CONCEPT_WEIGHTS["strong_python"], "general_eng"),

    # ===== NICE-TO-HAVE: LLM app =====
    "rag":                      SkillMapping("llm_app",        CONCEPT_WEIGHTS["llm_app"],        "nlp_ir"),
    "langchain":                SkillMapping("llm_app",        CONCEPT_WEIGHTS["llm_app"],        "nlp_ir"),
    "llamaindex":               SkillMapping("llm_app",        CONCEPT_WEIGHTS["llm_app"],        "nlp_ir"),
    "haystack":                 SkillMapping("llm_app",        CONCEPT_WEIGHTS["llm_app"],        "nlp_ir"),
    "prompt engineering":       SkillMapping("llm_app",        CONCEPT_WEIGHTS["llm_app"],        "nlp_ir"),
    "llms":                     SkillMapping("llm_app",        CONCEPT_WEIGHTS["llm_app"],        "nlp_ir"),
    "hugging face transformers":SkillMapping("llm_app",        CONCEPT_WEIGHTS["llm_app"],        "nlp_ir"),

    # ===== NICE-TO-HAVE: fine-tuning =====
    "fine-tuning llms":         SkillMapping("llm_finetuning", CONCEPT_WEIGHTS["llm_finetuning"], "nlp_ir"),
    "lora":                     SkillMapping("llm_finetuning", CONCEPT_WEIGHTS["llm_finetuning"], "nlp_ir"),
    "qlora":                    SkillMapping("llm_finetuning", CONCEPT_WEIGHTS["llm_finetuning"], "nlp_ir"),
    "peft":                     SkillMapping("llm_finetuning", CONCEPT_WEIGHTS["llm_finetuning"], "nlp_ir"),
    "model adaptation":         SkillMapping("llm_finetuning", CONCEPT_WEIGHTS["llm_finetuning"], "nlp_ir"),

    # ===== ML core (breadth) =====
    "machine learning":         SkillMapping("ml_core", CONCEPT_WEIGHTS["ml_core"], "general_eng"),
    "deep learning":            SkillMapping("ml_core", CONCEPT_WEIGHTS["ml_core"], "general_eng"),
    "scikit-learn":             SkillMapping("ml_core", CONCEPT_WEIGHTS["ml_core"], "general_eng"),
    "nlp":                      SkillMapping("ml_core", CONCEPT_WEIGHTS["ml_core"], "nlp_ir"),
    "natural language processing": SkillMapping("ml_core", CONCEPT_WEIGHTS["ml_core"], "nlp_ir"),
    "data science":             SkillMapping("ml_core", CONCEPT_WEIGHTS["ml_core"], "general_eng"),
    "statistical modeling":     SkillMapping("ml_core", CONCEPT_WEIGHTS["ml_core"], "general_eng"),
    "feature engineering":      SkillMapping("ml_core", CONCEPT_WEIGHTS["ml_core"], "general_eng"),
    "reinforcement learning":   SkillMapping("ml_core", CONCEPT_WEIGHTS["ml_core"], "general_eng"),
    "time series":              SkillMapping("ml_core", CONCEPT_WEIGHTS["ml_core"], "general_eng"),
    "forecasting":              SkillMapping("ml_core", CONCEPT_WEIGHTS["ml_core"], "general_eng"),
    "tensorflow":               SkillMapping("ml_core", CONCEPT_WEIGHTS["ml_core"], "general_eng"),
    "pytorch":                  SkillMapping("ml_core", CONCEPT_WEIGHTS["ml_core"], "general_eng"),

    # ===== MLOps / eval infra =====
    "mlops":                    SkillMapping("mlops", CONCEPT_WEIGHTS["mlops"], "general_eng"),
    "mlflow":                   SkillMapping("mlops", CONCEPT_WEIGHTS["mlops"], "general_eng"),
    "kubeflow":                 SkillMapping("mlops", CONCEPT_WEIGHTS["mlops"], "general_eng"),
    "weights & biases":         SkillMapping("mlops", CONCEPT_WEIGHTS["mlops"], "general_eng"),
    "bentoml":                  SkillMapping("mlops", CONCEPT_WEIGHTS["mlops"], "general_eng"),
    "open-source ml libraries": SkillMapping("mlops", CONCEPT_WEIGHTS["mlops"], "general_eng"),

    # ===== Data engineering (adjacent) =====
    "data pipelines":           SkillMapping("data_eng", CONCEPT_WEIGHTS["data_eng"], "data"),
    "spark":                    SkillMapping("data_eng", CONCEPT_WEIGHTS["data_eng"], "data"),
    "airflow":                  SkillMapping("data_eng", CONCEPT_WEIGHTS["data_eng"], "data"),
    "apache beam":              SkillMapping("data_eng", CONCEPT_WEIGHTS["data_eng"], "data"),
    "apache flink":             SkillMapping("data_eng", CONCEPT_WEIGHTS["data_eng"], "data"),
    "etl":                      SkillMapping("data_eng", CONCEPT_WEIGHTS["data_eng"], "data"),
    "kafka":                    SkillMapping("data_eng", CONCEPT_WEIGHTS["data_eng"], "data"),
    "hadoop":                   SkillMapping("data_eng", CONCEPT_WEIGHTS["data_eng"], "data"),
    "dbt":                      SkillMapping("data_eng", CONCEPT_WEIGHTS["data_eng"], "data"),
    "snowflake":                SkillMapping("data_eng", CONCEPT_WEIGHTS["data_eng"], "data"),
    "bigquery":                 SkillMapping("data_eng", CONCEPT_WEIGHTS["data_eng"], "data"),
    "databricks":               SkillMapping("data_eng", CONCEPT_WEIGHTS["data_eng"], "data"),
    "workflow orchestration":   SkillMapping("data_eng", CONCEPT_WEIGHTS["data_eng"], "data"),

    # ===== HR-tech exposure =====
    "content matching":         SkillMapping("hrtech_exposure", CONCEPT_WEIGHTS["hrtech_exposure"], "nlp_ir"),
    "document processing":      SkillMapping("hrtech_exposure", CONCEPT_WEIGHTS["hrtech_exposure"], "nlp_ir"),

    # ===== Computer vision (JD: not wanted without NLP/IR) =====
    "computer vision":          SkillMapping("cv", CONCEPT_WEIGHTS["cv"], "cv_speech"),
    "opencv":                   SkillMapping("cv", CONCEPT_WEIGHTS["cv"], "cv_speech"),
    "yolo":                     SkillMapping("cv", CONCEPT_WEIGHTS["cv"], "cv_speech"),
    "image classification":     SkillMapping("cv", CONCEPT_WEIGHTS["cv"], "cv_speech"),
    "object detection":         SkillMapping("cv", CONCEPT_WEIGHTS["cv"], "cv_speech"),
    "cnn":                      SkillMapping("cv", CONCEPT_WEIGHTS["cv"], "cv_speech"),
    "gans":                     SkillMapping("cv", CONCEPT_WEIGHTS["cv"], "cv_speech"),
    "diffusion models":         SkillMapping("cv", CONCEPT_WEIGHTS["cv"], "cv_speech"),

    # ===== Speech (JD: not wanted without NLP/IR) =====
    "speech recognition":       SkillMapping("speech", CONCEPT_WEIGHTS["speech"], "cv_speech"),
    "asr":                      SkillMapping("speech", CONCEPT_WEIGHTS["speech"], "cv_speech"),
    "tts":                      SkillMapping("speech", CONCEPT_WEIGHTS["speech"], "cv_speech"),

    # ===== Backend / infra (broadly useful, low signal) =====
    "fastapi":                  SkillMapping("backend", CONCEPT_WEIGHTS["backend"], "general_eng"),
    "flask":                    SkillMapping("backend", CONCEPT_WEIGHTS["backend"], "general_eng"),
    "django":                   SkillMapping("backend", CONCEPT_WEIGHTS["backend"], "general_eng"),
    "spring boot":              SkillMapping("backend", CONCEPT_WEIGHTS["backend"], "general_eng"),
    "node.js":                  SkillMapping("backend", CONCEPT_WEIGHTS["backend"], "general_eng"),
    "go":                       SkillMapping("backend", CONCEPT_WEIGHTS["backend"], "general_eng"),
    "rust":                     SkillMapping("backend", CONCEPT_WEIGHTS["backend"], "general_eng"),
    "java":                     SkillMapping("backend", CONCEPT_WEIGHTS["backend"], "general_eng"),
    "graphql":                  SkillMapping("backend", CONCEPT_WEIGHTS["backend"], "general_eng"),
    "grpc":                     SkillMapping("backend", CONCEPT_WEIGHTS["backend"], "general_eng"),
    "rest apis":                SkillMapping("backend", CONCEPT_WEIGHTS["backend"], "general_eng"),
    "microservices":            SkillMapping("backend", CONCEPT_WEIGHTS["backend"], "general_eng"),
    "redis":                    SkillMapping("backend", CONCEPT_WEIGHTS["backend"], "general_eng"),
    "mongodb":                  SkillMapping("backend", CONCEPT_WEIGHTS["backend"], "general_eng"),
    "postgresql":               SkillMapping("backend", CONCEPT_WEIGHTS["backend"], "general_eng"),
    "sql":                      SkillMapping("backend", CONCEPT_WEIGHTS["backend"], "general_eng"),

    # ===== DevOps / cloud =====
    "aws":                      SkillMapping("devops", CONCEPT_WEIGHTS["devops"], "general_eng"),
    "azure":                    SkillMapping("devops", CONCEPT_WEIGHTS["devops"], "general_eng"),
    "gcp":                      SkillMapping("devops", CONCEPT_WEIGHTS["devops"], "general_eng"),
    "docker":                   SkillMapping("devops", CONCEPT_WEIGHTS["devops"], "general_eng"),
    "kubernetes":               SkillMapping("devops", CONCEPT_WEIGHTS["devops"], "general_eng"),
    "terraform":                SkillMapping("devops", CONCEPT_WEIGHTS["devops"], "general_eng"),
    "ci/cd":                    SkillMapping("devops", CONCEPT_WEIGHTS["devops"], "general_eng"),

    # ===== Frontend (low signal) =====
    "react":                    SkillMapping("frontend", CONCEPT_WEIGHTS["frontend"], "general_eng"),
    "angular":                  SkillMapping("frontend", CONCEPT_WEIGHTS["frontend"], "general_eng"),
    "vue.js":                   SkillMapping("frontend", CONCEPT_WEIGHTS["frontend"], "general_eng"),
    "next.js":                  SkillMapping("frontend", CONCEPT_WEIGHTS["frontend"], "general_eng"),
    "typescript":               SkillMapping("frontend", CONCEPT_WEIGHTS["frontend"], "general_eng"),
    "javascript":               SkillMapping("frontend", CONCEPT_WEIGHTS["frontend"], "general_eng"),
    "html":                     SkillMapping("frontend", CONCEPT_WEIGHTS["frontend"], "general_eng"),
    "css":                      SkillMapping("frontend", CONCEPT_WEIGHTS["frontend"], "general_eng"),
    "tailwind":                 SkillMapping("frontend", CONCEPT_WEIGHTS["frontend"], "general_eng"),
    "redux":                    SkillMapping("frontend", CONCEPT_WEIGHTS["frontend"], "general_eng"),
    "webpack":                  SkillMapping("frontend", CONCEPT_WEIGHTS["frontend"], "general_eng"),

    # ===== Data analysis (low signal) =====
    "excel":                    SkillMapping("data", CONCEPT_WEIGHTS["data"], "data"),
    "powerpoint":               SkillMapping("data", CONCEPT_WEIGHTS["data"], "data"),
    "snowflake":                SkillMapping("data_eng", CONCEPT_WEIGHTS["data_eng"], "data"),

    # ===== Mobile (low signal) =====
    # (no controlled-vocabulary mobile skills observed beyond "mobile developer" title)

    # ===== Clearly non-technical / off-domain =====
    "figma":                    SkillMapping("nontech", CONCEPT_WEIGHTS["nontech"], "nontech"),
    "illustrator":              SkillMapping("nontech", CONCEPT_WEIGHTS["nontech"], "nontech"),
    "photoshop":                SkillMapping("nontech", CONCEPT_WEIGHTS["nontech"], "nontech"),
    "salesforce crm":           SkillMapping("nontech", CONCEPT_WEIGHTS["nontech"], "nontech"),
    "sap":                      SkillMapping("nontech", CONCEPT_WEIGHTS["nontech"], "nontech"),
    "seo":                      SkillMapping("nontech", CONCEPT_WEIGHTS["nontech"], "nontech"),
    "tally":                    SkillMapping("nontech", CONCEPT_WEIGHTS["nontech"], "nontech"),
    "agile":                    SkillMapping("nontech", CONCEPT_WEIGHTS["nontech"], "nontech"),
    "scrum":                    SkillMapping("nontech", CONCEPT_WEIGHTS["nontech"], "nontech"),
    "project management":       SkillMapping("nontech", CONCEPT_WEIGHTS["nontech"], "nontech"),
    "six sigma":                SkillMapping("nontech", CONCEPT_WEIGHTS["nontech"], "nontech"),
    "sales":                    SkillMapping("nontech", CONCEPT_WEIGHTS["nontech"], "nontech"),
    "marketing":                SkillMapping("nontech", CONCEPT_WEIGHTS["nontech"], "nontech"),
    "content writing":          SkillMapping("nontech", CONCEPT_WEIGHTS["nontech"], "nontech"),
    "accounting":               SkillMapping("nontech", CONCEPT_WEIGHTS["nontech"], "nontech"),
}

# Fallback for any skill name not in the controlled vocab (defensive; there
# are a handful of rare variants like "search backend" we may have missed).
DEFAULT_MAPPING = SkillMapping("nontech", 0.0, "nontech")


def map_skill(name: str) -> SkillMapping:
    """Return the SkillMapping for a skill name (case-insensitive, trimmed)."""
    if not name:
        return DEFAULT_MAPPING
    return SKILL_MAP.get(name.strip().lower(), DEFAULT_MAPPING)


def is_known_skill(name: str) -> bool:
    return name.strip().lower() in SKILL_MAP


def audit_vocabulary(observed_skills) -> dict:
    """Return a report of observed skill names that are NOT in the taxonomy.

    Used by tests to ensure full coverage of the controlled vocabulary.
    `observed_skills` is an iterable of skill-name strings.
    """
    missing = sorted({s for s in observed_skills if not is_known_skill(s)})
    return {"total_observed": len(set(observed_skills)),
            "unmapped": missing,
            "unmapped_count": len(missing)}
