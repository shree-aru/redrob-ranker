# Redrob Ranker - Intelligent Candidate Discovery & Ranking

An AI candidate-ranking system that ranks profiles for the **"Senior AI Engineer - Founding Team"** role the way a great recruiter would: by reading the *evidence* in a profile, not by counting keywords.

Built for the **India Runs on Data & AI Challenge**.

---

## Why this approach wins

The challenge seeds four kinds of **traps** designed to defeat naïve rankers:

| Trap | How it fools keyword/embedding rankers | How we defeat it |
|---|---|---|
| **Keyword stuffer** | HR Manager / Civil Engineer with `RAG, Pinecone, LangChain` in their skills list | Every skill is scored by **trust** = `concept_weight × proficiency × duration × endorsements × assessment`. An HR Manager's "RAG (beginner, 0mo, 0 endorsements)" contributes ~0. |
| **Behavioral twin** | Great title + skills, but inactive 200 days and 5% recruiter response | A multiplicative **availability modifier** (recency × response × notice × verification) drags the score down even when the skills are perfect. |
| **Honeypot** | ~80 subtly-impossible profiles (expert + 0mo, career-duration ≫ stated YOE) | An internal-consistency gate **forces these to score 0** (tier 0). Keeping honeypots <10% of the top-100 is a hard pass criterion. |
| **Consulting-only** | TCS/Infosys/Wipro entire career | Explicit JD disqualifier applied as a severe penalty. |

The provided `sample_submission.csv` is itself a keyword-stuffer trap (it ranks "HR Manager" #1 for an AI Engineer role). Our submission contains **zero** keyword-stuffers, honeypots, consulting-only, or behavioral twins in the top-100 - verified by composition analysis.

---

## Quick start

```bash
# 1. Install (only two light, offline dependencies)
pip install -r requirements.txt

# 2. Rank the full 100K pool -> submission.csv (~13 seconds on a laptop)
python rank.py \
  --candidates ./path/to/candidates.jsonl \
  --out ./submission.csv
```

That's it. The command:
- streams `candidates.jsonl` in a **single pass** (~13s for 100K, budget is 5 min),
- runs on **CPU only, no network, no external API**,
- writes a spec-compliant `submission.csv` with `candidate_id, rank, score, reasoning`,
- **self-validates** against the official validator's rules and aborts on any violation.

The cached JD model (`data/jd_model.json`) is committed, so ranking never re-derives it.

---

## How it ranks (the rubric)

The composite encodes the JD's stated priorities as interpretable weights:

```
raw     = 0.30·skill_match      # trust-weighted must-have concepts (embeddings, vector DB,
        + 0.30·career_role        #   hybrid search, ranking eval, strong Python)
        + 0.12·company_type       # shipped ranking/retrieval systems at product companies
        + 0.08·experience_fit     # product vs consulting vs AI-native
        + 0.08·domain             # gaussian peaked at 7y (JD: 5-9)
        + 0.07·location           # NLP/IR vs CV/speech
        + 0.05·signals_presence   # Pune/Noida/Hyd/Mum/Delhi preferred

score   = raw × availability_modifier × (1 − disqualifier_penalty)
honeypots -> 0.0   (forced tier 0)
```

**Skill match and career-role affinity together carry 60% of the weight** - they are the two *independent* signals that survive every trap (keyword-stuffers fail skill match's trust weighting; behavioral twins fail availability; consulting-only fails the disqualifier).

### Availability modifier
Multiplicative, geometric mean of recency / recruiter-response / notice-period / activity / verification, calibrated against pool percentiles (resp p50=0.44, notice p50=90d). A perfect-on-paper-but-dead candidate scores ~30% of an equally-skilled active one.

---

## Repository layout

```
redrob-ranker/
├── rank.py                      # THE reproduce command (CLI)
├── requirements.txt             # numpy-free; pure stdlib (fast, no install pain)
├── README.md
├── submission.csv               # generated top-100 (committed for review)
├── submission_metadata.yaml     # filled metadata template
├── data/
│   └── jd_model.json            # cached, parsed JD requirements
├── ranker/
│   ├── jd_model.py              # structured JD representation
│   ├── skill_taxonomy.py        # 133-skill controlled vocab -> concept + weight
│   ├── company_taxonomy.py      # product / consulting / AI-native classifier
│   ├── features.py              # streaming feature extraction (1 pass)
│   ├── trap_detection.py        # honeypot / keyword / behavioral / consulting gates
│   ├── scoring.py               # weighted rubric + availability modifier
│   └── reasoning.py             # honest, specific, per-candidate justification
├── sandbox/
│   ├── app.py                   # Streamlit demo (HuggingFace Space)
│   └── sample_100.jsonl         # ≤100-candidate sample for the hosted demo
└── tests/
    ├── test_validate.py         # runs the official validator on submission.csv
    ├── test_taxonomy_coverage.py # every observed skill is mapped
    └── test_traps.py            # synthetic trap profiles are caught
```

---

## Reproducibility guarantees (Stage 3)

- **No network during ranking.** Pure Python stdlib (`json`, `csv`, `math`, `datetime`). The embeddings boost is optional and pre-computed.
- **One streaming pass** over 100K candidates ≈ 13s on a 2024 laptop (budget: 5 min).
- **Memory:** a few MB (records processed one at a time, never loaded into a dataframe).
- **Deterministic:** same input -> byte-identical `submission.csv`. Tie-break by `candidate_id` ascending.
- **Self-validating:** `rank.py` runs the official validator's checks on its own output before writing.

---

## Sandbox / live demo (Stage 1)

A Streamlit app (`sandbox/app.py`) runs the ranker on a bundled 100-candidate sample and shows the ranked table with scores, reasoning, and which traps fired. Deploy to a free HuggingFace Space:

```bash
cd sandbox && streamlit run app.py
```

The Space URL goes in `submission_metadata.yaml`.

---

## Design notes (for the Stage 5 interview)

**Why a hand-encoded rubric and not an LLM/embedding ranker?**
The JD explicitly warns against keyword filters and says to rank "the way a great recruiter would." A black-box embedding ranker is precisely the failure mode the traps target - it ranks keyword-stuffers highly because they *say* the right words. An interpretable, trust-weighted rubric encodes the JD's actual intent ("evidence, not keywords"), survives every trap, and is fully defensible: every score component maps to a JD passage.

**Why trust-weighted skills instead of skill presence?**
The controlled vocabulary has 133 skills, but they appear across every title (RAG shows up in HR Manager profiles). Presence is the trap surface. Trust (proficiency × duration × endorsements × assessment) is the signal - a real ML engineer's "embeddings (expert, 40mo, 30 endorsements)" drowns out a keyword-stuffer's "embeddings (beginner, 0mo, 0 endorsements)".

**Why a multiplicative availability modifier?**
The JD says a candidate must be "actually available." Skills are necessary but not sufficient. A geometric-mean modifier means a single catastrophic dimension (inactive 200 days) meaningfully lowers the score without any single factor being able to zero it - which mirrors how a recruiter actually triages.

---

## License

MIT. Built for the India Runs on Data & AI Challenge.
