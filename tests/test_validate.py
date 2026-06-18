"""Test that the produced submission.csv passes the official validator.

Mirrors the official validate_submission.py checks on the generated file so
CI catches regressions before submission.
"""
import csv
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SUBMISSION = REPO_ROOT / "submission.csv"


def _load_rows():
    assert SUBMISSION.exists(), f"submission.csv not found at {SUBMISSION} — run rank.py first"
    with open(SUBMISSION, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_exactly_100_rows():
    rows = _load_rows()
    assert len(rows) == 100, f"expected 100 rows, got {len(rows)}"


def test_header():
    with open(SUBMISSION, encoding="utf-8") as f:
        header = f.readline().strip()
    assert header == "candidate_id,rank,score,reasoning", f"bad header: {header}"


def test_ranks_one_to_100_unique():
    rows = _load_rows()
    ranks = sorted(int(r["rank"]) for r in rows)
    assert ranks == list(range(1, 101)), "ranks must be exactly 1..100"


def test_candidate_ids_unique():
    rows = _load_rows()
    cids = [r["candidate_id"] for r in rows]
    assert len(set(cids)) == len(cids), "duplicate candidate_ids"


def test_scores_non_increasing_with_id_tiebreak():
    """Scores non-increasing; on exact ties, candidate_id must be ascending."""
    rows = _load_rows()
    prev_score = float("inf")
    prev_cid = None
    for r in rows:
        score = float(r["score"])
        cid = r["candidate_id"]
        assert score <= prev_score + 1e-9, f"score increased at rank {r['rank']}"
        if prev_score is not None and abs(score - prev_score) < 1e-9:
            # tie: candidate_id must be ascending
            assert prev_cid < cid, f"tie not broken ascending: {prev_cid} > {cid}"
        prev_score, prev_cid = score, cid


def test_reasoning_non_empty():
    rows = _load_rows()
    for r in rows:
        assert r["reasoning"].strip(), f"empty reasoning for {r['candidate_id']}"


def test_reasoning_variation():
    """Stage 4 rewards variation; at least 80/100 should be distinct strings."""
    rows = _load_rows()
    distinct = len({r["reasoning"] for r in rows})
    assert distinct >= 80, f"only {distinct}/100 distinct reasonings — too templated"


if __name__ == "__main__":
    # Allow running without pytest: `python tests/test_validate.py`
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
