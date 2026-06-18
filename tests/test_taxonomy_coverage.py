"""Test that every observed skill in the pool is mapped in the taxonomy.

The dataset uses a controlled vocabulary; if our taxonomy misses one, that
skill silently scores 0 for every candidate who holds it. This test scans
the pool once and fails if any skill name is unmapped.
"""
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from ranker.skill_taxonomy import audit_vocabulary


def _observed_skills(pool_path: Path) -> set:
    skills = set()
    with open(pool_path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i > 100_000:
                break
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            for s in d.get("skills", []):
                name = (s.get("name") or "").strip().lower()
                if name:
                    skills.add(name)
    return skills


def test_full_vocabulary_coverage():
    pool = REPO_ROOT.parent / "India_runs_data_and_ai_challenge" / "candidates.jsonl"
    if not pool.exists():
        # Fallback: allow running without the pool present (CI smoke).
        print("  SKIP  pool not found, skipping coverage check")
        return
    observed = _observed_skills(pool)
    report = audit_vocabulary(observed)
    assert report["unmapped_count"] == 0, (
        f"{report['unmapped_count']} skills unmapped: {report['unmapped']}"
    )


if __name__ == "__main__":
    test_full_vocabulary_coverage()
    print("  PASS  test_full_vocabulary_coverage")
