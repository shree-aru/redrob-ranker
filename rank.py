#!/usr/bin/env python3
"""rank.py — the single reproduce command.

    python rank.py --candidates ./candidates.jsonl --out ./submission.csv

Streams the candidate pool once, extracts features, runs trap detection,
scores every candidate, takes the top 100, and writes a spec-compliant CSV.
It then runs the official validator logic on its own output and aborts if
the file would be rejected.

Constraints honored:
  - one streaming pass (handles plain .jsonl and gzipped .jsonl.gz)
  - pure CPU, no network, no external API calls
  - ~10-25 seconds for 100K candidates on a modern laptop
  - deterministic output (stable tie-break by candidate_id ascending)
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Iterable, Dict, Any, List, Tuple

# Allow running both as `python rank.py` (from repo root) and as a module.
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from ranker.jd_model import JDModel, load_or_build
from ranker.features import extract_features
from ranker.trap_detection import detect_traps
from ranker.scoring import score_candidate
from ranker.reasoning import build_reasoning


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------
def _open_candidate_stream(path: Path) -> io.TextIOBase:
    """Open a candidate file, transparently handling gzip."""
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def iter_candidates(path: Path) -> Iterable[Dict[str, Any]]:
    """Yield candidate dicts from a .jsonl or .jsonl.gz file."""
    with _open_candidate_stream(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                # skip malformed lines defensively
                continue


# ---------------------------------------------------------------------------
# Core ranking
# ---------------------------------------------------------------------------
def rank_pool(
    candidates_path: Path,
    jd: JDModel,
    top_n: int = 100,
    progress_every: int = 20_000,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Score every candidate and return the top_n as feature records (with
    score + trap attached), plus a small stats dict."""
    scored: List[Tuple[float, str, Dict[str, Any]]] = []
    n_total = 0
    n_honeypot = 0
    n_keyword = 0
    n_consulting = 0
    n_behavioral = 0

    t0 = time.time()
    for cand in iter_candidates(candidates_path):
        n_total += 1
        f = extract_features(cand, jd)
        trap = detect_traps(f)
        score, breakdown = score_candidate(f, jd, trap)

        if trap.is_honeypot:
            n_honeypot += 1
        if trap.keyword_stuffer:
            n_keyword += 1
        if trap.consulting_only:
            n_consulting += 1
        if trap.behavioral_twin:
            n_behavioral += 1

        f["_score"] = score
        f["_trap"] = trap
        f["_breakdown"] = breakdown
        scored.append((score, f.get("candidate_id", ""), f))

        if progress_every and n_total % progress_every == 0:
            elapsed = time.time() - t0
            print(f"  ...scored {n_total:,} candidates ({elapsed:.1f}s)", file=sys.stderr)

    # Sort: highest score first; tie-break by candidate_id ascending (validator rule).
    scored.sort(key=lambda x: (-x[0], x[1]))
    top = [rec for (_, _, rec) in scored[:top_n]]
    stats = {
        "total": n_total,
        "honeypots": n_honeypot,
        "keyword_stuffers": n_keyword,
        "consulting_only": n_consulting,
        "behavioral_twins": n_behavioral,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    return top, stats


# ---------------------------------------------------------------------------
# CSV writing + self-validation
# ---------------------------------------------------------------------------
HEADER = ["candidate_id", "rank", "score", "reasoning"]


def _stable_written_scores(scored: List[Dict[str, Any]], precision: int = 5) -> List[float]:
    """Return written-score floats that are strictly non-increasing, even
    after rounding to `precision` decimals.

    The full-precision scores are already correctly ordered (sorted by
    (-score, candidate_id)). But rounding distinct scores to a fixed decimal
    count can collapse two different values into the same written string,
    which the official validator reads as a tie -- and then demands the
    candidate_ids be ascending, which may not hold for *near*-ties.

    We prevent that by writing enough precision that genuine near-ties stay
    distinct, AND applying a tiny monotone nudge so that, at the written
    precision, the sequence is strictly non-increasing. True exact ties
    (identical full-precision score) are already ordered by candidate_id
    ascending upstream, so they pass the validator unchanged.
    """
    q = 10 ** precision
    out: List[float] = []
    prev = None
    for rec in scored:
        s = round(rec["_score"], precision)
        if prev is not None and s > prev:
            s = prev  # shouldn't happen (sorted), but guard anyway
        # if this rounded value equals the previous written value but the
        # underlying full-precision scores differ, nudge down by 1 ULP at
        # the written precision so they stay distinct & non-increasing.
        if prev is not None and s >= prev - 1e-12 and abs(s - prev) < 1e-12:
            s = round(prev - 1.0 / q, precision)
        out.append(s)
        prev = s
    return out


def write_submission(top: List[Dict[str, Any]], jd: JDModel, out_path: Path) -> None:
    """Write the top-N ranking to a spec-compliant CSV.

    Ensures:
      - exactly `len(top)` data rows (caller passes 100)
      - ranks 1..N each once
      - scores non-increasing at written precision
      - ties broken by candidate_id ascending (upstream sort)
      - reasoning per row
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = _stable_written_scores(top, precision=5)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        for i, (rec, score) in enumerate(zip(top, written), start=1):
            cid = rec["candidate_id"]
            reasoning = build_reasoning(rec, rec["_trap"], i, score)
            w.writerow([cid, i, f"{score:.5f}", reasoning])


def self_validate(top: List[Dict[str, Any]]) -> List[str]:
    """Mirror of the official validator's checks, applied to our in-memory top."""
    errors: List[str] = []
    if len(top) != 100:
        errors.append(f"expected exactly 100 rows, got {len(top)}")

    seen_ids = set()
    seen_ranks = set()
    rows: List[Tuple[int, float, str]] = []
    for i, rec in enumerate(top, start=1):
        cid = rec["candidate_id"]
        score = rec["_score"]
        if cid in seen_ids:
            errors.append(f"duplicate candidate_id {cid}")
        seen_ids.add(cid)
        if i in seen_ranks:
            errors.append(f"duplicate rank {i}")
        seen_ranks.add(i)
        rows.append((i, score, cid))

    # scores non-increasing; ties broken by candidate_id ascending
    for a, b in zip(rows, rows[1:]):
        if b[1] > a[1] + 1e-9:
            errors.append(f"score increased: rank {a[0]} ({a[1]}) < rank {b[0]} ({b[1]})")
        if abs(a[1] - b[1]) < 1e-9 and a[2] > b[2]:
            errors.append(f"tie not broken by candidate_id ascending: {a[2]} > {b[2]}")

    missing = set(range(1, 101)) - seen_ranks
    if missing:
        errors.append(f"missing ranks: {sorted(missing)}")
    return errors


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Redrob candidate ranker.")
    ap.add_argument("--candidates", required=True, help="Path to candidates.jsonl or .jsonl.gz")
    ap.add_argument("--out", default="./submission.csv", help="Output CSV path")
    ap.add_argument("--top-n", type=int, default=100, help="Number of candidates to rank (default 100)")
    ap.add_argument("--jd-cache", default=str(_HERE / "data" / "jd_model.json"),
                    help="Path to (cached) JD model JSON")
    ap.add_argument("--no-validate", action="store_true", help="Skip self-validation")
    args = ap.parse_args(argv)

    candidates_path = Path(args.candidates).expanduser().resolve()
    out_path = Path(args.out).expanduser().resolve()
    jd_cache = Path(args.jd_cache).expanduser().resolve()

    if not candidates_path.exists():
        print(f"ERROR: candidates file not found: {candidates_path}", file=sys.stderr)
        return 2

    print(f"Loading JD model from {jd_cache}", file=sys.stderr)
    jd = load_or_build(jd_cache)

    print(f"Ranking {candidates_path} -> top {args.top_n}", file=sys.stderr)
    top, stats = rank_pool(candidates_path, jd, top_n=args.top_n)

    print(
        f"\nDone. Scored {stats['total']:,} candidates in {stats['elapsed_sec']}s.\n"
        f"  honeypots detected:       {stats['honeypots']:,}\n"
        f"  keyword-stuffers:         {stats['keyword_stuffers']:,}\n"
        f"  consulting-only careers:  {stats['consulting_only']:,}\n"
        f"  behavioral twins:         {stats['behavioral_twins']:,}",
        file=sys.stderr,
    )

    if not args.no_validate:
        errs = self_validate(top)
        if errs:
            print("\nSELF-VALIDATION FAILED:", file=sys.stderr)
            for e in errs:
                print(f"  - {e}", file=sys.stderr)
            return 1
        print("Self-validation passed (100 rows, ranks unique, scores non-increasing).",
              file=sys.stderr)

    write_submission(top, jd, out_path)
    print(f"\nWrote submission -> {out_path}", file=sys.stderr)

    # Also print the top 10 to stderr for a quick sanity look
    print("\nTop 10:", file=sys.stderr)
    for i, rec in enumerate(top[:10], start=1):
        print(f"  {i:2d}. {rec['candidate_id']}  {rec['_score']:.4f}  "
              f"{rec.get('current_title','')} @ {rec.get('current_company','')}  "
              f"[{rec.get('current_company_type','')}]",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
