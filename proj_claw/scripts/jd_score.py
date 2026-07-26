#!/usr/bin/env python3
import argparse
import re
from pathlib import Path
from job_scoring_terms import ABORT_TERMS, CAUTION_TERMS_BASE, PROCEED_TERMS

CAUTION_TERMS = dict(CAUTION_TERMS_BASE)


def count_hits(text: str, terms: dict[str, int]):
    def make_pattern(term: str):
        escaped = re.escape(term)
        if re.fullmatch(r"[A-Za-z0-9_ ]+", term):
            return re.compile(r"\b" + escaped + r"\b", re.IGNORECASE)
        return re.compile(r"(?<!\w)" + escaped + r"(?!\w)", re.IGNORECASE)

    hits = {}
    for term, weight in terms.items():
        pattern = make_pattern(term)
        matches = pattern.findall(text)
        if matches:
            hits[term] = (len(matches), weight)
    return hits


def score_text(text: str):
    normalized = re.sub(r"\s+", " ", text).strip()
    if len(normalized) < 250 or len(re.findall(r"[A-Za-z0-9+#._-]+", normalized)) < 45:
        return 0, "ABORT", {}, {}, {}

    abort_hits = count_hits(text, ABORT_TERMS)
    proceed_hits = count_hits(text, PROCEED_TERMS)
    caution_hits = count_hits(text, CAUTION_TERMS)

    raw = 50
    for _, (count, weight) in abort_hits.items():
        raw += count * weight
    for _, (count, weight) in proceed_hits.items():
        raw += count * weight
    for _, (count, weight) in caution_hits.items():
        raw += count * weight

    final_score = max(0, min(100, raw))

    if final_score >= 70:
        decision = "PROCEED"
    elif final_score <= 35:
        decision = "ABORT"
    else:
        decision = "CAUTION"

    return final_score, decision, abort_hits, proceed_hits, caution_hits


def main():
    parser = argparse.ArgumentParser(description="Score job descriptions using ABORT/PROCEED/CAUTION weights")
    parser.add_argument("input", help="Path to JD text file")
    args = parser.parse_args()

    path = Path(args.input)
    if not path.exists():
        raise SystemExit(f"File not found: {path}")

    text = path.read_text(encoding="utf-8", errors="ignore")
    score, decision, abort_hits, proceed_hits, caution_hits = score_text(text)

    print(f"Score: {score}/100")
    print(f"Decision: {decision}")
    print("\nTop Signals:")

    def print_hits(title, hits):
        print(f"- {title}:")
        if not hits:
            print("  none")
            return
        for term, (count, weight) in sorted(hits.items(), key=lambda item: item[1][0] * abs(item[1][1]), reverse=True):
            print(f"  {term} -> count={count}, weight={weight}")

    print_hits("ABORT", abort_hits)
    print_hits("PROCEED", proceed_hits)
    print_hits("CAUTION", caution_hits)


if __name__ == "__main__":
    main()
