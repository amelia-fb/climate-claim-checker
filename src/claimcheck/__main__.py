"""Check a climate claim: python -m claimcheck "claim text" [--k 5]"""

from __future__ import annotations

import argparse
import pickle
import sys

from claimcheck.classifier import MODEL_PATH, make_frame
from claimcheck.data import CACHE_DIR, build_evidence_pool, load_claims
from claimcheck.retrieval import DenseRetriever, HybridRetriever, TfidfRetriever, top_k


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="claimcheck", description=__doc__)
    ap.add_argument("claim", help="the claim to check, in quotes")
    ap.add_argument("--k", type=int, default=None, help="evidence sentences to show")
    args = ap.parse_args(argv)

    if not MODEL_PATH.exists():
        print("No trained model yet. Run: python -m claimcheck.classifier", file=sys.stderr)
        return 1
    with open(MODEL_PATH, "rb") as f:
        saved = pickle.load(f)
    k = args.k or saved["evidence_k"]

    claims = load_claims()
    pool, index = build_evidence_pool(claims)
    articles = {}
    for c in claims:
        for e in c.evidences:
            articles[index[e.evidence_id]] = e.article
    dense = DenseRetriever(pool, cache=str(CACHE_DIR / "pool_minilm.npy"))
    retriever = HybridRetriever(TfidfRetriever(pool), dense)
    scores = retriever.scores([args.claim])
    ranked = top_k(scores, max(k, saved["evidence_k"]))[0]

    evidence = [pool[i] for i in ranked[: saved["evidence_k"]]]
    model = saved["model"]
    probs = model.predict_proba(make_frame([args.claim], [evidence]))[0]
    order = probs.argsort()[::-1]

    print(f"\nClaim: {args.claim}\n")
    print(f"Verdict: {model.classes_[order[0]]}")
    for j in order:
        print(f"  {model.classes_[j]:<16} {probs[j]:.2f}")
    print(f"\nTop {k} evidence sentences (hybrid retrieval over {len(pool):,} Wikipedia sentences):")
    for rank, i in enumerate(ranked[:k], 1):
        print(f"  {rank}. [{articles[i]}] {pool[i]}  (score {scores[0, i]:.2f})")
    print("\nThis is a baseline model (macro-F1 about 0.35): not a fact-check.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
