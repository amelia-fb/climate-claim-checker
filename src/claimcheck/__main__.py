"""Check a climate claim: python -m claimcheck "claim text" [--k 5] [--baseline]

Default: NLI verdict model (python -m claimcheck.verdict). --baseline uses the
TF-IDF classifier (python -m claimcheck.classifier).
"""

from __future__ import annotations

import argparse
import pickle
import sys

import numpy as np

from claimcheck.classifier import MODEL_PATH, make_frame
from claimcheck.data import CACHE_DIR, build_evidence_pool, load_claims
from claimcheck.retrieval import DenseRetriever, HybridRetriever, TfidfRetriever, top_k
from claimcheck.verdict import MODEL_PATH as NLI_MODEL_PATH
from claimcheck.verdict import N_CAND


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="claimcheck", description=__doc__)
    ap.add_argument("claim", help="the claim to check, in quotes")
    ap.add_argument("--k", type=int, default=None, help="evidence sentences to show")
    ap.add_argument("--baseline", action="store_true", help="use the TF-IDF baseline classifier")
    args = ap.parse_args(argv)

    use_nli = not args.baseline and NLI_MODEL_PATH.exists()
    path = NLI_MODEL_PATH if use_nli else MODEL_PATH
    if not path.exists():
        print("No trained model yet. Run: python -m claimcheck.verdict "
              "(or python -m claimcheck.classifier for the baseline)", file=sys.stderr)
        return 1
    with open(path, "rb") as f:
        saved = pickle.load(f)
    model_k = saved["k"] if use_nli else saved["evidence_k"]
    k = args.k or model_k

    claims = load_claims()
    pool, index = build_evidence_pool(claims)
    articles = {}
    for c in claims:
        for e in c.evidences:
            articles[index[e.evidence_id]] = e.article
    dense = DenseRetriever(pool, cache=str(CACHE_DIR / "pool_minilm.npy"))
    retriever = HybridRetriever(TfidfRetriever(pool), dense)
    scores = retriever.scores([args.claim])

    if use_nli:
        from claimcheck.nli import NLIScorer, Reranker, nli_features

        cand = top_k(scores, N_CAND)[0]
        if saved["source"] == "rerank":
            rel = Reranker().scores([args.claim] * len(cand), [pool[i] for i in cand])
            cand = cand[np.argsort(-rel, kind="stable")]
        ranked = cand[: max(k, model_k)]
        p = NLIScorer(progress=False).probs([pool[i] for i in ranked], [args.claim] * len(ranked))
        X = nli_features(p[None, :model_k])
        if saved["use_claim"]:
            X = np.hstack([X, saved["claim_model"].predict_proba(make_frame([args.claim], [[]]))])
        model = saved["model"]
        probs = model.predict_proba(X)[0]
        how = f"hybrid retrieval + cross-encoder rerank over {len(pool):,} Wikipedia sentences"
    else:
        ranked = top_k(scores, max(k, model_k))[0]
        p = None
        model = saved["model"]
        probs = model.predict_proba(make_frame([args.claim], [[pool[i] for i in ranked[:model_k]]]))[0]
        how = f"hybrid retrieval over {len(pool):,} Wikipedia sentences"
    order = probs.argsort()[::-1]

    print(f"\nClaim: {args.claim}\n")
    print(f"Verdict: {model.classes_[order[0]]}")
    for j in order:
        print(f"  {model.classes_[j]:<16} {probs[j]:.2f}")
    print(f"\nTop {k} evidence sentences ({how}):")
    for rank, i in enumerate(ranked[:k], 1):
        nli = f"  (entail {p[rank - 1, 0]:.2f}, contradict {p[rank - 1, 2]:.2f})" if p is not None else ""
        print(f"  {rank}. [{articles[i]}] {pool[i]}{nli}")
    score = "about 0.45" if use_nli else "about 0.35"
    print(f"\nResearch prototype (test macro-F1 {score}): not a fact-check.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
