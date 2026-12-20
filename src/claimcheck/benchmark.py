"""Retrieval benchmark on the test claims: python -m claimcheck.benchmark"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from claimcheck.data import build_evidence_pool, load_claims, train_test_split_claims
from claimcheck.retrieval import (
    DenseRetriever,
    HybridRetriever,
    TfidfRetriever,
    recall_at_k,
    top_k,
)

RESULTS = Path(__file__).resolve().parents[2] / "results"
KS = (1, 5, 10)


def main() -> pd.DataFrame:
    claims = load_claims()
    pool, index = build_evidence_pool(claims)
    _, test = train_test_split_claims(claims)
    queries = [c.text for c in test]
    gold = [{index[e.evidence_id] for e in c.evidences} for c in test]

    sparse = TfidfRetriever(pool)
    dense = DenseRetriever(pool)
    rows = []
    for r in (sparse, dense, HybridRetriever(sparse, dense)):
        t0 = time.perf_counter()
        ranked = top_k(r.scores(queries), max(KS))
        row = {"retriever": r.name, "query_secs": round(time.perf_counter() - t0, 2)}
        for k in KS:
            rec, hit = recall_at_k(ranked, gold, k)
            row[f"recall@{k}"] = round(rec, 3)
            row[f"hit@{k}"] = round(hit, 3)
        rows.append(row)

    # cross-encoder rerank of the hybrid top-50 (scores cached by python -m claimcheck.verdict)
    from claimcheck.verdict import compute_scores
    from claimcheck.nli import rerank

    all_gold = [[index[e.evidence_id] for e in c.evidences] for c in claims]
    sc = compute_scores(claims, pool, all_gold)
    pos = {c.claim_id: i for i, c in enumerate(claims)}
    rows_te = [pos[c.claim_id] for c in test]
    ranked = rerank(sc["cand"], sc["rel"])[rows_te]
    row = {"retriever": "hybrid top-50 + MS MARCO MiniLM rerank", "query_secs": None}
    for k in KS:
        rec, hit = recall_at_k(ranked, gold, k)
        row[f"recall@{k}"] = round(rec, 3)
        row[f"hit@{k}"] = round(hit, 3)
    rows.append(row)

    df = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "retrieval.csv", index=False)
    (RESULTS / "retrieval.md").write_text(df.to_markdown(index=False) + "\n")
    print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    main()
