"""NLI-based claim verdict: read claim + evidence together, aggregate, classify.

Pipeline per claim:
  1. hybrid retrieval (TF-IDF + MiniLM) -> top-50 candidate sentences
  2. optional rerank of those candidates with an MS MARCO cross-encoder
  3. DeBERTa-v3 NLI (MNLI/FEVER/ANLI) probabilities for each of the top-k sentences
  4. aggregate into features (max/mean entail and contradict, counts, both-strong, ...)
  5. small classifier for the 4 labels, optionally stacked with claim-only TF-IDF probabilities

All choices (evidence source, k, classifier, claim stacking) are made by repeated
5-fold cross-validation on the training claims. The test set is scored once for the
chosen model, plus once with the annotated (gold) evidence for comparison.

Run: python -m claimcheck.verdict          (first run scores ~85k pairs, a few minutes on Apple MPS)
"""

from __future__ import annotations

import json
import pickle
from itertools import product
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from claimcheck import LABELS
from claimcheck.nli import nli_features

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "cache"
RESULTS = ROOT / "results"
SCORES_PATH = CACHE / "verdict_scores.npz"
MODEL_PATH = CACHE / "verdict_model.pkl"
N_CAND = 50
K_GRID = (3, 5, 10, 20)
SEED = 42


def compute_scores(claims, pool, gold_idx) -> dict:
    """Retrieve candidates, rerank and NLI-score them (cached to SCORES_PATH)."""
    if SCORES_PATH.exists():
        z = np.load(SCORES_PATH)
        if z["cand"].shape[0] == len(claims):
            return dict(z)
    from claimcheck.nli import NLIScorer, Reranker
    from claimcheck.retrieval import DenseRetriever, HybridRetriever, TfidfRetriever, top_k

    texts = [c.text for c in claims]
    retr = HybridRetriever(TfidfRetriever(pool), DenseRetriever(pool, cache=str(CACHE / "pool_minilm.npy")))
    cand = top_k(retr.scores(texts), N_CAND)
    q = [t for t in texts for _ in range(N_CAND)]
    flat = cand.ravel()
    print(f"reranking {len(flat):,} pairs ...", flush=True)
    rel = Reranker().scores(q, [pool[i] for i in flat]).reshape(cand.shape)
    # NLI only where it is used: the top MAX_K by hybrid rank or by rerank score
    kmax = max(K_GRID)
    need = np.zeros(cand.shape, dtype=bool)
    need[:, :kmax] = True
    np.put_along_axis(need, np.argsort(-rel, axis=1, kind="stable")[:, :kmax], True, axis=1)
    rows, cols = np.nonzero(need)
    print(f"NLI on {len(rows):,} candidate pairs ...", flush=True)
    nli = NLIScorer(batch_size=16)
    p_cand = np.full((*cand.shape, 3), np.nan, dtype=np.float32)
    p_cand[rows, cols] = nli.probs([pool[cand[r, c]] for r, c in zip(rows, cols)], [texts[r] for r in rows])
    gflat = [(ci, gi) for ci, g in enumerate(gold_idx) for gi in g]
    print(f"NLI on {len(gflat):,} gold pairs ...", flush=True)
    pg = nli.probs([pool[g] for _, g in gflat], [texts[c] for c, _ in gflat])
    p_gold = np.full((len(claims), 5, 3), np.nan, dtype=np.float32)
    fill = [0] * len(claims)
    for (c, _), row in zip(gflat, pg):
        p_gold[c, fill[c]] = row
        fill[c] += 1
    out = {"cand": cand, "rel": rel, "p_cand": p_cand, "p_gold": p_gold}
    np.savez(SCORES_PATH, **out)
    return out


def evidence_probs(s: dict, source: str, k: int) -> np.ndarray:
    """(n_claims, k, 3) NLI probs for the top-k sentences of one evidence source."""
    if source == "gold":
        return s["p_gold"][:, :k]
    if source == "hybrid":
        return s["p_cand"][:, :k]
    order = np.argsort(-s["rel"], axis=1, kind="stable")[:, :k]  # "rerank"
    return np.take_along_axis(s["p_cand"], order[..., None], axis=1)


def make_clf(kind: str):
    if kind == "lr":
        return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=5000, C=0.5))
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                          l2_regularization=1.0, class_weight="balanced", random_state=SEED)


def claim_probs(train_text, y_train, test_text):
    """Claim-only TF-IDF LR probabilities: out-of-fold on train, full-train fit for test."""
    from claimcheck.classifier import build_model, make_frame

    F_tr = make_frame(train_text, [[]] * len(train_text))
    F_te = make_frame(test_text, [[]] * len(test_text))
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    oof = cross_val_predict(build_model(0.0), F_tr, y_train, cv=cv, method="predict_proba")
    m = build_model(0.0).fit(F_tr, y_train)
    return oof, m.predict_proba(F_te), m


def main() -> dict:
    from claimcheck.classifier import plot_confusion
    from claimcheck.data import build_evidence_pool, load_claims, train_test_split_claims

    claims = load_claims()
    pool, index = build_evidence_pool(claims)
    train, test = train_test_split_claims(claims)
    pos = {c.claim_id: i for i, c in enumerate(claims)}
    tr, te = [pos[c.claim_id] for c in train], [pos[c.claim_id] for c in test]
    gold_idx = [[index[e.evidence_id] for e in c.evidences] for c in claims]
    s = compute_scores(claims, pool, gold_idx)

    y = np.array([c.label for c in claims])
    y_tr, y_te = y[tr], y[te]
    texts = np.array([c.text for c in claims], dtype=object)
    cp_tr, cp_te, claim_model = claim_probs(list(texts[tr]), y_tr, list(texts[te]))

    def X(source, k, use_claim, rows, cp):
        f = nli_features(evidence_probs(s, source, k)[rows])
        return np.hstack([f, cp]) if use_claim else f

    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    grid = {}
    for source, k, kind, use_claim in product(("hybrid", "rerank"), K_GRID, ("lr", "hgb"), (False, True)):
        Xtr = X(source, k, use_claim, tr, cp_tr)
        scores = []
        for a, b in cv.split(Xtr, y_tr):
            scores.append(f1_score(y_tr[b], make_clf(kind).fit(Xtr[a], y_tr[a]).predict(Xtr[b]), average="macro"))
        key = f"{source}|k={k}|{kind}|{'nli+claim' if use_claim else 'nli'}"
        grid[key] = round(float(np.mean(scores)), 3)
        print(f"  CV {key:32s} {grid[key]:.3f}", flush=True)

    best = max(grid, key=grid.get)
    source, k, kind, feats = best.split("|")
    k, use_claim = int(k[2:]), feats == "nli+claim"
    best_nli_only = max((g for g in grid if g.endswith("|nli")), key=grid.get)

    def fit_eval(src, kk, kd, uc):
        m = make_clf(kd).fit(X(src, kk, uc, tr, cp_tr), y_tr)
        pred = m.predict(X(src, kk, uc, te, cp_te))
        return m, pred, round(float(f1_score(y_te, pred, average="macro")), 3)

    model, pred, f1_best = fit_eval(source, k, kind, use_claim)
    s2, k2, kd2, _ = best_nli_only.split("|")
    _, _, f1_nli_only = fit_eval(s2, int(k2[2:]), kd2, False)
    gk = min(k, 5)
    _, pred_gold, f1_gold = fit_eval("gold", gk, kind, use_claim)

    results = {
        "cv_macro_f1": grid,
        "chosen": best,
        "test_macro_f1": {
            f"chosen ({best})": f1_best,
            f"best NLI-only by CV ({best_nli_only})": f1_nli_only,
            f"same model, gold annotated evidence (gold|k={gk}|{kind}|{feats})": f1_gold,
        },
    }
    report = classification_report(y_te, pred, labels=LABELS, zero_division=0)
    gold_report = classification_report(y_te, pred_gold, labels=LABELS, zero_division=0)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "verdict_metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    (RESULTS / "verdict_report.txt").write_text(
        f"Chosen model: {best}\n\n{report}\nSame model with the annotated (gold) evidence:\n\n{gold_report}")
    plot_confusion(confusion_matrix(y_te, pred, labels=LABELS), RESULTS / "confusion_matrix_nli.png",
                   f"NLI verdict, {source} top-{k} (macro-F1 {f1_best:.2f})")
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"model": model, "source": source, "k": k, "use_claim": use_claim,
                     "claim_model": claim_model}, f)
    print(json.dumps(results["test_macro_f1"], indent=2))
    print(report)
    return results


if __name__ == "__main__":
    main()
