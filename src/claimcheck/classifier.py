"""Claim verdict classifier: TF-IDF on claim + retrieved evidence, class-weighted LR.

Claim and evidence get separate TF-IDF vectorisers; the evidence block is down-weighted
by EVIDENCE_WEIGHT, chosen by 5-fold cross-validation on the training claims only.

Train/evaluate with: python -m claimcheck.classifier
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline

from claimcheck import LABELS

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
MODEL_PATH = ROOT / "data" / "cache" / "claimcheck_model.pkl"
EVIDENCE_K = 5
SEP = " [EV] "
WEIGHT_GRID = (0.0, 0.3, 0.5, 1.0)


def make_input(claim: str, evidence: list[str]) -> str:
    return claim + SEP + SEP.join(evidence)


def _tfidf() -> TfidfVectorizer:
    return TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)


def build_model(evidence_weight: float | None = None) -> object:
    """None: one vectoriser over a single text column (or list of strings).

    A float: expects a DataFrame with "claim" and "evidence" columns and gives each its
    own vectoriser, scaling the evidence features by evidence_weight (0 = claim only).
    """
    lr = LogisticRegression(class_weight="balanced", max_iter=3000, C=1.0)
    if evidence_weight is None:
        return make_pipeline(_tfidf(), lr)
    parts = [("claim", _tfidf(), "claim")]
    weights = {"claim": 1.0}
    if evidence_weight > 0:
        parts.append(("evidence", _tfidf(), "evidence"))
        weights["evidence"] = evidence_weight
    return make_pipeline(ColumnTransformer(parts, transformer_weights=weights), lr)


def make_frame(claims: list[str], evidence: list[list[str]]) -> pd.DataFrame:
    return pd.DataFrame({"claim": claims, "evidence": [" ".join(e) for e in evidence]})


def plot_confusion(cm: np.ndarray, path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    ax.imshow(cm, cmap="Blues")
    short = ["SUP", "REF", "NEI", "DIS"]
    ax.set_xticks(range(4), short)
    ax.set_yticks(range(4), short)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> dict:
    from claimcheck.data import build_evidence_pool, load_claims, train_test_split_claims
    from claimcheck.retrieval import DenseRetriever, HybridRetriever, TfidfRetriever, top_k

    claims = load_claims()
    pool, _ = build_evidence_pool(claims)
    train, test = train_test_split_claims(claims)
    retriever = HybridRetriever(TfidfRetriever(pool), DenseRetriever(pool))

    def retrieve(cs):
        ranked = top_k(retriever.scores([c.text for c in cs]), EVIDENCE_K)
        return [[pool[i] for i in row] for row in ranked]

    ev_train, ev_test = retrieve(train), retrieve(test)
    y_train, y_test = [c.label for c in train], [c.label for c in test]
    F_train = make_frame([c.text for c in train], ev_train)
    F_test = make_frame([c.text for c in test], ev_test)

    def macro(model, X):
        return f1_score(y_test, model.fit(X[0], y_train).predict(X[1]), average="macro")

    results = {"majority": macro(DummyClassifier(strategy="most_frequent"), (F_train, F_test))}
    results["claim_only"] = macro(build_model(0.0), (F_train, F_test))
    concat = [make_input(c.text, e) for c, e in zip(train, ev_train)], [
        make_input(c.text, e) for c, e in zip(test, ev_test)
    ]
    results["claim_evidence_concat"] = macro(build_model(), concat)

    cv = {w: cross_val_score(build_model(w), F_train, y_train, cv=5, scoring="f1_macro").mean()
          for w in WEIGHT_GRID}
    best_w = max(cv, key=cv.get)
    model = build_model(best_w).fit(F_train, y_train)
    pred = model.predict(F_test)
    results["claim_evidence_weighted"] = f1_score(y_test, pred, average="macro")
    results = {f"{k}_macro_f1": round(float(v), 3) for k, v in results.items()}
    results["cv_macro_f1_by_evidence_weight"] = {str(w): round(float(v), 3) for w, v in cv.items()}
    results["chosen_evidence_weight"] = best_w
    report = classification_report(y_test, pred, labels=LABELS, zero_division=0)

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "classifier_metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    (RESULTS / "classifier_report.txt").write_text(report)
    cm = confusion_matrix(y_test, pred, labels=LABELS)
    plot_confusion(cm, RESULTS / "confusion_matrix.png",
                   f"Claim + top-{EVIDENCE_K} evidence, w={best_w} "
                   f"(macro-F1 {results['claim_evidence_weighted_macro_f1']:.2f})")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"model": model, "evidence_k": EVIDENCE_K}, f)
    print(json.dumps(results, indent=2))
    print(report)
    return results


if __name__ == "__main__":
    main()
