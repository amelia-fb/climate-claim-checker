import numpy as np

from claimcheck.retrieval import TfidfRetriever, recall_at_k, top_k


def test_top_k_orders_best_first():
    s = np.array([[0.1, 0.9, 0.5, 0.7]])
    assert top_k(s, 3).tolist() == [[1, 3, 2]]


def test_recall_and_hit():
    ranked = np.array([[0, 1, 2], [3, 4, 5]])
    gold = [{0, 9}, {7}]
    rec, hit = recall_at_k(ranked, gold, 3)
    assert rec == 0.25 and hit == 0.5


def test_tfidf_finds_matching_sentence():
    pool = ["sea levels are rising", "polar bears hunt seals", "carbon dioxide traps heat"]
    r = TfidfRetriever(pool)
    assert top_k(r.scores(["are polar bears in danger"]), 1)[0, 0] == 1
