import numpy as np

from claimcheck.nli import nli_features, rerank


def test_rerank_orders_candidates_by_score():
    cand = np.array([[10, 11, 12]])
    rel = np.array([[0.1, 0.9, 0.5]])
    assert rerank(cand, rel).tolist() == [[11, 12, 10]]


def test_nli_features_flag_disputed_evidence():
    # one strongly entailing and one strongly contradicting sentence
    disputed = np.array([[[0.9, 0.05, 0.05], [0.05, 0.05, 0.9], [0.1, 0.8, 0.1]]])
    neutral = np.array([[[0.1, 0.8, 0.1]] * 3])
    f_d, f_n = nli_features(disputed)[0], nli_features(neutral)[0]
    assert f_d.shape == f_n.shape
    assert f_d[7] > 0.8 and f_n[7] < 0.2  # min(max entail, max contradict)
