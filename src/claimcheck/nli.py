"""Cross-encoder scoring: NLI probabilities and retrieval reranking for (claim, sentence) pairs.

Both models read the claim and the evidence sentence together, unlike the bag-of-words
classifier, so they can tell "X causes Y" from "X does not cause Y".
"""

from __future__ import annotations

import numpy as np

NLI_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
NLI_ORDER = ("entailment", "neutral", "contradiction")


def pick_device(device: str | None = None) -> str:
    if device:
        return device
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


class NLIScorer:
    """Returns P(entailment), P(neutral), P(contradiction) for each (premise, hypothesis) pair.

    The evidence sentence is the premise and the claim is the hypothesis.
    """

    def __init__(self, model_name: str = NLI_MODEL, device: str | None = None, batch_size: int = 16, progress: bool = True):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = pick_device(device)
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device).eval()
        id2label = {i: l.lower() for i, l in self.model.config.id2label.items()}
        self.cols = [next(i for i, l in id2label.items() if l == name) for name in NLI_ORDER]
        self.batch_size = batch_size
        self.progress = progress

    def probs(self, evidence: list[str], claims: list[str]) -> np.ndarray:
        import torch

        out = []
        # sort by length so batches pad less
        order = np.argsort([len(e) + len(c) for e, c in zip(evidence, claims)])
        for s in range(0, len(order), self.batch_size):
            idx = order[s : s + self.batch_size]
            enc = self.tok([evidence[i] for i in idx], [claims[i] for i in idx], return_tensors="pt",
                           padding=True, truncation=True, max_length=256).to(self.device)
            with torch.no_grad():
                p = torch.softmax(self.model(**enc).logits.float(), dim=-1).cpu().numpy()
            out.append(p[:, self.cols])
            if self.progress and (s // self.batch_size) % 200 == 0:
                print(f"  NLI {s + len(idx):,}/{len(order):,}", flush=True)
        res = np.empty((len(order), 3), dtype=np.float32)
        res[order] = np.concatenate(out) if out else res
        return res


class Reranker:
    """MS MARCO cross-encoder: relevance score for (query, passage) pairs."""

    def __init__(self, model_name: str = RERANK_MODEL, device: str | None = None):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, device=pick_device(device))

    def scores(self, queries: list[str], passages: list[str]) -> np.ndarray:
        return np.asarray(self.model.predict(list(zip(queries, passages)), batch_size=128))


def rerank(candidates: np.ndarray, rel: np.ndarray) -> np.ndarray:
    """Reorder each row of candidate pool indices by the cross-encoder score (best first)."""
    order = np.argsort(-rel, axis=1, kind="stable")
    return np.take_along_axis(candidates, order, axis=1)


def nli_features(p: np.ndarray) -> np.ndarray:
    """Aggregate per-sentence NLI probabilities into a fixed-length vector per claim.

    p: (n_claims, k, 3) probabilities in NLI_ORDER, sentences in rank order.
    DISPUTED claims should show both a strong entailment and a strong contradiction.
    """
    ent, neu, con = p[..., 0], p[..., 1], p[..., 2]
    max_e, max_c = ent.max(1), con.max(1)
    feats = [
        max_e, max_c, ent.mean(1), con.mean(1), neu.mean(1),
        (ent > 0.5).mean(1), (con > 0.5).mean(1),
        np.minimum(max_e, max_c),            # both sides strongly present -> disputed
        max_e - max_c,
        p[:, 0, 0], p[:, 0, 2],              # top-ranked sentence
        (ent - con).sum(1) / p.shape[1],
    ]
    return np.stack(feats, axis=1)
