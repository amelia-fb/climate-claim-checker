"""Load Climate-FEVER, build the evidence pool and split claims into train/test."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from claimcheck import LABELS

DATASET_ID = "tdiggelm/climate_fever"
EVIDENCE_LABELS = ["SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"]
CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "cache"


@dataclass
class Evidence:
    evidence_id: str
    article: str
    text: str
    label: str


@dataclass
class Claim:
    claim_id: str
    text: str
    label: str
    evidences: list[Evidence] = field(default_factory=list)


def parse_records(records) -> list[Claim]:
    """Turn raw dataset rows (dicts) into Claim objects with string labels."""
    claims = []
    for r in records:
        evs = [
            Evidence(
                evidence_id=e["evidence_id"],
                article=e["article"],
                text=e["evidence"],
                label=EVIDENCE_LABELS[e["evidence_label"]],
            )
            for e in r["evidences"]
        ]
        claims.append(Claim(str(r["claim_id"]), r["claim"], LABELS[r["claim_label"]], evs))
    return claims


def load_claims(cache_dir: Path | str = CACHE_DIR) -> list[Claim]:
    """Download (or read from cache) the 1,535 Climate-FEVER claims."""
    from datasets import load_dataset

    ds = load_dataset(DATASET_ID, cache_dir=str(cache_dir))["test"]
    return parse_records(ds)


def build_evidence_pool(claims: list[Claim]) -> tuple[list[str], dict[str, int]]:
    """Return the de-duplicated list of evidence sentences and an id -> index map.

    Every evidence sentence from every claim goes in the pool, so retrieval has to
    pick the right sentences out of ~5.2k unique candidates, not just the claim's own five.
    """
    texts: list[str] = []
    index: dict[str, int] = {}
    for c in claims:
        for e in c.evidences:
            if e.evidence_id not in index:
                index[e.evidence_id] = len(texts)
                texts.append(e.text)
    return texts, index


def train_test_split_claims(
    claims: list[Claim], test_size: float = 0.2, seed: int = 42
) -> tuple[list[Claim], list[Claim]]:
    """Split by claim, stratified on claim label, so no claim appears in both sets."""
    rng = np.random.default_rng(seed)
    train, test = [], []
    for label in LABELS:
        group = [c for c in claims if c.label == label]
        order = rng.permutation(len(group))
        n_test = round(len(group) * test_size)
        test += [group[i] for i in order[:n_test]]
        train += [group[i] for i in order[n_test:]]
    return train, test
