from claimcheck.data import build_evidence_pool, parse_records, train_test_split_claims


def _record(cid, label, ev_ids):
    return {
        "claim_id": cid,
        "claim": f"claim {cid}",
        "claim_label": label,
        "evidences": [
            {"evidence_id": e, "article": "A", "evidence": f"text {e}", "evidence_label": 2}
            for e in ev_ids
        ],
    }


def _claims():
    recs = [_record(str(i), i % 4, [f"e{i}", f"e{i + 1}"]) for i in range(40)]
    return parse_records(recs)


def test_parse_maps_labels():
    c = _claims()[1]
    assert c.label == "REFUTES"
    assert c.evidences[0].label == "NOT_ENOUGH_INFO"


def test_pool_deduplicates():
    texts, index = build_evidence_pool(_claims())
    assert len(texts) == 41  # e0..e40, shared ids counted once
    assert texts[index["e5"]] == "text e5"


def test_split_is_disjoint_and_stratified():
    claims = _claims()
    train, test = train_test_split_claims(claims, test_size=0.2, seed=0)
    assert len(train) + len(test) == len(claims)
    assert not {c.claim_id for c in train} & {c.claim_id for c in test}
    for label in ["SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO", "DISPUTED"]:
        assert sum(c.label == label for c in test) == 2


def test_split_is_reproducible():
    a = train_test_split_claims(_claims(), seed=1)[1]
    b = train_test_split_claims(_claims(), seed=1)[1]
    assert [c.claim_id for c in a] == [c.claim_id for c in b]
