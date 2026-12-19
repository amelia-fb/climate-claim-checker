import claimcheck


def test_labels_defined():
    assert claimcheck.LABELS == ["SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO", "DISPUTED"]
