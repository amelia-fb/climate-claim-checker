from claimcheck.classifier import SEP, build_model, make_input


def test_make_input_joins_evidence():
    assert make_input("c", ["a", "b"]) == "c" + SEP + "a" + SEP + "b"


def test_model_fits_and_predicts_labels():
    X = ["warming is real", "warming is real indeed", "warming is a hoax", "warming hoax lie"] * 3
    y = ["SUPPORTS", "SUPPORTS", "REFUTES", "REFUTES"] * 3
    m = build_model().fit(X, y)
    assert set(m.predict(X)) <= {"SUPPORTS", "REFUTES"}


def test_weighted_model_uses_both_columns():
    import pandas as pd

    F = pd.DataFrame({"claim": ["warming real", "warming hoax"] * 6,
                      "evidence": ["temps rise", "no change"] * 6})
    y = ["SUPPORTS", "REFUTES"] * 6
    m = build_model(0.3).fit(F, y)
    assert list(m.predict(F[:2])) == ["SUPPORTS", "REFUTES"]
