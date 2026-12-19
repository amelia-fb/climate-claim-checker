from pathlib import Path

import claimcheck.__main__ as cli


def test_cli_without_model_explains_what_to_run(monkeypatch, capsys):
    monkeypatch.setattr(cli, "MODEL_PATH", Path("/nonexistent/model.pkl"))
    assert cli.main(["some claim"]) == 1
    assert "python -m claimcheck.classifier" in capsys.readouterr().err
