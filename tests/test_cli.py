import json

from eth_bilstm.cli import main


def test_cli_benchmark_json(capsys):
    rc = main(["benchmark", "--n", "300", "--epochs", "2",
               "--hidden", "4", "--window", "10", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert "synthetic" in payload["data"]
    assert set(payload["scores"]["test"]) == {"bilstm", "ridge", "persistence"}


def test_cli_missing_csv_returns_error(capsys):
    rc = main(["benchmark", "--csv", "/nonexistent/eth.csv"])
    assert rc == 2
    assert "error" in capsys.readouterr().err
