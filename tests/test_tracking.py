import pytest

from portfolio_simulation.tracking import Tracker, data_fingerprint, flatten


def test_flatten_nested_dict():
    assert flatten({"a": {"b": 1, "c": {"d": 2}}, "e": 3}) == {"a.b": 1, "a.c.d": 2, "e": 3}


def test_data_fingerprint_changes_with_content(tmp_path):
    (tmp_path / "a.csv").write_text("1,2")
    before = data_fingerprint(tmp_path)
    assert before == data_fingerprint(tmp_path)
    (tmp_path / "a.csv").write_text("1,3")
    assert before != data_fingerprint(tmp_path)


def test_disabled_tracker_records_in_memory():
    with Tracker("exp", enabled=False) as tr:
        tr.log_params({"rl": {"lr": 0.1}})
        tr.log_metric("loss", 1.0, step=0)
        tr.log_metric("loss", float("nan"), step=1)  # non-finite values are skipped
    assert not tr.active
    assert tr.params == {"rl.lr": 0.1}
    assert tr.metrics == {"loss": [(0, 1.0)]}
    assert "git_commit" in tr.tags


def test_mlflow_roundtrip(tmp_path):
    mlflow = pytest.importorskip("mlflow")
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    with Tracker("test-exp", "run", uri=uri) as tr:
        assert tr.active
        tr.log_params({"a": {"b": 1}})
        tr.log_metric("m", 0.5, step=1)
        run_id = mlflow.active_run().info.run_id
    run = mlflow.MlflowClient(uri).get_run(run_id)
    assert run.data.params["a.b"] == "1"
    assert run.data.metrics["m"] == 0.5
    assert "git_commit" in run.data.tags
