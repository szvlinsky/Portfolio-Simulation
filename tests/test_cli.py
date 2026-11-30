"""End-to-end smoke test of the pipeline stages on a tiny synthetic dataset."""

import json
import os

import numpy as np
import pandas as pd
import pytest
import yaml

from portfolio_simulation import cli
from portfolio_simulation.simulation import simulate_asset_paths

PARAMS = {
    "data": {"tickers": ["aaa", "bbb"], "raw_dir": "data/raw", "start": "2019-01-01"},
    "calibration": {"mu_shrinkage": 0.5},
    "env": {
        "cost": 0.001,
        "rf_annual": 0.0,
        "window": 5,
        "features": "weights",
        "horizon": 8,
        "batch": 32,
    },
    "rl": {
        "iterations": 3,
        "gamma": 0.95,
        "sigma": 0.2,
        "lr": 1.0,
        "lr_tau": 100.0,
        "lr_kappa": 0.6,
        "optimizer": "sgd",
        "baseline": "reference",
        "seed": 0,
    },
    "evaluate": {"train_window": 120, "test_window": 30, "rl_iterations": 2, "gamma_risk": 1.0},
    "merton_check": {
        "mu_annual": 0.08,
        "sigma_daily": 0.02,
        "iterations": 3,
        "batch": 32,
        "horizon": 4,
        "lr": 1.0,
        "seed": 1,
    },
    "tracking": {"enabled": False, "experiment": "t", "uri": "sqlite:///unused.db"},
}


@pytest.fixture
def workdir(tmp_path):
    old = os.getcwd()
    os.chdir(tmp_path)
    (tmp_path / "data" / "raw").mkdir(parents=True)
    rng = np.random.default_rng(0)
    cov = np.array([[4e-4, 1e-4], [1e-4, 9e-4]])
    paths = simulate_asset_paths(np.array([100.0, 50.0]), np.zeros(2), cov, 220, 1, rng)[0]
    dates = pd.bdate_range("2024-01-01", periods=len(paths))
    for i, t in enumerate(["aaa", "bbb"]):
        pd.DataFrame({"Date": dates, "Close": paths[:, i]}).to_csv(
            tmp_path / f"data/raw/{t}.csv", index=False
        )
    (tmp_path / "params.yaml").write_text(yaml.safe_dump(PARAMS))
    yield tmp_path
    os.chdir(old)


def test_pipeline_stages_produce_artifacts(workdir):
    for stage in ("calibrate", "train", "evaluate", "merton-check"):
        cli.main([stage])
    assert (workdir / "data/processed/model.npz").exists()
    assert (workdir / "models/agent.npz").exists()
    assert "sim_log_growth_rl" in json.loads((workdir / "metrics/train.json").read_text())
    wf = json.loads((workdir / "metrics/walk_forward.json").read_text())
    assert wf["n_folds"] == 3 and "oos_equal_weight_sharpe" in wf
    assert (workdir / "reports/walk_forward.png").exists()
    assert 0 <= json.loads((workdir / "metrics/merton.json").read_text())["learned_fraction"] <= 1


def test_tools_print_results(workdir, capsys):
    cli.main(["calibrate"])
    cli.main(["var", "--paths", "2000", "--horizon", "5"])
    cli.main(["price", "--paths", "5000"])
    cli.main(["price", "--kind", "asian", "--ticker", "aaa", "--paths", "2000"])
    out = capsys.readouterr().out
    assert "VaR" in out and "BS" in out and "azjatycki" in out
