"""Command line interface. DVC stages call these commands (see dvc.yaml)."""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from portfolio_simulation import pricing
from portfolio_simulation.benchmarks import (
    equal_weights,
    markowitz_long_only,
    merton_weights,
    optimal_fraction_numeric,
)
from portfolio_simulation.data import download_yahoo, load_prices, log_returns
from portfolio_simulation.monte_carlo import value_at_risk
from portfolio_simulation.rl.env import EnvConfig, SimulatedMarket
from portfolio_simulation.rl.evaluate import (
    WalkForwardConfig,
    performance_metrics,
    shrink_mu,
    simulate_policy,
    walk_forward,
)
from portfolio_simulation.rl.policy import ConstantWeights
from portfolio_simulation.rl.reinforce import ReinforceConfig, train_reinforce
from portfolio_simulation.simulation import calibrate, simulate_asset_paths
from portfolio_simulation.tracking import Tracker, data_fingerprint

MODEL_PATH = Path("data/processed/model.npz")
AGENT_PATH = Path("models/agent.npz")
TRADING_DAYS = 252


def load_params(path: str | Path = "params.yaml") -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")


def _tracker(p: dict, run_name: str, data_dir: Path | None = None) -> Tracker:
    t = p.get("tracking", {})
    tags = (
        {"data_sha256": data_fingerprint(data_dir)[:16]} if data_dir and data_dir.exists() else {}
    )
    return Tracker(
        t.get("experiment", "portfolio-rl"), run_name, t.get("uri"), t.get("enabled", True), tags
    )


def _scalars(record: dict) -> dict[str, float]:
    return {k: v for k, v in record.items() if isinstance(v, float)}


def _env_cfg(p: dict) -> EnvConfig:
    e = dict(p["env"])
    e["rf"] = e.pop("rf_annual", 0.0) / TRADING_DAYS
    return EnvConfig(**e)


# ------------------------------------------------------------------ stages


def cmd_download(p: dict, _: argparse.Namespace) -> None:
    d = p["data"]
    for ticker in d["tickers"]:
        print("downloaded", download_yahoo(ticker, Path(d["raw_dir"]), d["start"]))


def cmd_calibrate(p: dict, _: argparse.Namespace) -> None:
    d = p["data"]
    prices = load_prices(d["tickers"], Path(d["raw_dir"]))
    mu_hat, cov = calibrate(log_returns(prices).to_numpy())
    mu = shrink_mu(mu_hat, p["calibration"]["mu_shrinkage"])
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        MODEL_PATH,
        mu_hat=mu_hat,
        mu=mu,
        cov=cov,
        tickers=np.array(d["tickers"]),
        last_prices=prices.iloc[-1].to_numpy(),
        n_obs=len(prices) - 1,
    )
    print(f"saved {MODEL_PATH}: {len(prices) - 1} daily observations, {len(d['tickers'])} assets")


def _load_market() -> tuple[SimulatedMarket, np.lib.npyio.NpzFile]:
    m = np.load(MODEL_PATH)
    return SimulatedMarket(m["mu"], m["cov"]), m


def cmd_train(p: dict, _: argparse.Namespace) -> None:
    market, _model = _load_market()
    env_cfg, rl_cfg = _env_cfg(p), ReinforceConfig(**p["rl"])
    with _tracker(p, "train", Path(p["data"]["raw_dir"])) as tr:
        tr.log_params({"env": p["env"], "rl": p["rl"], "calibration": p["calibration"]})
        policy, history = train_reinforce(
            market, env_cfg, rl_cfg, callback=lambda i, rec: tr.log_metrics(_scalars(rec), step=i)
        )
        AGENT_PATH.parent.mkdir(parents=True, exist_ok=True)
        np.savez(AGENT_PATH, theta=policy.theta, features=env_cfg.features)

        mu, cov = market.mu, market.cov
        n = market.n_assets
        results = {
            "rl": simulate_policy(policy, market, env_cfg),
            "markowitz": simulate_policy(
                ConstantWeights(markowitz_long_only(mu, cov, env_cfg.rf)), market, env_cfg
            ),
            "equal_weight": simulate_policy(ConstantWeights(equal_weights(n)), market, env_cfg),
        }
        metrics = {f"sim_log_growth_{k}": v["mean_log_growth"] for k, v in results.items()}
        metrics["final_train_mean_reward"] = history[-1]["mean_reward"]
        tr.log_metrics(metrics)
        _write_json(Path("metrics/train.json"), metrics)
        tr.log_artifact(AGENT_PATH)
    print(json.dumps(metrics, indent=2))


def cmd_evaluate(p: dict, _: argparse.Namespace) -> None:
    import pandas as pd

    d, ev = p["data"], p["evaluate"]
    prices = load_prices(d["tickers"], Path(d["raw_dir"]))
    lr = log_returns(prices).to_numpy()
    env_cfg = _env_cfg(p)
    rl_cfg = ReinforceConfig(**{**p["rl"], "iterations": ev["rl_iterations"]})
    wf_cfg = WalkForwardConfig(
        ev["train_window"], ev["test_window"], p["calibration"]["mu_shrinkage"], ev["gamma_risk"]
    )
    with _tracker(p, "walk_forward", Path(d["raw_dir"])) as tr:
        tr.log_params({"env": p["env"], "rl": rl_cfg.to_dict(), "evaluate": ev})
        res = walk_forward(lr, env_cfg, rl_cfg, wf_cfg)
        metrics: dict[str, float] = {"n_folds": float(len(res["folds"]))}
        for name, g in res["growth"].items():
            for k, v in performance_metrics(g, res["turnover"][name]).items():
                metrics[f"oos_{name}_{k}"] = v
        tr.log_metrics(metrics)
        _write_json(Path("metrics/walk_forward.json"), metrics)

        n_oos = len(next(iter(res["growth"].values())))
        first = res["folds"][0]["test_start"]
        idx = prices.index[1:][first : first + n_oos]  # only complete test blocks are traded
        frame = pd.DataFrame({k: np.exp(np.cumsum(v)) for k, v in res["growth"].items()}, index=idx)
        Path("reports").mkdir(exist_ok=True)
        frame.to_csv("reports/walk_forward_wealth.csv", index_label="Date")
        _plot_wealth(frame, Path("reports/walk_forward.png"))
        tr.log_artifact("reports/walk_forward_wealth.csv")
        tr.log_artifact("reports/walk_forward.png")
    print(json.dumps(metrics, indent=2))


def _plot_wealth(frame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ax = frame.plot(figsize=(9, 4.5), title="Walk-forward: wartość portfela (start = 1)")
    ax.set_ylabel("wartość")
    ax.figure.tight_layout()
    ax.figure.savefig(path, dpi=130)
    plt.close(ax.figure)


def cmd_merton_check(p: dict, _: argparse.Namespace) -> None:
    c = p["merton_check"]
    mu, sigma = c["mu_annual"] / TRADING_DAYS, c["sigma_daily"]
    market = SimulatedMarket(np.array([mu]), np.array([[sigma**2]]))
    env_cfg = EnvConfig(cost=0.0, features="bias", horizon=c["horizon"], batch=c["batch"])
    rl_cfg = ReinforceConfig(iterations=c["iterations"], lr=c["lr"], seed=c["seed"])
    with _tracker(p, "merton_check") as tr:
        tr.log_params({"merton_check": c})
        policy, _ = train_reinforce(
            market, env_cfg, rl_cfg, callback=lambda i, r: tr.log_metrics(_scalars(r), step=i)
        )
        learned = float(policy.weights(np.ones((1, 1)))[0, 0])
        exact = optimal_fraction_numeric(mu, sigma, 0.0, (0.0, 1.0))
        closed = float(merton_weights(np.array([mu]), np.array([[sigma**2]]), 0.0)[0])
        metrics = {
            "learned_fraction": learned,
            "exact_fraction": exact,
            "merton_closed_form": closed,
            "abs_error": abs(learned - exact),
        }
        tr.log_metrics(metrics)
        _write_json(Path("metrics/merton.json"), metrics)
    print(json.dumps(metrics, indent=2))


# ------------------------------------------------------------------ tools


def cmd_var(p: dict, a: argparse.Namespace) -> None:
    """Distribution forecast (not a point forecast) of an equal-weight portfolio's value."""
    m = np.load(MODEL_PATH)
    mu, cov, s0 = m["mu"], m["cov"], m["last_prices"]
    # for risk reporting use the *unshrunk* estimate of the drift
    mu = m["mu_hat"] if a.raw_mu else mu
    rng = np.random.default_rng(a.seed)
    shares = equal_weights(len(mu)) * a.value / s0
    paths = simulate_asset_paths(s0, mu, cov, a.horizon, a.paths, rng)
    final = paths[:, -1, :] @ shares
    var = value_at_risk(final, a.value, a.alpha)
    es = a.value - final[final <= np.quantile(final, a.alpha)].mean()
    q = np.quantile(final, [0.05, 0.25, 0.5, 0.75, 0.95])
    print(f"Portfel równych udziałów, wartość {a.value:,.0f}, horyzont {a.horizon} dni")
    print(f"VaR {a.alpha:.0%}: {var:,.0f}   ES {a.alpha:.0%}: {es:,.0f}")
    print("Kwantyle wartości końcowej (5/25/50/75/95%): " + " / ".join(f"{x:,.0f}" for x in q))


def cmd_price(_: dict, a: argparse.Namespace) -> None:
    s0, sigma = a.s0, a.sigma
    if a.ticker:
        m = np.load(MODEL_PATH)
        i = list(m["tickers"]).index(a.ticker)
        s0 = float(m["last_prices"][i])
        sigma = float(np.sqrt(m["cov"][i, i] * TRADING_DAYS))
    k = a.strike if a.strike else s0
    rng = np.random.default_rng(a.seed)
    print(f"S0={s0:.2f} K={k:.2f} r={a.rate:.3f} sigma={sigma:.3f} T={a.maturity:.2f}")
    if a.kind == "european":
        mc = pricing.mc_european_call(s0, k, a.rate, sigma, a.maturity, a.paths, rng)
        print(
            f"Call europejski: BS {pricing.bs_call(s0, k, a.rate, sigma, a.maturity):.4f}"
            f" | MC {mc.value:.4f} ± {1.96 * mc.se:.4f}"
        )
        d = pricing.mc_delta_pathwise(s0, k, a.rate, sigma, a.maturity, a.paths, rng)
        v = pricing.mc_vega_pathwise(s0, k, a.rate, sigma, a.maturity, a.paths, rng)
        print(
            f"Delta: BS {pricing.bs_delta(s0, k, a.rate, sigma, a.maturity):.4f} | MC {d.value:.4f}"
        )
        print(
            f"Vega:  BS {pricing.bs_vega(s0, k, a.rate, sigma, a.maturity):.4f} | MC {v.value:.4f}"
        )
    else:
        mc = pricing.mc_asian_call(s0, k, a.rate, sigma, a.maturity, a.monitoring, a.paths, rng)
        print(f"Call azjatycki (średnia arytm.): MC {mc.value:.4f} ± {1.96 * mc.se:.4f}")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="portfolio-simulation", description=__doc__)
    ap.add_argument("--params", default="params.yaml")
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("download", "calibrate", "train", "evaluate", "merton-check"):
        sub.add_parser(name)
    v = sub.add_parser("var", help="VaR/ES and quantile forecast of an equal-weight portfolio")
    v.add_argument("--value", type=float, default=100_000)
    v.add_argument("--horizon", type=int, default=21)
    v.add_argument("--alpha", type=float, default=0.05)
    v.add_argument("--paths", type=int, default=100_000)
    v.add_argument("--seed", type=int, default=0)
    v.add_argument("--raw-mu", action="store_true", help="use unshrunk drift estimate")
    o = sub.add_parser("price", help="option price by Monte Carlo vs Black-Scholes")
    o.add_argument("--kind", choices=["european", "asian"], default="european")
    o.add_argument("--ticker", help="take S0 and sigma from the calibrated model")
    o.add_argument("--s0", type=float, default=100.0)
    o.add_argument("--strike", type=float, default=0.0, help="default: at the money")
    o.add_argument("--rate", type=float, default=0.04)
    o.add_argument("--sigma", type=float, default=0.25)
    o.add_argument("--maturity", type=float, default=0.5, help="years")
    o.add_argument("--monitoring", type=int, default=50, help="averaging dates (asian)")
    o.add_argument("--paths", type=int, default=200_000)
    o.add_argument("--seed", type=int, default=0)
    return ap


COMMANDS = {
    "download": cmd_download,
    "calibrate": cmd_calibrate,
    "train": cmd_train,
    "evaluate": cmd_evaluate,
    "merton-check": cmd_merton_check,
    "var": cmd_var,
    "price": cmd_price,
}


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    params = load_params(args.params) if Path(args.params).exists() else {}
    COMMANDS[args.command](params, args)


if __name__ == "__main__":
    main()
