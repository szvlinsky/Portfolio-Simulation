# portfolio-simulation

Monte Carlo, wycena opcji i Reinforcement Learning (REINFORCE w NumPy, jawne gradienty) dla portfela spółek GPW.
Projekt z Analizy Matematycznej z zastosowaniami. Raporty: `notebooks/01_monte_carlo.ipynb`, `notebooks/02_reinforcement_learning.ipynb`.

## Instalacja

```bash
uv sync --group mlops
```

## Testy

```bash
uv run pytest                                   # szybkie testy
uv run pytest -m slow                           # zbieżność RL do rozwiązania Mertona (~10 s)
uv run pytest --cov=portfolio_simulation        # z pokryciem
uv run ruff check .                             # lint
```

CI (`.github/workflows/ci.yml`): lint + testy przy każdym pushu/PR; testy wolne i bramka jakości po pushu na `main`.

## Pipeline (DVC + MLflow)

Jednorazowo: `uv run dvc init && uv run dvc add data/raw` (jeśli `data/raw` było w gicie: najpierw `git rm -r --cached data/raw`).

```bash
uv run dvc repro                                # calibrate -> train -> evaluate, merton_check
uv run dvc metrics show                         # metryki z metrics/*.json
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Hiperparametry: `params.yaml`. Bez zainstalowanego MLflow wszystko działa, tylko bez logowania.

## Narzędzia (CLI)

```bash
uv run portfolio-simulation var --horizon 21         # VaR/ES i kwantyle portfela
uv run portfolio-simulation price --ticker kgh       # cena opcji MC vs Black-Scholes, delta, vega
```
