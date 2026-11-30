"""Experiment tracking with MLflow, degrading gracefully to an in-memory recorder.

Every run is tagged with the git commit and a SHA-256 fingerprint of the input data, so a
result can be traced back to the exact code and data (DVC versions the same data files).
"""

import hashlib
import math
import os
import subprocess
from pathlib import Path
from typing import Any, Self


def git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=5
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def data_fingerprint(path: Path) -> str:
    """SHA-256 over file names and contents under `path` (a file or a directory)."""
    h = hashlib.sha256()
    files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
    for f in files:
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """{'a': {'b': 1}} -> {'a.b': 1}."""
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


class Tracker:
    """Context manager logging params/metrics/artifacts to MLflow when it is available.

    With `enabled=False` or without mlflow installed, everything is recorded in
    `self.params` / `self.metrics` only, so code never depends on the tracking backend.
    """

    def __init__(
        self,
        experiment: str,
        run_name: str | None = None,
        uri: str | None = None,
        enabled: bool = True,
        tags: dict[str, str] | None = None,
    ):
        self.experiment, self.run_name = experiment, run_name
        self.uri = os.environ.get("MLFLOW_TRACKING_URI", uri or "sqlite:///mlflow.db")
        self.enabled = enabled
        self.tags = {"git_commit": git_commit() or "unknown", **(tags or {})}
        self.params: dict[str, Any] = {}
        self.metrics: dict[str, list[tuple[int, float]]] = {}
        self._mlflow: Any = None

    @property
    def active(self) -> bool:
        return self._mlflow is not None

    def __enter__(self) -> Self:
        if self.enabled:
            try:
                import mlflow

                mlflow.set_tracking_uri(self.uri)
                mlflow.set_experiment(self.experiment)
                mlflow.start_run(run_name=self.run_name)
                mlflow.set_tags(self.tags)
                self._mlflow = mlflow
            except ImportError:
                print("[tracking] mlflow not installed - metrics kept in memory only")
        return self

    def __exit__(self, *exc: object) -> None:
        if self._mlflow is not None:
            self._mlflow.end_run()
            self._mlflow = None

    def log_params(self, params: dict[str, Any]) -> None:
        flat = flatten(params)
        self.params.update(flat)
        if self._mlflow is not None:
            self._mlflow.log_params({k: str(v) for k, v in flat.items()})

    def log_metric(self, key: str, value: float, step: int = 0) -> None:
        if not math.isfinite(value):
            return
        self.metrics.setdefault(key, []).append((step, float(value)))
        if self._mlflow is not None:
            self._mlflow.log_metric(key, float(value), step=step)

    def log_metrics(self, metrics: dict[str, float], step: int = 0) -> None:
        for k, v in metrics.items():
            self.log_metric(k, v, step)

    def log_artifact(self, path: Path | str) -> None:
        if self._mlflow is not None and Path(path).exists():
            self._mlflow.log_artifact(str(path))
