"""Utilities for per-run experiment folders and metadata logging."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Mapping, Any


def create_experiment_dir(base_dir: str = "experiments", prefix: str | None = None) -> Path:
    root = Path(base_dir)
    root.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_name = timestamp if not prefix else f"{timestamp}_{prefix}"
    experiment_dir = root / experiment_name
    suffix = 1
    while experiment_dir.exists():
        experiment_dir = root / f"{experiment_name}_{suffix:02d}"
        suffix += 1

    experiment_dir.mkdir(parents=True, exist_ok=False)
    return experiment_dir


def write_hyperparameters(path: Path, hyperparameters: Mapping[str, Any]) -> None:
    lines = []
    for key in sorted(hyperparameters):
        value = hyperparameters[key]
        lines.append(f"{key}: {value}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
