"""Shared helpers for reproducibility: seeds, package versions and model logs."""
from __future__ import annotations

import importlib.metadata as metadata
import json
import logging
import platform
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)

TRACKED_PACKAGES = [
    "apify-client",
    "av",
    "faster-whisper",
    "matplotlib",
    "numpy",
    "pandas",
    "Pillow",
    "python-dotenv",
    "requests",
    "torch",
    "transformers",
    "ultralytics",
    "yt-dlp",
]
METADATA_PATH = Path("outputs/model_versions.json")


def set_seed(seed: int = 42) -> None:
    """Fix random seeds for Python, NumPy and PyTorch."""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def package_versions() -> dict[str, str]:
    """Return installed versions of the project packages."""
    versions: dict[str, str] = {}
    for name in TRACKED_PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def record_run(
    stage: str,
    models: dict[str, Any],
    metadata_path: str | Path = METADATA_PATH,
) -> None:
    """Save model names, revisions and package versions for one pipeline stage."""
    path = Path(metadata_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {}
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            data = {}
    data[stage] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "models": models,
        "packages": package_versions(),
    }
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
