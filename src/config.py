"""Load configs/config.yaml so every script uses the same settings."""
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


def load_config() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


def path(relative: str) -> Path:
    """Turn a path from the config into a full path inside the project."""
    return PROJECT_ROOT / relative