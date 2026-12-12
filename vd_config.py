"""Shared config handling for daemon.py (venv Python) and tray.py (system Python).

Stdlib only, so both interpreters can import it.

`config.json` and `glossary.txt` are personal files and are not tracked by git.
On first start they are created from `config.example.json` / `glossary.example.txt`.
Keys missing from an existing `config.json` fall back to the example values,
so new options added in later versions work without editing your config.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

APP_DIR = Path(__file__).resolve().parent
CONFIG_PATH = APP_DIR / "config.json"
CONFIG_EXAMPLE_PATH = APP_DIR / "config.example.json"
GLOSSARY_PATH = APP_DIR / "glossary.txt"
GLOSSARY_EXAMPLE_PATH = APP_DIR / "glossary.example.txt"


def ensure_user_files() -> None:
    """Create config.json / glossary.txt from the example files if they don't exist yet."""
    for target, example in ((CONFIG_PATH, CONFIG_EXAMPLE_PATH), (GLOSSARY_PATH, GLOSSARY_EXAMPLE_PATH)):
        if not target.exists() and example.exists():
            shutil.copyfile(example, target)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    """Return example defaults overlaid with the user's config."""
    ensure_user_files()
    cfg = _read_json(CONFIG_EXAMPLE_PATH)
    cfg.update(_read_json(path))
    return cfg


def save_config(cfg: dict[str, Any], path: Path = CONFIG_PATH) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
