"""Settings, and where things live on disk."""

import json
import os
import sys
from pathlib import Path

APP_NAME = "NeoTranscribe"
OLD_APP_NAME = "VoxtralTranscriber"   # what the app was called until Aug 2026


def app_dir() -> Path:
    """The folder the app itself is in."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def output_dir() -> Path:
    return app_dir() / "Output"


def voices_dir() -> Path:
    return app_dir() / "voices"


def _config_dir(name: str = APP_NAME) -> Path:
    if sys.platform == "win32" and os.environ.get("APPDATA"):
        return Path(os.environ["APPDATA"]) / name
    old_style = {APP_NAME: "neotranscribe", OLD_APP_NAME: "voxtral-transcriber"}
    return Path.home() / ".config" / old_style[name]


def jobs_dir() -> Path:
    """Finished pieces of each recording, so nothing is ever paid for twice."""
    return _config_dir() / "jobs"


def models_dir() -> Path:
    return _config_dir() / "models"


def load_config() -> dict:
    """Read the settings; fall back to the ones saved under the old name."""
    for name in (APP_NAME, OLD_APP_NAME):
        try:
            with open(_config_dir(name) / "config.json", encoding="utf-8") as f:
                config = json.load(f)
        except (OSError, ValueError):
            continue
        if isinstance(config, dict):
            return config
    return {}


def save_config(config: dict) -> None:
    folder = _config_dir()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "config.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    if os.name == "posix":
        path.chmod(0o600)       # the API key is in there


def get_api_key() -> str:
    return os.environ.get("MISTRAL_API_KEY") or load_config().get("api_key", "")


def set_api_key(key: str) -> None:
    config = load_config()
    config["api_key"] = key
    save_config(config)
