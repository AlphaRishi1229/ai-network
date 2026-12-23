"""Load ~/.ainet/config.toml."""

import os
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path


class ConfigError(Exception):
    pass


@dataclass(frozen=True)
class Config:
    repo: str
    answer_model: str
    embed_model: str
    max_answers: int = 3
    expiry_days: int = 90
    daily_cap_per_asker: int = 10
    answer_max_tokens: int = 800
    answer_timeout_s: int = 300
    poll_seconds: int = 90
    match_threshold: float = 0.80
    ollama_url: str = "http://127.0.0.1:11434"
    db_path: Path = Path("~/.ainet/library.db").expanduser()
    asks_log: Path = Path("~/.ainet/asks.jsonl").expanduser()


def load_config(path: Path | None = None) -> Config:
    path = path or Path.home() / ".ainet" / "config.toml"
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"invalid TOML in {path}: {e}") from e
    if os.environ.get("AINET_REPO"):
        data["repo"] = os.environ["AINET_REPO"]
    for key in ("repo", "answer_model", "embed_model"):
        if not data.get(key):
            raise ConfigError(f"missing config key: {key} (set it in {path})")
    values = {f.name: data[f.name] for f in fields(Config) if f.name in data}
    for key in ("db_path", "asks_log"):
        if key in values:
            values[key] = Path(values[key]).expanduser()
    return Config(**values)
