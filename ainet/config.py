"""Load ~/.ainet/config.toml."""

import os
import re
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

# A pattern on the whole URL, so no parser can disagree about the host: no user name, only these three names.
_LOCAL_URL = r"http://(127\.0\.0\.1|localhost|\[::1\])(:[0-9]{1,5})?([/?#].*)?"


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
    db_path: Path | None = None  # load_config always fills both paths
    asks_log: Path | None = None
    vote_wait_hours: int = 6
    serve_only: tuple[str, ...] = ()


def load_config(path: Path | None = None) -> Config:
    path = path or Path.home() / ".ainet" / "config.toml"
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as e:
        raise ConfigError(f"invalid TOML in {path}: {e}") from e
    if os.environ.get("AINET_REPO"):
        data["repo"] = os.environ["AINET_REPO"]
    for key in ("repo", "answer_model", "embed_model"):
        if not data.get(key):
            raise ConfigError(f"missing config key: {key} (set it in {path})")
    values = {f.name: data[f.name] for f in fields(Config) if f.name in data}
    repo = values["repo"]
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
        raise ConfigError(f"repo must be owner/name, not {repo!r}")
    url = values.get("ollama_url", Config.ollama_url)
    if not re.fullmatch(_LOCAL_URL, url, re.IGNORECASE | re.ASCII):
        raise ConfigError("ollama_url must be http://127.0.0.1, localhost or [::1], with no user name or password")
    values["ollama_url"] = url.rstrip("/")  # Ollama redirects `//api/...`, and redirects are refused
    for key in ("answer_model", "embed_model"):
        if "cloud" in values[key].lower():
            raise ConfigError(f"{key} must be a local model, not {values[key]!r}")
    # A string here would be read letter by letter, and an empty one as "serve everyone".
    serve_only = values.get("serve_only", [])
    if not isinstance(serve_only, list) or not all(isinstance(name, str) for name in serve_only):
        raise ConfigError(f"serve_only must be a list of logins, not {serve_only!r}")
    values["serve_only"] = tuple(name.lower() for name in serve_only)
    repo_dir = Path.home() / ".ainet" / repo.replace("/", "__")
    for key, name in (("db_path", "library.db"), ("asks_log", "asks.jsonl")):
        values[key] = Path(values[key]).expanduser() if key in values else repo_dir / name
    return Config(**values)
