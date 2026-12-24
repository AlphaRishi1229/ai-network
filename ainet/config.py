"""Load ~/.ainet/config.toml."""

import os
import re
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

# A pattern on the whole URL, so no parser can disagree about the host: no user name, only these three names.
_LOCAL_URL = r"http://(127\.0\.0\.1|localhost|\[::1\])(:[0-9]{1,5})?([/?#].*)?"


# The smallest value each whole-number setting may take.
_MINIMUMS = {
    "max_answers": 1, "expiry_days": 1, "daily_cap_per_asker": 1, "answer_max_tokens": 1,
    "answer_timeout_s": 1, "poll_seconds": 1, "vote_wait_hours": 0,
}


DEFAULT_REPO = "AlphaRishi1229/ai-network"  # what `ainet setup` writes unless AINET_REPO says otherwise
DEFAULT_EMBED_MODEL = "embeddinggemma"  # the match threshold was set with this model


class ConfigError(Exception):
    pass


def is_cloud(model: str) -> bool:
    return "cloud" in model.lower()


def config_path() -> Path:
    return Path(os.environ.get("AINET_CONFIG") or Path.home() / ".ainet" / "config.toml")


def check_repo(repo: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
        raise ConfigError(f"repo must be owner/name, not {repo!r}")


@dataclass(frozen=True)
class Config:
    repo: str
    answer_model: str = ""  # "" means none: `serve` needs both models, `ask` the embedding one
    embed_model: str = ""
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
    path = path or config_path()
    if not path.exists():  # before AINET_REPO: an environment variable does not stand in for the file
        raise ConfigError(f"there is no settings file at {path}, so no repo is set. Run `ainet setup`.")
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as e:
        raise ConfigError(f"invalid TOML in {path}: {e}") from e
    # A misspelt name would otherwise be passed over, leaving the default in force without a word.
    if unknown := sorted(data.keys() - {f.name for f in fields(Config)}):
        raise ConfigError(f"unknown setting in {path}: {', '.join(unknown)}")
    if os.environ.get("AINET_REPO"):
        data["repo"] = os.environ["AINET_REPO"]
    if not data.get("repo"):
        raise ConfigError(f"missing config key: repo (set it in {path})")
    values = {f.name: data[f.name] for f in fields(Config) if f.name in data}
    for key in ("repo", "answer_model", "embed_model", "ollama_url", "db_path", "asks_log"):
        if key in values and not isinstance(values[key], str):
            raise ConfigError(f"{key} must be a string")  # not echoed: it could hold a URL with a password
    for key, minimum in _MINIMUMS.items():
        # `type`, because a boolean passes `isinstance(value, int)`
        if key in values and (type(values[key]) is not int or values[key] < minimum):
            raise ConfigError(f"{key} must be a whole number of at least {minimum}, not {values[key]!r}")
    if values.get("max_answers", Config.max_answers) > 3:  # the board-wide limit; a member may only lower it
        raise ConfigError(f"max_answers must be at most 3, not {values['max_answers']}")
    if values.get("expiry_days", Config.expiry_days) > 365:  # sync reads anything longer back as the default
        raise ConfigError(f"expiry_days must be at most 365, not {values['expiry_days']}")
    threshold = values.get("match_threshold", Config.match_threshold)
    if type(threshold) not in (int, float) or not 0 <= threshold <= 1:
        raise ConfigError(f"match_threshold must be a number from 0 to 1, not {threshold!r}")
    repo = values["repo"]
    check_repo(repo)
    url = values.get("ollama_url", Config.ollama_url)
    if not re.fullmatch(_LOCAL_URL, url, re.IGNORECASE | re.ASCII):
        raise ConfigError("ollama_url must be http://127.0.0.1, localhost or [::1], with no user name or password")
    values["ollama_url"] = url.rstrip("/")  # Ollama redirects `//api/...`, and redirects are refused
    for key in ("answer_model", "embed_model"):
        if is_cloud(values.get(key, "")):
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
