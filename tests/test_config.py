from pathlib import Path

import pytest

from ainet.config import ConfigError, load_config

MINIMAL = 'repo = "o/r"\nanswer_model = "m"\nembed_model = "e"\n'


@pytest.fixture(autouse=True)
def no_env_repo(monkeypatch):
    monkeypatch.delenv("AINET_REPO", raising=False)


def test_defaults(tmp_path):
    (tmp_path / "config.toml").write_text(MINIMAL)
    c = load_config(tmp_path / "config.toml")
    assert (c.repo, c.max_answers, c.expiry_days, c.daily_cap_per_asker) == ("o/r", 3, 90, 10)
    assert (c.answer_max_tokens, c.answer_timeout_s, c.poll_seconds, c.match_threshold) == (800, 300, 90, 0.80)
    assert c.ollama_url == "http://127.0.0.1:11434"
    assert c.db_path == Path.home() / ".ainet" / "library.db"
    assert c.asks_log == Path.home() / ".ainet" / "asks.jsonl"


def test_env_overrides_repo(tmp_path, monkeypatch):
    (tmp_path / "config.toml").write_text(MINIMAL)
    monkeypatch.setenv("AINET_REPO", "x/y")
    assert load_config(tmp_path / "config.toml").repo == "x/y"


def test_file_overrides_defaults_and_unknown_keys_are_ignored(tmp_path):
    (tmp_path / "config.toml").write_text(MINIMAL + 'max_answers = 5\ndb_path = "~/x.db"\nnot_a_key = 1\n')
    c = load_config(tmp_path / "config.toml")
    assert (c.max_answers, c.db_path) == (5, Path.home() / "x.db")


@pytest.mark.parametrize("key", ["repo", "answer_model", "embed_model"])
def test_missing_required_key_is_named(tmp_path, key):
    lines = [line for line in MINIMAL.splitlines() if not line.startswith(key)]
    (tmp_path / "config.toml").write_text("\n".join(lines))
    with pytest.raises(ConfigError, match=key):
        load_config(tmp_path / "config.toml")


def test_invalid_toml_names_the_file(tmp_path):
    (tmp_path / "config.toml").write_text("repo = ")
    with pytest.raises(ConfigError, match="config.toml"):
        load_config(tmp_path / "config.toml")


def test_default_path_is_under_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    with pytest.raises(ConfigError, match="repo"):  # no file yet
        load_config()
    (tmp_path / ".ainet").mkdir()
    (tmp_path / ".ainet" / "config.toml").write_text(MINIMAL)
    assert load_config().repo == "o/r"
