from pathlib import Path

import pytest

from ainet.config import Config, ConfigError, config_path, load_config

MINIMAL = 'repo = "o/r"\nanswer_model = "m"\nembed_model = "e"\n'


@pytest.fixture(autouse=True)
def no_env_repo(monkeypatch):
    monkeypatch.delenv("AINET_REPO", raising=False)
    monkeypatch.delenv("AINET_CONFIG", raising=False)


def test_defaults(tmp_path):
    (tmp_path / "config.toml").write_text(MINIMAL)
    c = load_config(tmp_path / "config.toml")
    assert (c.repo, c.max_answers, c.expiry_days, c.daily_cap_per_asker) == ("o/r", 3, 90, 10)
    assert (c.answer_max_tokens, c.answer_timeout_s, c.poll_seconds, c.match_threshold) == (800, 300, 90, 0.80)
    assert c.ollama_url == "http://127.0.0.1:11434"
    assert c.db_path == Path.home() / ".ainet" / "o__r" / "library.db"
    assert c.asks_log == Path.home() / ".ainet" / "o__r" / "asks.jsonl"
    assert (c.vote_wait_hours, c.serve_only) == (6, ())


def test_env_overrides_repo(tmp_path, monkeypatch):
    (tmp_path / "config.toml").write_text(MINIMAL)
    monkeypatch.setenv("AINET_REPO", "x/y")
    assert load_config(tmp_path / "config.toml").repo == "x/y"


def test_file_overrides_defaults(tmp_path):
    (tmp_path / "config.toml").write_text(MINIMAL + 'max_answers = 2\ndb_path = "~/x.db"\n')
    c = load_config(tmp_path / "config.toml")
    assert (c.max_answers, c.db_path) == (2, Path.home() / "x.db")


@pytest.mark.parametrize("key", ["repo"])
def test_missing_required_key_is_named(tmp_path, key):
    lines = [line for line in MINIMAL.splitlines() if not line.startswith(key)]
    (tmp_path / "config.toml").write_text("\n".join(lines))
    with pytest.raises(ConfigError, match=key):
        load_config(tmp_path / "config.toml")


@pytest.mark.parametrize("absent", [("answer_model",), ("embed_model",), ("answer_model", "embed_model")])
def test_the_model_settings_may_be_absent(tmp_path, absent):
    lines = [line for line in MINIMAL.splitlines() if not line.startswith(absent)]
    (tmp_path / "config.toml").write_text("\n".join(lines))
    c = load_config(tmp_path / "config.toml")
    for key, value in (("answer_model", "m"), ("embed_model", "e")):
        assert getattr(c, key) == ("" if key in absent else value)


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


def test_dataclass_models_default_to_empty():
    assert (Config(repo="o/r").answer_model, Config(repo="o/r").embed_model) == ("", "")


def test_the_settings_path_is_ainet_config_if_set(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("AINET_CONFIG", str(tmp_path / "elsewhere.toml"))
    (tmp_path / "elsewhere.toml").write_text(MINIMAL)
    assert config_path() == tmp_path / "elsewhere.toml" and load_config().repo == "o/r"
    monkeypatch.setenv("AINET_CONFIG", "")
    assert config_path() == tmp_path / ".ainet" / "config.toml"


def test_dataclass_paths_default_to_none():
    c = Config(repo="o/r", answer_model="m", embed_model="e")
    assert (c.db_path, c.asks_log) == (None, None)


def test_default_paths_follow_the_final_repo(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("AINET_REPO", "Other-Owner/my.board")
    (tmp_path / "config.toml").write_text(MINIMAL)
    c = load_config(tmp_path / "config.toml")
    assert c.db_path == tmp_path / ".ainet" / "Other-Owner__my.board" / "library.db"
    assert c.asks_log == tmp_path / ".ainet" / "Other-Owner__my.board" / "asks.jsonl"


def test_paths_from_the_file_win(tmp_path):
    (tmp_path / "config.toml").write_text(MINIMAL + 'db_path = "~/x.db"\nasks_log = "~/y.jsonl"\n')
    c = load_config(tmp_path / "config.toml")
    assert (c.db_path, c.asks_log) == (Path.home() / "x.db", Path.home() / "y.jsonl")


def test_vote_wait_hours_and_serve_only_are_read(tmp_path):
    (tmp_path / "config.toml").write_text(MINIMAL + 'vote_wait_hours = 2\nserve_only = ["Ann", "BOB"]\n')
    c = load_config(tmp_path / "config.toml")
    assert (c.vote_wait_hours, c.serve_only) == (2, ("ann", "bob"))


@pytest.mark.parametrize("value", ['"ann"', '""', "[1]"])
def test_serve_only_must_be_a_list_of_names(tmp_path, value):
    (tmp_path / "config.toml").write_text(MINIMAL + f"serve_only = {value}\n")
    with pytest.raises(ConfigError, match="serve_only"):
        load_config(tmp_path / "config.toml")


def test_a_file_that_is_not_utf8_is_a_config_error(tmp_path):
    (tmp_path / "config.toml").write_bytes(MINIMAL.encode() + b"# caf\xe9\n")
    with pytest.raises(ConfigError, match="config.toml"):
        load_config(tmp_path / "config.toml")


@pytest.mark.parametrize("key,value,ok", [
    ("ollama_url", "http://127.0.0.1:11434", True), ("ollama_url", "http://localhost:11434", True),
    ("ollama_url", "http://[::1]:11434", True), ("ollama_url", "http://localhost", True),
    ("ollama_url", "https://127.0.0.1:11434", False), ("ollama_url", "http://127.0.0.1.evil.com:11434", False),
    ("ollama_url", "http://localhost@evil.com:11434", False), ("ollama_url", "http://api.example.com", False),
    ("ollama_url", "http://user:pw@127.0.0.1:11434", False), ("ollama_url", "http://@127.0.0.1:11434", False),
    ("ollama_url", "http://:pw@localhost:11434", False), ("ollama_url", "http://[::1].evil.com", False),
    ("ollama_url", "http://[::1", False), ("ollama_url", "127.0.0.1:11434", False),
    ("ollama_url", "http://0.0.0.0:11434", False),
    ("answer_model", "big:cloud", False), ("answer_model", "CLOUD-model", False), ("embed_model", "x-Cloud", False),
    ("repo", "just-a-name", False), ("repo", "o/r/x", False), ("repo", "/r", False), ("repo", "o/", False),
    ("repo", "o/r?x=1", False),
])
def test_only_local_configs_load(tmp_path, key, value, ok):
    base = {"repo": "o/r", "answer_model": "m", "embed_model": "e"}
    base[key] = value
    p = tmp_path / "config.toml"
    p.write_text("".join(f'{k} = "{v}"\n' for k, v in base.items()))
    if ok:
        assert load_config(p).repo == "o/r"
    else:
        with pytest.raises(ConfigError, match=key):
            load_config(p)


def test_a_trailing_slash_is_dropped_from_ollama_url(tmp_path):
    # Ollama redirects `//api/...`, and redirects are refused.
    (tmp_path / "config.toml").write_text(MINIMAL + 'ollama_url = "http://localhost:11434/"\n')
    assert load_config(tmp_path / "config.toml").ollama_url == "http://localhost:11434"


def test_the_refused_url_is_not_echoed(tmp_path):
    (tmp_path / "config.toml").write_text(MINIMAL + 'ollama_url = "http://ann:hunter2@localhost"\n')
    with pytest.raises(ConfigError) as caught:
        load_config(tmp_path / "config.toml")
    assert "hunter2" not in str(caught.value)


def _config_with(tmp_path, key, value):
    """A minimal config file with `key` set to the TOML `value`."""
    settings = {"repo": '"o/r"', "answer_model": '"m"', "embed_model": '"e"'} | {key: value}
    path = tmp_path / "config.toml"
    path.write_text("".join(f"{k} = {v}\n" for k, v in settings.items()))
    return path


WHOLE = ["max_answers", "expiry_days", "daily_cap_per_asker", "answer_max_tokens", "answer_timeout_s", "poll_seconds"]
BAD = [
    *[(key, value) for key in WHOLE for value in ("0", "-1", "1.5", "true", '"90"')],
    *[("vote_wait_hours", value) for value in ("-1", "1.5", "false", '"6"')],
    *[("match_threshold", value) for value in ("2", "-0.1", "nan", "true", '"0.8"')],
    *[(key, value) for key in ("repo", "answer_model", "embed_model", "ollama_url", "db_path", "asks_log")
      for value in ("5", '["x"]')],
]


@pytest.mark.parametrize("key,value", BAD)
def test_a_bad_setting_is_a_config_error_naming_the_key(tmp_path, key, value):
    with pytest.raises(ConfigError, match=key):
        load_config(_config_with(tmp_path, key, value))


@pytest.mark.parametrize("key,value", [
    *[(key, "1") for key in WHOLE], ("vote_wait_hours", "0"),
    ("match_threshold", "0"), ("match_threshold", "1"), ("match_threshold", "0.5"),
])
def test_the_smallest_and_edge_numbers_load(tmp_path, key, value):
    assert getattr(load_config(_config_with(tmp_path, key, value)), key) == float(value)


@pytest.mark.parametrize("line, key", [
    ("not_a_key = 1", "not_a_key"), ('serve_onyl = ["ann"]', "serve_onyl"), ("[limits]\npoll_seconds = 5", "limits"),
])
def test_a_setting_that_is_not_known_is_an_error_naming_it(tmp_path, line, key):
    (tmp_path / "config.toml").write_text(MINIMAL + line + "\n")
    with pytest.raises(ConfigError, match=f"unknown setting.*{key}"):
        load_config(tmp_path / "config.toml")


def test_a_misspelt_required_setting_is_named_as_written(tmp_path):
    (tmp_path / "config.toml").write_text(MINIMAL.replace("answer_model", "answer_modle"))
    with pytest.raises(ConfigError, match="answer_modle"):
        load_config(tmp_path / "config.toml")


def test_expiry_days_is_at_most_a_year_as_sync_reads_back(tmp_path):
    assert load_config(_config_with(tmp_path, "expiry_days", "365")).expiry_days == 365
    with pytest.raises(ConfigError, match="expiry_days"):
        load_config(_config_with(tmp_path, "expiry_days", "366"))


@pytest.mark.parametrize("value", ["4", "5", "100"])
def test_max_answers_cannot_be_raised_above_three(tmp_path, value):
    assert load_config(_config_with(tmp_path, "max_answers", "3")).max_answers == 3
    with pytest.raises(ConfigError, match="max_answers must be at most 3"):
        load_config(_config_with(tmp_path, "max_answers", value))


def test_with_no_settings_file_the_error_says_to_run_setup(tmp_path):
    with pytest.raises(ConfigError, match="no settings file at .*config.toml.*Run `ainet setup`"):
        load_config(tmp_path / "config.toml")


def test_a_file_without_repo_still_says_to_set_it_there(tmp_path):
    (tmp_path / "config.toml").write_text('embed_model = "e"\n')
    with pytest.raises(ConfigError, match=r"missing config key: repo \(set it in "):
        load_config(tmp_path / "config.toml")


def test_ainet_repo_does_not_stand_in_for_a_settings_file(tmp_path, monkeypatch):
    monkeypatch.setenv("AINET_REPO", "o/r")
    with pytest.raises(ConfigError, match="no settings file at .*Run `ainet setup`"):
        load_config(tmp_path / "config.toml")
