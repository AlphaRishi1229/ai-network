import io
from dataclasses import replace
from types import SimpleNamespace

import pytest

import ainet.cli
from ainet.cli import main, settings_text
from ainet.config import DEFAULT_REPO, load_config
from ainet.gh import GitHubError


def without_models(env, *keys):
    env.cfg = replace(env.cfg, **{key: "" for key in keys})


@pytest.mark.parametrize("argv, absent, named", [
    (("ask", "why?"), ("embed_model",), "embed_model"),
    (("ask", "why?"), ("answer_model", "embed_model"), "embed_model"),
    (("serve",), ("answer_model",), "answer_model"),
    (("serve", "--once"), ("embed_model",), "embed_model"),
    (("serve",), ("answer_model", "embed_model"), "answer_model and embed_model"),
])
def test_a_command_without_its_model_refuses_before_doing_anything(env, argv, absent, named):
    without_models(env, *absent)
    assert env.run(*argv) == 1
    line, = env.err().splitlines()
    assert named in line and line.endswith("Run ainet setup.")
    assert all(key in absent or key not in line for key in ("answer_model", "embed_model"))
    assert not env.gh.calls and not env.post.calls and not env.out()


def test_ask_works_with_only_the_matching_model(env):
    without_models(env, "answer_model")
    env.stdin("y")
    assert env.run("ask", "why?") == 0
    assert env.gh.created


@pytest.mark.parametrize("argv", [("sync",), ("stats",), ("check", "1"), ("verdict", "101", "worked")])
def test_reading_commands_work_with_no_models(env, argv):
    without_models(env, "answer_model", "embed_model")
    env.question(1, answers=1)
    if argv[0] == "verdict":
        assert env.run("check", "1") == 0
    assert env.run(*argv) == 0, env.err()
    assert not env.post.calls


def test_donate_works_with_no_models(env, tmp_path):
    without_models(env, "answer_model", "embed_model")
    (tmp_path / "q.txt").write_text("why?")
    (tmp_path / "a.txt").write_text("because")
    env.stdin("y")
    argv = ("donate", "--question-file", str(tmp_path / "q.txt"), "--answer-file", str(tmp_path / "a.txt"))
    assert env.run(*argv, "--model", "claude") == 0, env.err()
    assert env.gh.created and env.gh.posted_comments and not env.post.calls


REPO_LINE = f'repo = "{DEFAULT_REPO}"\n'
EMBED_LINE = 'embed_model = "embeddinggemma"\n'
ANSWER_LINE = 'answer_model = "gemma4:12b"\n'
EMBEDDER = {"name": "embeddinggemma:latest", "capabilities": ["embedding"]}


def completes(name):
    return {"name": name, "capabilities": ["completion"]}


@pytest.fixture
def setup(fake_gh, fake_post, tmp_path, monkeypatch):
    home, path = tmp_path / "home", tmp_path / "not-there-yet" / "config.toml"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("AINET_CONFIG", str(path))
    monkeypatch.delenv("AINET_REPO", raising=False)
    ns = SimpleNamespace(gh=fake_gh, post=fake_post, path=path, home=home, out="", err="")

    def run(*answers):
        out, err = io.StringIO(), io.StringIO()
        stdin = io.StringIO("".join(answer + "\n" for answer in answers))  # not a terminal: setup posts nothing
        code = main(["setup"], gh=ns.gh, post=ns.post, stdin=stdin, stdout=out, stderr=err)
        ns.out, ns.err = out.getvalue(), err.getvalue()
        return code

    def existing(text):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode())

    ns.run, ns.existing = run, existing
    return ns


@pytest.mark.parametrize("answers, content, commands", [
    (("1", "1"), REPO_LINE + EMBED_LINE + ANSWER_LINE, ("ainet serve", "ainet ask", "ainet donate", "without asking")),
    (("2",), REPO_LINE + EMBED_LINE, ("ainet ask", "ainet donate")),
    (("3",), REPO_LINE, ("ainet donate", "ainet check")),
])
def test_each_path_writes_its_settings(setup, answers, content, commands):
    assert not setup.path.parent.exists()
    assert setup.run(*answers) == 0, setup.err
    assert setup.path.read_text(encoding="utf-8") == content
    cfg = load_config(setup.path)
    assert cfg.repo == DEFAULT_REPO
    assert (cfg.embed_model, cfg.answer_model) == (
        "embeddinggemma" if answers[0] != "3" else "", "gemma4:12b" if answers[0] == "1" else "",
    )
    assert "Logged in to GitHub as me" in setup.out and "You are on the members list" in setup.out
    assert str(setup.path) in setup.out and not setup.err
    finish = setup.out[setup.out.index(str(setup.path)):]
    assert all(command in finish for command in commands)
    assert ("ainet serve" in finish) is (answers[0] == "1")
    assert ("ainet ask" in finish) is (answers[0] != "3")
    assert bool(setup.post.calls) is (answers[0] != "3")  # donating only needs no Ollama
    assert not setup.home.exists()  # no database is made


def test_github_not_logged_in(setup):
    setup.gh.fail_on("viewer", GitHubError("gh: To get started, run gh auth login"))
    assert setup.run("3") == 1
    assert "gh auth login" in setup.err and "ainet setup" in setup.err
    assert not setup.path.exists() and not setup.post.calls


def test_not_on_the_members_list_is_said_and_is_not_an_error(setup):
    setup.gh.members = {"ann"}
    assert setup.run("3") == 0
    assert "not on the members list" in setup.out and "will not be counted" in setup.out
    assert setup.path.exists()


def test_a_members_list_that_cannot_be_read_is_not_fatal(setup):
    setup.gh.fail_on("get_members", GitHubError("boom"))
    assert setup.run("3") == 0
    assert "Could not read the members list" in setup.out and "boom" in setup.out
    assert setup.path.exists()


@pytest.mark.parametrize("choice", ["1", "2"])
def test_ollama_unreachable_writes_nothing(setup, choice):
    setup.post.fail_once(ConnectionRefusedError())
    assert setup.run(choice, "1") == 1
    assert "not running at http://127.0.0.1:11434" in setup.err and "https://ollama.com" in setup.err
    assert "ainet setup" in setup.err and not setup.path.exists()


def test_ollama_failing_another_way_writes_nothing(setup):
    setup.post.fail_once(TimeoutError())
    assert setup.run("2") == 1
    assert "did not answer within 5 seconds" in setup.err and "ainet setup" in setup.err
    assert not setup.path.exists()


@pytest.mark.parametrize("choice", ["1", "2"])
def test_a_missing_matching_model_writes_nothing(setup, choice):
    setup.post.models = [completes("gemma4:12b")]
    assert setup.run(choice, "1") == 1
    assert "ollama pull embeddinggemma" in setup.err and "ainet setup" in setup.err
    assert not setup.path.exists()


@pytest.mark.parametrize("name, written", [
    ("embeddinggemma", "embeddinggemma"), ("embeddinggemma:latest", "embeddinggemma"),
    ("embeddinggemma:300m", "embeddinggemma:300m"),  # the bare name would mean `:latest`, which is not installed
    ("embeddinggemma-other", None), ("my-embeddinggemma", None), ("embeddinggemma:\x1b[31m", None),
])
def test_which_names_are_the_matching_model(setup, name, written):
    setup.post.models = [{"name": name, "capabilities": ["embedding"]}]
    assert setup.run("2") == (0 if written else 1)
    assert setup.path.exists() is bool(written)
    if written:
        assert setup.path.read_text(encoding="utf-8") == REPO_LINE + f'embed_model = "{written}"\n'
        assert setup.run() == 0, setup.out  # and the check of the file just written agrees


def test_a_plain_copy_of_the_matching_model_is_preferred_to_a_tagged_one(setup):
    setup.post.models = [{"name": "embeddinggemma:300m"}, {"name": "embeddinggemma:latest"}]
    assert setup.run("2") == 0
    assert setup.path.read_text(encoding="utf-8") == REPO_LINE + EMBED_LINE


def test_an_existing_file_naming_the_plain_matching_model_is_not_satisfied_by_another_tag(setup):
    setup.post.models = [{"name": "embeddinggemma:300m", "capabilities": ["embedding"]}]
    setup.existing(REPO_LINE + EMBED_LINE)
    assert setup.run() == 1
    assert "embeddinggemma: missing. Run `ollama pull embeddinggemma`." in setup.out


def test_no_model_that_can_answer_writes_nothing(setup):
    setup.post.models = [
        EMBEDDER, completes("big:cloud"), {"name": "nomic", "capabilities": ["embedding"]},
        completes("embeddinggemma:300m"),
    ]
    assert setup.run("1", "1") == 1
    assert "ollama pull gemma4:12b" in setup.err and "8 GB" in setup.err
    assert not setup.path.exists()


def test_only_local_models_that_can_answer_are_offered(setup):
    setup.post.models = [
        EMBEDDER, completes("big:CLOUD"), {"name": "nomic", "capabilities": ["embedding"]},
        completes("llama:8b"), {"name": "old:latest"}, {"name": "none:latest", "capabilities": []},
    ]
    assert setup.run("1", "2") == 0, setup.err
    assert "1  llama:8b" in setup.out and "2  old:latest" in setup.out and "3  " in setup.out
    assert not any(name in setup.out for name in ("big:", "nomic", "none:latest", "embeddinggemma:"))
    assert load_config(setup.path).answer_model == "old:latest"


def test_a_single_model_is_still_chosen_by_number(setup):
    assert setup.run("1") == 1
    assert "1  gemma4:12b" in setup.out and "Nothing was written." in setup.err
    assert not setup.path.exists()


@pytest.mark.parametrize("answers", [
    (), ("",), ("4",), ("one",), ("12",), ("1",), ("1", "0"), ("1", "2"), ("1", "01"), ("1", "gemma4:12b"),
])
def test_a_bad_choice_or_end_of_input_writes_nothing(setup, answers):
    assert setup.run(*answers) == 1
    assert "Nothing was written." in setup.err and not setup.path.exists()


def test_a_hostile_model_name(setup):
    unprintable = ['\x1b[2Jbad', 'two\nrepo = "x/y"', "lone\ud800", "del\x7f", "turned\u202e"]
    quoted = 'evil"\\"""name'
    setup.post.models = [EMBEDDER, *map(completes, unprintable), completes(quoted)]
    assert setup.run("1", "1") == 0, setup.err
    assert not any(char in setup.out + setup.err for char in ("\x1b", "\ud800", "\x7f", "\u202e", "x/y"))
    assert load_config(setup.path).answer_model == quoted
    assert setup.path.read_text(encoding="utf-8").count("\n") == 3


def test_no_value_can_break_out_of_its_line(tmp_path):
    hostile = 'a"b\\c\nrepo = "x/y"\t\U0001f600'
    path = tmp_path / "config.toml"
    path.write_text(settings_text({"repo": "o/r", "answer_model": hostile}), encoding="utf-8")
    assert path.read_text(encoding="utf-8").count("\n") == 2
    cfg = load_config(path)
    assert (cfg.repo, cfg.answer_model) == ("o/r", hostile)


def test_a_file_that_would_not_load_is_removed(setup, monkeypatch):
    monkeypatch.setenv("AINET_REPO", "not a repo")
    assert setup.run("3") == 1
    assert "repo must be owner/name" in setup.err and not setup.path.exists()


def test_a_link_at_the_settings_path_is_not_written_through(setup, tmp_path):
    setup.path.parent.mkdir()
    setup.path.symlink_to(tmp_path / "target")
    assert setup.run("3") == 1
    assert str(setup.path) in setup.err and not (tmp_path / "target").exists() and setup.path.is_symlink()


def test_a_folder_at_the_settings_path_is_reported(setup):
    setup.path.mkdir(parents=True)
    assert setup.run("3") == 1
    assert str(setup.path) in setup.err


def test_the_repository_and_the_path_come_from_the_environment(setup, monkeypatch):
    monkeypatch.setenv("AINET_REPO", "x/y")
    asked, fake = [], setup.gh
    setup.gh = None  # so that `setup` makes its own, for the repository it chose
    monkeypatch.setattr(ainet.cli, "GitHub", lambda repo: asked.append(repo) or fake)
    assert setup.run("3") == 0, setup.err
    assert asked == ["x/y"] and setup.path.read_text(encoding="utf-8") == 'repo = "x/y"\n'


def test_without_ainet_config_the_file_is_in_the_home_folder(setup, monkeypatch):
    monkeypatch.delenv("AINET_CONFIG")
    assert setup.run("3") == 0, setup.err
    assert (setup.home / ".ainet" / "config.toml").read_text(encoding="utf-8") == REPO_LINE
    assert not setup.path.exists()


OWN = 'repo = "o/r"  # mine\r\n'


@pytest.mark.parametrize("extra, says, code", [
    ('answer_model = "gemma4:12b"\nembed_model = "embeddinggemma"\n', "path 1", 0),
    ('embed_model = "embeddinggemma"\n', "path 2", 0),
    ("", "path 3", 0),
    ('answer_model = "gemma4:12b"\n', "no embed_model", 1),
])
def test_an_existing_settings_file_is_reported_and_left_alone(setup, extra, says, code):
    setup.existing(OWN + extra)
    before = setup.path.read_bytes()
    assert setup.run("1", "1") == code, setup.err
    assert setup.path.read_bytes() == before
    assert says in setup.out and str(setup.path) in setup.out
    assert "Type 1, 2 or 3" not in setup.out
    assert setup.out.count(": installed.") == {"path 1": 2, "path 2": 1}.get(says, 0)


@pytest.mark.parametrize("extra, missing", [
    ('answer_model = "other:7b"\nembed_model = "embeddinggemma"\n', ["other:7b"]),
    ('answer_model = "gemma4"\nembed_model = "embeddinggemma"\n', ["gemma4"]),  # Ollama reads it as gemma4:latest
    ('answer_model = "gemma4:12b"\nembed_model = "nomic"\n', ["nomic"]),
    ('embed_model = "nomic"\n', ["nomic"]),
])
def test_a_missing_model_of_an_existing_file_is_named(setup, extra, missing):
    setup.existing(OWN + extra)
    before = setup.path.read_bytes()
    assert setup.run() == 1
    assert setup.path.read_bytes() == before
    for name in missing:
        assert f"{name}: missing. Run `ollama pull {name}`." in setup.out


def test_an_untagged_model_of_an_existing_file_means_latest(setup):
    setup.post.models = [EMBEDDER, completes("llama:latest")]
    setup.existing(OWN + 'answer_model = "llama"\nembed_model = "embeddinggemma"\n')
    assert setup.run() == 0, setup.out


def test_an_existing_file_says_where_its_repository_and_server_are(setup):
    setup.existing(OWN + 'embed_model = "embeddinggemma"\nollama_url = "http://localhost:9"\n')
    setup.post.fail_once(ConnectionRefusedError())
    assert setup.run() == 1
    assert "not running at http://localhost:9" in setup.err and setup.post.calls[0][0] == "http://localhost:9/api/tags"


@pytest.mark.parametrize("text", ["repo = ", 'answer_model = "m"\n', 'repo = "o/r"\nembed_model = "x:cloud"\n'])
def test_a_broken_settings_file_is_reported_and_left_alone(setup, text):
    setup.existing(text)
    assert setup.run("3") == 1
    assert setup.err.startswith("ainet: ") and str(setup.path.read_bytes().decode()) == text
    assert not setup.post.calls
