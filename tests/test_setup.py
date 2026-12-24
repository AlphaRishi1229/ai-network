import io
import os
import re
from dataclasses import replace
from types import SimpleNamespace

import pytest

import ainet.cli
from ainet.cli import main, settings_text
from ainet.config import DEFAULT_REPO, ConfigError, load_config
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
    ("embeddinggemma:$(reboot)", None), ("embeddinggemma: x", None),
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
    hostile = [
        '\x1b[2Jbad', 'two\nrepo = "x/y"', "lone\ud800", "del\x7f", "turned\u202e", 'evil"\\"""name',
        "a b", "$(reboot)", "`reboot`", "a;b", "-flag", ".hidden", "caf\u00e9",
    ]
    setup.post.models = [EMBEDDER, *map(completes, hostile), completes("hf.co/org/Model_1.5:Q4-K")]
    assert setup.run("1", "1") == 0, setup.err
    assert not any(char in setup.out + setup.err for char in ("\x1b", "\ud800", "\x7f", "\u202e", "x/y", "reboot"))
    assert "2  " not in setup.out.split("Which model should answer?")[1].split("Type its number")[0].strip()
    assert load_config(setup.path).answer_model == "hf.co/org/Model_1.5:Q4-K"
    assert setup.path.read_text(encoding="utf-8").count("\n") == 3


def test_no_value_can_break_out_of_its_line(tmp_path):
    hostile = 'a"b\\c\nrepo = "x/y"\t\U0001f600'
    path = tmp_path / "config.toml"
    path.write_text(settings_text({"repo": "o/r", "answer_model": hostile}), encoding="utf-8")
    assert path.read_text(encoding="utf-8").count("\n") == 2
    cfg = load_config(path)
    assert (cfg.repo, cfg.answer_model) == ("o/r", hostile)


def test_a_file_that_would_not_load_is_removed(setup, monkeypatch):
    monkeypatch.setattr(ainet.cli, "settings_text", lambda values: 'repo = "not a repo"\n')
    assert setup.run("3") == 1
    assert "repo must be owner/name" in setup.err and "Nothing was written" in setup.err
    assert not setup.path.exists()


def test_a_malformed_repository_is_refused_before_anything_is_asked(setup, monkeypatch):
    monkeypatch.setenv("AINET_REPO", "not a repo")
    assert setup.run("1", "1") == 1
    assert setup.err == "ainet: repo must be owner/name, not 'not a repo'\n" and not setup.out
    assert not setup.gh.calls and not setup.post.calls and not setup.path.exists()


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


def test_an_existing_file_says_where_its_repository_and_server_are(setup, monkeypatch):
    setup.existing(OWN + 'embed_model = "embeddinggemma"\nollama_url = "http://localhost:9"\n')
    setup.post.fail_once(ConnectionRefusedError())
    asked, fake = [], setup.gh
    setup.gh = None
    monkeypatch.setattr(ainet.cli, "GitHub", lambda repo: asked.append(repo) or fake)
    assert setup.run() == 1
    assert asked == ["o/r"]
    assert "not running at http://localhost:9" in setup.err and setup.post.calls[0][0] == "http://localhost:9/api/tags"


@pytest.mark.parametrize("text", ["repo = ", 'answer_model = "m"\n', 'repo = "o/r"\nembed_model = "x:cloud"\n'])
def test_a_broken_settings_file_is_reported_and_left_alone(setup, text):
    setup.existing(text)
    assert setup.run("3") == 1
    assert setup.err.startswith("ainet: ") and str(setup.path.read_bytes().decode()) == text
    assert not setup.post.calls


def test_a_rejected_token_is_not_a_dead_end(setup):
    setup.gh.fail_on("viewer", GitHubError("gh: Bad credentials (HTTP 401)"))
    assert setup.run("3") == 1
    assert "If `GH_TOKEN` is set, set it again with a working token" in setup.err
    assert "`gh auth login` does nothing while it is set" in setup.err


BOTH = 'answer_model = "gemma4:12b"\nembed_model = "embeddinggemma"\n'


@pytest.mark.parametrize("extra, says", [
    (BOTH, "It is path 1 (volunteer): serve, search and donate.\n"),
    ('embed_model = "embeddinggemma"\n', "It is path 2 (search and donate): search and donate, without serve.\n"),
    ("", "It is path 3 (donate only): donate, answer, check, verdict, sync and stats.\n"),
])
def test_readiness_is_said_only_after_the_checks_pass(setup, extra, says):
    setup.existing(OWN + extra)
    assert setup.run() == 0, setup.err
    assert says in setup.out and setup.out.endswith("Nothing is missing for this path.\n")
    assert not READINESS.search(setup.out.removesuffix("Nothing is missing for this path.\n"))


@pytest.mark.parametrize("models, extra", [
    ([], BOTH), ([completes("gemma4:12b")], BOTH), ([], 'embed_model = "embeddinggemma"\n'),
    ([EMBEDDER], 'answer_model = "gemma4:12b"\n'),
])
def test_a_failed_check_claims_nothing(setup, models, extra):
    setup.post.models = models
    setup.existing(OWN + extra)
    assert setup.run() == 1
    assert not READINESS.search(setup.out + setup.err), setup.out


@pytest.mark.parametrize("answer, embed, unfit", [
    ("embeddinggemma", "gemma4:12b", [("embeddinggemma", "answer_model"), ("gemma4:12b", "embed_model")]),
    ("embeddinggemma", "embeddinggemma", [("embeddinggemma", "answer_model")]),
    ("gemma4:12b", "gemma4:12b", [("gemma4:12b", "embed_model")]),
])
def test_a_model_that_cannot_do_its_job_is_reported(setup, answer, embed, unfit):
    setup.existing(OWN + f'answer_model = "{answer}"\nembed_model = "{embed}"\n')
    assert setup.run() == 1
    needs = {"answer_model": "a model that writes text", "embed_model": "the matching model, embeddinggemma"}
    for model, key in unfit:
        assert f"{model}: cannot be the {key}, which needs {needs[key]}." in setup.out
    assert setup.out.count("cannot be") == len(unfit) and not READINESS.search(setup.out)
    cannot_serve = any(key == "answer_model" for _, key in unfit)
    assert ("ollama pull gemma4:12b" in setup.out) is cannot_serve
    assert ("To volunteer:\n" in setup.out) is cannot_serve


def test_unknown_capabilities_are_not_an_error(setup):
    setup.post.models = [{"name": "embeddinggemma:latest"}, {"name": "gemma4:12b"}]
    setup.existing(OWN + BOTH)
    assert setup.run() == 0, setup.out


@pytest.mark.parametrize("extra", [BOTH, ""])
def test_an_existing_file_with_a_board_that_cannot_be_read_fails(setup, extra):
    setup.existing(OWN + extra)
    setup.gh.fail_on("get_members", GitHubError("gh: Not Found (HTTP 404)"))
    assert setup.run() == 1
    assert "Could not read the members list of o/r" in setup.out
    assert not READINESS.search(setup.out + setup.err)
    assert "could not be read" in setup.err
    assert "Check your connection, `AINET_REPO` if you set it, and the `repo` line in that file." in setup.err


def test_a_new_file_says_at_the_end_that_the_list_could_not_be_read(setup):
    setup.gh.fail_on("get_members", GitHubError("boom"))
    assert setup.run("3") == 0, setup.err
    assert "members list could not be read" in setup.out.splitlines()[-1]


def test_the_menu_says_what_each_path_needs(setup):
    setup.run()
    assert "Downloads" not in setup.out
    one, two, three = [line for line in setup.out.splitlines() if line.startswith("  ")]
    assert "Needs" in one and "620 MB" in one and "8 GB" in one
    assert "Needs" in two and "620 MB" in two and "GB" not in two
    assert "Needs no model" in three


def test_a_cloud_copy_is_never_the_matching_model(setup):
    cloud = {"name": "embeddinggemma:x-cloud", "capabilities": ["embedding"]}
    setup.post.models = [cloud]
    assert setup.run("2") == 1
    assert "matching model is missing" in setup.err and not setup.path.exists()
    setup.post.models = [cloud, {"name": "embeddinggemma:300m", "capabilities": ["embedding"]}]
    assert setup.run("2") == 0, setup.err
    assert load_config(setup.path).embed_model == "embeddinggemma:300m"


@pytest.mark.parametrize("extra, line, not_said", [
    ("", 'embed_model = "embeddinggemma"', "answer_model ="),
    ('embed_model = "embeddinggemma"\n', 'answer_model = "gemma4:12b"', "To search as well"),
    (BOTH, None, "as well"),
])
def test_an_existing_file_is_told_which_line_to_add(setup, extra, line, not_said):
    setup.existing(OWN + extra)
    assert setup.run() == 0, setup.err
    assert "To start over from an empty file, move it aside" in setup.out
    assert line is None or line in setup.out
    assert ("To volunteer as well:\n" in setup.out) is extra.startswith("embed_model")
    assert not_said is None or not_said not in setup.out


@pytest.mark.parametrize("make, code", [
    (lambda path: None, 0),  # written
    (lambda path: (path.parent.mkdir(), path.write_text('repo = "o/r"\n')), 0),  # there already
    (lambda path: path.mkdir(parents=True), 1),  # cannot be read
    (lambda path: (path.parent.mkdir(), path.symlink_to(path.parent / "gone" / "target")), 1),  # cannot be written
])
def test_the_settings_path_is_cleaned_before_it_is_printed(setup, tmp_path, monkeypatch, make, code):
    path = tmp_path / "\x1b[31mred\n\tline" / "config.toml"
    monkeypatch.setenv("AINET_CONFIG", str(path))
    make(path)
    assert setup.run("3") == code, setup.err
    assert "[31mred line/config.toml" in setup.out + setup.err and "\x1b" not in setup.out + setup.err


HOSTILE = "bad\x1b[31m\nYou are on the members list."


def test_a_login_stays_on_its_line(setup):
    setup.gh.login = HOSTILE
    assert setup.run("3") == 0
    assert "\x1b" not in setup.out and setup.out.startswith("Logged in to GitHub as bad[31m you are")


@pytest.mark.parametrize("method, stream", [("viewer", "err"), ("get_members", "out")])
def test_a_github_error_stays_on_its_line(setup, method, stream):
    setup.gh.fail_on(method, GitHubError(HOSTILE))
    setup.run("3")
    said = getattr(setup, stream)
    assert "\x1b" not in said and "bad[31m You are on the members list." in said
    assert "\nYou are on the members list." not in said


def test_a_model_name_from_the_file_stays_on_its_line(setup):
    setup.existing(OWN + 'embed_model = "bad\\u001b[31m\\nname"\n')
    assert setup.run() == 1
    assert "embed_model: the name in the settings file is not a usable model name. Correct that line." in setup.out
    assert "\x1b" not in setup.out and "bad" not in setup.out and "ollama pull bad" not in setup.out


@pytest.mark.parametrize("lines", [[b"\xff\n"], [b"1\n", b"\xff\n"]])
def test_an_answer_that_is_not_utf8_writes_nothing(setup, lines):
    out, err = io.StringIO(), io.StringIO()
    stdin = SimpleNamespace(readline=lambda: lines.pop(0).decode("utf-8"))
    assert main(["setup"], gh=setup.gh, post=setup.post, stdin=stdin, stdout=out, stderr=err) == 1
    assert err.getvalue() == "Nothing was written.\n" and not setup.path.exists() and not lines


READINESS = re.compile(r"set up for|\bready\b|\bworks\b|will work|Nothing is missing")


@pytest.mark.parametrize("fails", ["validation", "interrupt"])
def test_nothing_is_left_behind_when_the_settings_do_not_pass(setup, monkeypatch, fails):
    def load(path):
        raise ConfigError("no") if fails == "validation" else KeyboardInterrupt

    monkeypatch.setattr(ainet.cli, "load_config", load)
    assert setup.run("3") == (1 if fails == "validation" else 130)
    assert list(setup.path.parent.iterdir()) == []


@pytest.mark.parametrize("passes", [True, False])
def test_a_file_made_meanwhile_is_neither_written_over_nor_removed(setup, monkeypatch, passes):
    def load(path):
        setup.path.write_text("theirs")
        if not passes:
            raise ConfigError("no")

    monkeypatch.setattr(ainet.cli, "load_config", load)
    assert setup.run("3") == 1
    assert setup.path.read_text() == "theirs" and list(setup.path.parent.iterdir()) == [setup.path]


def test_a_settings_folder_that_cannot_be_made_is_reported(setup, tmp_path, monkeypatch):
    (tmp_path / "a-file").write_text("")
    monkeypatch.setenv("AINET_CONFIG", str(tmp_path / "a-file" / "config.toml"))
    assert setup.run("3") == 1
    assert setup.err.startswith("Could not write ") and "a-file" in setup.err


@pytest.mark.skipif(os.geteuid() == 0, reason="root can write anywhere")
def test_a_settings_folder_that_cannot_be_written_is_reported(setup):
    setup.path.parent.mkdir()
    setup.path.parent.chmod(0o500)
    try:
        assert setup.run("3") == 1
        assert setup.err.startswith("Could not write ") and not setup.path.exists()
    finally:
        setup.path.parent.chmod(0o700)


@pytest.mark.parametrize("key", ["embed_model", "answer_model"])
@pytest.mark.parametrize("name", ["x; rm -rf ~", "$(reboot)", "-flag", 'a\\"b'])
def test_an_unusable_name_in_the_file_is_never_put_in_a_command(setup, key, name):
    names = {"embed_model": "embeddinggemma", "answer_model": "gemma4:12b"} | {key: name}
    setup.existing(OWN + "".join(f'{k} = "{v}"\n' for k, v in names.items()))
    assert setup.run() == 1
    assert f"{key}: the name in the settings file is not a usable model name. Correct that line." in setup.out
    assert f"ollama pull {name}" not in setup.out and not READINESS.search(setup.out)


def test_a_model_that_cannot_embed_is_not_the_matching_model(setup):
    wrong = completes("embeddinggemma:latest")
    setup.post.models = [wrong]
    assert setup.run("2") == 1
    assert "matching model is missing" in setup.err and not setup.path.exists()
    setup.post.models = [wrong, {"name": "embeddinggemma:300m", "capabilities": ["embedding"]}]
    assert setup.run("2") == 0, setup.err
    assert load_config(setup.path).embed_model == "embeddinggemma:300m"


def test_a_member_not_on_the_list_is_told_at_the_end(setup):
    setup.gh.members = {"ann"}
    setup.existing(OWN + BOTH)
    assert setup.run() == 0, setup.err
    assert setup.out.splitlines()[-1] == (
        "Nothing is missing on this computer, but your posts will not be counted, and `serve` will refuse,"
        " until the repository owner adds you."
    )
    assert "Nothing is missing for this path." not in setup.out


@pytest.mark.parametrize("extra, steps", [
    ("", ["https://ollama.com", "start it", "ollama pull embeddinggemma", 'embed_model = "embeddinggemma"',
          "Run `ainet setup` again"]),
    ('answer_model = "gemma4:12b"\n', ["https://ollama.com", "ollama pull embeddinggemma",
                                       'embed_model = "embeddinggemma"', "Run `ainet setup` again"]),
    ('embed_model = "embeddinggemma"\n', ["ollama pull gemma4:12b", "about 8 GB", "writes text",
                                          'answer_model = "gemma4:12b"', "Run `ainet setup` again"]),
])
def test_the_way_up_a_path_has_every_step_in_order(setup, extra, steps):
    setup.existing(OWN + extra)
    setup.run()
    found = [setup.out.find(step) for step in steps]
    assert -1 not in found and found == sorted(found), setup.out


def test_an_unreachable_server_prints_no_escape_from_the_file(setup):
    setup.existing(OWN + 'embed_model = "embeddinggemma"\nollama_url = "http://127.0.0.1:1/#\\u001b[31m"\n')
    setup.post.fail_once(ConnectionRefusedError())
    assert setup.run() == 1
    assert "not running at http://127.0.0.1:1/#[31m" in setup.err and "\x1b" not in setup.err


def test_no_command_runs_on_ainet_repo_alone(setup, monkeypatch):
    monkeypatch.setenv("AINET_REPO", "o/r")
    err = io.StringIO()
    assert main(["sync"], gh=setup.gh, stderr=err) == 1
    assert "`ainet setup`" in err.getvalue() and not setup.gh.calls and not setup.home.exists()


def test_a_path_setting_that_is_not_a_string_is_reported(setup):
    setup.existing(OWN + "db_path = 5\n")
    assert setup.run() == 1
    assert setup.err == "ainet: db_path must be a string\n"


NEXT = [
    "Next:",
    "  ainet ask --type fix 'your question'",
    '  ainet donate --type fix --question-file question.txt --answer-file answer.txt --model "name of the model"',
    "  ainet serve",
    "      Answers others' questions and posts each answer without asking you.",
]


def test_each_next_command_is_alone_on_its_line(setup):
    assert setup.run("1", "1") == 0
    assert setup.out.splitlines()[-len(NEXT):] == NEXT
    setup.path.unlink()
    assert setup.run("3") == 0
    assert setup.out.splitlines()[-2:] == ["  ainet check NUMBER", "      Read the answers to a question."]


def test_a_new_member_not_on_the_list_is_told_when_serve_will_work(setup):
    setup.gh.members = {"ann"}
    assert setup.run("1", "1") == 0
    assert setup.out.splitlines()[-len(NEXT) - 1:] == [
        *NEXT, "      `serve` will work once you are on the members list.",
    ]


def test_a_rejected_login_offers_the_token_first(setup):
    setup.gh.fail_on("viewer", GitHubError("no"))
    assert setup.run("3") == 1
    assert "`GH_TOKEN` (recommended, see step 4 in the README) or run `gh auth login`" in setup.err


@pytest.mark.parametrize("name", ["llama3:8b-instruct-q4_K_M", "hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF:Q4_K_M"])
def test_real_model_names_with_underscores_slashes_and_dots_are_offered(setup, name):
    setup.post.models = [EMBEDDER, completes(name)]
    assert setup.run("1", "1") == 0, setup.err
    assert load_config(setup.path).answer_model == name
    assert setup.run() == 0, setup.out  # and the check of the file just written agrees
