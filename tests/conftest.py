"""Fixtures and helpers shared by the tests. Later tasks extend this file."""

import copy
import hashlib
import io
import json
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

from ainet.cli import main
from ainet.config import Config
from ainet.format import parse_post, render_answer, render_question, title_for
from ainet.gh import REACTIONS, GitHubError
from ainet.llm import VOTE_RULES
from ainet.serve import ServeState, print_actions
from ainet.store import Answer, Question, Reaction, Store

NOW = "2026-12-24T00:00:00Z"


def printed(actions):
    """What `serve` prints for these actions, without the time."""
    out = io.StringIO()
    print_actions(actions, NOW, out)
    return out.getvalue().replace(f"{NOW} ", "")


@pytest.fixture
def store():
    return Store(":memory:")


def add_q(
    store, number, author="ann", text="q", created_at="2026-12-20T00:00:00Z",
    expires_days=90, closed=False, donated=False, qtype="other",
) -> Question:
    q = Question(number, author, created_at, "Q: " + text, text, expires_days, closed, donated, qtype)
    store.upsert_question(q)
    return q


def add_a(
    store, comment_id, question_number, author="bob", text="a", created_at="2026-12-20T01:00:00Z",
    updated_at=None, model="m", donated=False, reactions=None,
) -> Answer:
    a = Answer(
        comment_id, question_number, author, created_at, updated_at or created_at,
        text, model, "none", donated, "{}",
    )
    if reactions is not None:
        reactions = [Reaction(comment_id, user, content, "2026-12-21T00:00:00Z") for user, content in reactions]
    store.save_answer(a, reactions)
    return a


def _user(login):
    return None if login is None else {"login": login}


class FakeGitHub:
    """The methods of `ainet.gh.GitHub` over in-memory records, returning copies shaped as GitHub's API does."""

    def __init__(self):
        self.issues, self.comments = {}, {}  # records by issue number and by comment id
        self.login = "me"
        self.members = {"me", "ann", "bob", "cat", "dan", "eve", "zed", "spam"}
        self.calls, self.created, self.posted_comments, self.reactions_made = [], [], [], []
        self._reactions, self._failures, self._hooks = {}, {}, {}

    # Set-up.

    def add_issue(self, number, login, body, created_at="2026-12-20T00:00:00Z", state="open", title=None):
        post = parse_post(body)
        if title is None:
            title = title_for(post.text if post else body)
        self.issues[number] = {
            "number": number, "user": _user(login), "title": title,
            "body": body, "created_at": created_at, "state": state,
        }

    def add_comment(self, issue, comment_id, login, body, created_at="2026-12-20T01:00:00Z", updated_at=None):
        self.comments[comment_id] = {
            "id": comment_id, "user": _user(login), "body": body, "created_at": created_at,
            "updated_at": updated_at or created_at,
            "issue_url": f"https://api.github.com/repos/o/r/issues/{issue}",
        }

    def add_reaction(self, comment_id, login, content, created_at=NOW):
        reaction = {"content": content, "created_at": created_at, "user": _user(login)}
        self._reactions.setdefault(comment_id, []).append(reaction)

    def remove_reaction(self, comment_id, login, content):
        self._reactions[comment_id].remove(
            next(r for r in self._reactions[comment_id] if r["user"] == _user(login) and r["content"] == content)
        )

    def edit_comment(self, comment_id, body, updated_at):
        self.comments[comment_id].update(body=body, updated_at=updated_at)

    def delete_issue(self, number):
        del self.issues[number]
        for comment_id in [c["id"] for c in self.comments.values() if c["issue_url"].endswith(f"/issues/{number}")]:
            del self.comments[comment_id]
            self._reactions.pop(comment_id, None)

    def fail_on(self, method_name, error=GitHubError("boom"), times=1):
        self._failures[method_name] = [error] * times

    def on_list_comments(self, number, fn):
        self._hooks[number] = fn

    # Client methods.

    def _call(self, name, *args):
        self.calls.append((name, *args))
        if self._failures.get(name):
            raise self._failures[name].pop()

    def _comment(self, record):
        contents = [r["content"] for r in self._reactions.get(record["id"], [])]
        counts = {content: contents.count(content) for content in REACTIONS}
        return copy.deepcopy(record) | {"reactions": counts | {"total_count": len(contents)}}

    def viewer(self):
        self._call("viewer")
        return self.login.lower()

    def get_members(self):
        self._call("get_members")
        return {login.lower() for login in self.members}

    def list_questions(self):
        self._call("list_questions")
        return copy.deepcopy(list(self.issues.values()))

    def get_question(self, number):
        self._call("get_question", number)
        if number not in self.issues:
            raise GitHubError("gh: Not Found (HTTP 404)")
        return copy.deepcopy(self.issues[number])

    def list_comments(self, number):
        self._call("list_comments", number)
        if number in self._hooks:
            self._hooks.pop(number)()
        suffix = f"/issues/{number}"
        return [self._comment(c) for c in self.comments.values() if c["issue_url"].endswith(suffix)]

    def list_all_comments(self):
        self._call("list_all_comments")
        return [self._comment(c) for c in self.comments.values()]

    def list_reactions(self, comment_id):
        self._call("list_reactions", comment_id)
        return copy.deepcopy(self._reactions.get(comment_id, []))

    def create_question(self, title, body):
        self._call("create_question", title, body)
        number = max(self.issues, default=0) + 1
        self.add_issue(number, self.login, body, created_at=NOW)
        self.issues[number]["title"] = title
        self.created.append((title, body))
        return number

    def create_comment(self, number, body):
        self._call("create_comment", number, body)
        comment_id = max(self.comments, default=0) + 1
        self.add_comment(number, comment_id, self.login, body, created_at=NOW)
        self.posted_comments.append(SimpleNamespace(issue=number, id=comment_id, body=body))
        return comment_id

    def react(self, comment_id, content):
        if content not in REACTIONS:
            raise ValueError(f"reaction must be one of {REACTIONS}, not {content!r}")
        self._call("react", comment_id, content)
        mine = (_user(self.login), content)
        # GitHub keeps one reaction of each content per user.
        if all((r["user"], r["content"]) != mine for r in self._reactions.get(comment_id, [])):
            self.add_reaction(comment_id, self.login, content)
        self.reactions_made.append((comment_id, content))


@pytest.fixture
def fake_gh():
    return FakeGitHub()


@pytest.fixture
def cfg(tmp_path):
    return Config(
        repo="o/r", answer_model="m", embed_model="e",
        db_path=tmp_path / "library.db", asks_log=tmp_path / "asks.jsonl",
    )


class FakePost:
    """Stands in for `ainet.llm.default_post`, replying in Ollama's shapes."""

    def __init__(self):
        self.calls, self.prompts = [], []
        self._replies, self._vectors, self._texts = [], [], []
        self._failures, self._generate_failures = [], []
        self._generate_failure = None
        self._all_equal = False
        self._vote_reply = None
        # What /api/tags lists.
        self.models = [
            {"name": "gemma4:12b", "capabilities": ["completion", "vision"]},
            {"name": "embeddinggemma:latest", "capabilities": ["embedding"]},
        ]

    @staticmethod
    def vector(text):
        # One component per bit of the hash: unit length, and different texts come out nearly orthogonal.
        bits = int.from_bytes(hashlib.sha256(text.encode()).digest(), "big")
        return [(1 if bits >> i & 1 else -1) / 16 for i in range(256)]

    def reply(self, raw):
        self._replies.append(raw)

    def reply_embedding(self, vec):
        self._vectors.append(vec)

    def reply_text(self, text, cut_off=False):
        """Queue a generate reply; `cut_off` says the model ran into its length limit."""
        self._texts.append({"response": text, "done_reason": "length" if cut_off else "stop"})

    def vote_reply(self, text):
        """Reply to every vote prompt with `text`."""
        self._vote_reply = text

    def fail_once(self, exc):
        self._failures.append(exc)

    def fail_generate_once(self, exc):
        self._generate_failures.append(exc)

    def fail_every_generate(self, exc):
        self._generate_failure = exc

    def stop_failing(self):
        """Undo `fail_every_generate`."""
        self._generate_failure = None

    def set_all_vectors_equal(self):
        self._all_equal = True

    def __call__(self, url, payload, timeout):
        self.calls.append((url, payload, timeout))
        if url.endswith("/api/tags"):
            assert payload is None
            if self._failures:
                raise self._failures.pop(0)
            return self._replies.pop(0) if self._replies else {"models": copy.deepcopy(self.models)}
        generating = url.endswith("/api/generate")
        assert generating or url.endswith("/api/embed"), url
        if generating:
            self.prompts.append(payload["prompt"])
        if self._failures:
            raise self._failures.pop(0)
        if generating and self._generate_failures:
            raise self._generate_failures.pop(0)
        if generating and self._generate_failure:
            raise self._generate_failure
        if self._replies:
            return self._replies.pop(0)
        if generating and self._vote_reply is not None and payload["prompt"].startswith(VOTE_RULES):
            return {"response": self._vote_reply}
        if generating:
            return self._texts.pop(0) if self._texts else {"response": "model answer"}
        if self._vectors:
            return {"embeddings": [self._vectors.pop(0)]}
        return {"embeddings": [self.vector("" if self._all_equal else payload["input"])]}


@pytest.fixture
def fake_post():
    return FakePost()


def _ago(hours=0, minutes=0):
    moment = datetime.fromisoformat(NOW) - timedelta(hours=hours, minutes=minutes)
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


class Stdin(io.StringIO):
    """A stream that says whether it is a terminal. `Env` uses it for standard output too."""

    def __init__(self, text, tty):
        super().__init__(text)
        self.tty = tty

    def isatty(self):
        return self.tty


class Env:
    """`cli.main` wired to the fakes. Helpers write to the FakeGitHub, because `sync` removes what it does not list."""

    def __init__(self, gh, store, cfg, post):
        self.gh, self.store, self.cfg, self.post = gh, store, cfg, post
        self.now = NOW
        self._out, self._err = io.StringIO(), io.StringIO()
        self._state = ServeState()
        self.stdin()

    def stdin(self, *lines, tty=True):
        """Set what the following runs read, and return that stream."""
        self._stdin = Stdin("".join(line + "\n" for line in lines), tty)
        return self._stdin

    def run(self, *argv, stdout_tty=True, qtype="other"):
        """`ask` and `donate` get `--type qtype` unless the test names one; `qtype=None` adds nothing."""
        if qtype and argv[0] in ("ask", "donate") and "--type" not in argv:
            argv = (argv[0], "--type", qtype, *argv[1:])
        self._out, self._err = Stdin("", stdout_tty), io.StringIO()
        return main(
            list(argv), gh=self.gh, store=self.store, cfg=self.cfg, post=self.post,
            stdin=self._stdin, stdout=self._out, stderr=self._err, now=self.now,
        )

    def out(self):
        return self._out.getvalue()

    def err(self):
        return self._err.getvalue()

    def asks(self):
        log = self.cfg.asks_log
        return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []

    def question(
        self, number, author="ann", text=None, answers=0, answer_authors=None, answer_texts=None,
        age_hours=1, donated=False, state="open", qtype="other",
    ):
        text = f"question {number}" if text is None else text
        body = render_question(text, donated=donated, qtype=qtype)
        self.gh.add_issue(number, author, body, created_at=_ago(hours=age_hours), state=state)
        if answer_authors is None:
            answer_authors = ["bob", "cat", "dan"][:answers]
        for position, who in enumerate(answer_authors, 1):
            reply = (answer_texts or {}).get(who, f"answer by {who}")
            self.gh.add_comment(
                number, number * 100 + position, who, render_answer(reply, "m", [], donated),
                created_at=_ago(hours=age_hours, minutes=-position),
            )

    def _answer(self, number, author):
        return next(
            c for c in self.gh.comments.values()
            if c["issue_url"].endswith(f"/issues/{number}") and c["user"] == {"login": author}
        )

    def comment_id(self, number, author):
        return self._answer(number, author)["id"]

    def answer_text(self, number, author):
        return parse_post(self._answer(number, author)["body"]).text

    def library_entry(self, question_text, answer_text, number, author="ann", answer_author="bob"):
        self.question(
            number, author=author, text=question_text, answer_authors=[answer_author],
            answer_texts={answer_author: answer_text}, age_hours=48,
        )

    def vector_of(self, number):
        return FakePost.vector(parse_post(self.gh.issues[number]["body"]).text)

    @property
    def args(self):
        """Keyword arguments for `serve_once`. The state is the same object on every read."""
        return {
            "gh": self.gh, "store": self.store, "cfg": self.cfg, "post": self.post, "now": self.now,
            "state": self._state,
        }


@pytest.fixture
def env(fake_gh, store, cfg, fake_post, monkeypatch):
    monkeypatch.setenv("COLUMNS", "80")  # output is wrapped to the terminal the tests happen to run in
    return Env(fake_gh, store, cfg, fake_post)
