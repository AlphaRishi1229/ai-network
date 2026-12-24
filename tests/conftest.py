"""Fixtures and helpers shared by the tests. Later tasks extend this file."""

import copy
import hashlib
from types import SimpleNamespace

import pytest

from ainet.config import Config
from ainet.format import parse_post, title_for
from ainet.gh import REACTIONS, GitHubError
from ainet.store import Answer, Question, Reaction, Store

NOW = "2026-12-24T00:00:00Z"


@pytest.fixture
def store():
    return Store(":memory:")


def add_q(
    store, number, author="ann", text="q", created_at="2026-12-20T00:00:00Z",
    expires_days=90, closed=False, donated=False,
) -> Question:
    q = Question(number, author, created_at, "Q: " + text, text, expires_days, closed, donated)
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
        self._all_equal = False

    @staticmethod
    def vector(text):
        # One component per bit of the hash: unit length, and different texts come out nearly orthogonal.
        bits = int.from_bytes(hashlib.sha256(text.encode()).digest(), "big")
        return [(1 if bits >> i & 1 else -1) / 16 for i in range(256)]

    def reply(self, raw):
        self._replies.append(raw)

    def reply_embedding(self, vec):
        self._vectors.append(vec)

    def reply_text(self, text):
        self._texts.append(text)

    def fail_once(self, exc):
        self._failures.append(exc)

    def fail_generate_once(self, exc):
        self._generate_failures.append(exc)

    def set_all_vectors_equal(self):
        self._all_equal = True

    def __call__(self, url, payload, timeout):
        self.calls.append((url, payload, timeout))
        generating = url.endswith("/api/generate")
        assert generating or url.endswith("/api/embed"), url
        if generating:
            self.prompts.append(payload["prompt"])
        if self._failures:
            raise self._failures.pop(0)
        if generating and self._generate_failures:
            raise self._generate_failures.pop(0)
        if self._replies:
            return self._replies.pop(0)
        if generating:
            return {"response": self._texts.pop(0) if self._texts else "model answer"}
        if self._vectors:
            return {"embeddings": [self._vectors.pop(0)]}
        return {"embeddings": [self.vector("" if self._all_equal else payload["input"])]}


@pytest.fixture
def fake_post():
    return FakePost()
