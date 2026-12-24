import subprocess

import pytest

from ainet.gh import GitHub, GitHubError, default_run


class Fake:
    def __init__(self):
        self.calls, self._replies = [], []

    def reply(self, exit_code, stdout, stderr=""):
        self._replies.append((exit_code, stdout, stderr))

    def __call__(self, argv):
        self.calls.append(argv)
        return self._replies.pop(0)


@pytest.fixture
def fake():
    return Fake()


def test_create_comment_calls_gh(fake):
    fake.reply(0, '{"id": 77}')
    assert GitHub("o/r", run=fake).create_comment(5, "body") == 77
    assert fake.calls == [["gh", "api", "--method", "POST", "repos/o/r/issues/5/comments", "-f", "body=body"]]


def test_list_questions_lists_every_issue_and_drops_pull_requests(fake):
    fake.reply(0, '[{"number":1,"user":{"login":"a"}},{"number":2,"pull_request":{}}]')
    assert [q["number"] for q in GitHub("o/r", run=fake).list_questions()] == [1]
    assert fake.calls == [["gh", "api", "--method", "GET", "repos/o/r/issues?state=all&per_page=100", "--paginate"]]


def test_list_all_comments(fake):
    fake.reply(0, '[{"id":1}][{"id":2}]')
    assert GitHub("o/r", run=fake).list_all_comments() == [{"id": 1}, {"id": 2}]
    assert fake.calls == [
        ["gh", "api", "--method", "GET", "repos/o/r/issues/comments?per_page=100", "--paginate"]
    ]


def test_concatenated_pages_are_joined(fake):
    fake.reply(0, '[{"id":1}][{"id":2}]\n')
    assert GitHub("o/r", run=fake).list_comments(5) == [{"id": 1}, {"id": 2}]
    assert fake.calls == [["gh", "api", "--method", "GET", "repos/o/r/issues/5/comments", "--paginate"]]


def test_get_question(fake):
    fake.reply(0, '{"number": 5}')
    assert GitHub("o/r", run=fake).get_question(5) == {"number": 5}
    assert fake.calls == [["gh", "api", "--method", "GET", "repos/o/r/issues/5"]]


def test_list_reactions(fake):
    fake.reply(0, '[{"content":"+1"}]')
    assert GitHub("o/r", run=fake).list_reactions(9) == [{"content": "+1"}]
    assert fake.calls[0][4:] == ["repos/o/r/issues/comments/9/reactions", "--paginate"]


def test_create_question(fake):
    fake.reply(0, '{"number": 12}')
    assert GitHub("o/r", run=fake).create_question("Q: t", "@/etc/passwd") == 12
    # -f, never -F: -F would read the file named after "@".
    assert fake.calls == [
        ["gh", "api", "--method", "POST", "repos/o/r/issues", "-f", "title=Q: t", "-f", "body=@/etc/passwd"]
    ]


@pytest.mark.parametrize("content", ["+1", "-1", "rocket"])
def test_react_sends_content(fake, content):
    fake.reply(0, "{}")
    GitHub("o/r", run=fake).react(9, content)
    assert fake.calls == [
        ["gh", "api", "--method", "POST", "repos/o/r/issues/comments/9/reactions", "-f", f"content={content}"]
    ]


def test_react_rejects_other_content_before_running(fake):
    with pytest.raises(ValueError):
        GitHub("o/r", run=fake).react(9, "heart")
    assert fake.calls == []


def test_get_members(fake):
    fake.reply(0, "# team\nAlice\r\n\n  bob  \n  # gone\n")
    assert GitHub("o/r", run=fake).get_members() == {"alice", "bob"}
    assert fake.calls == [
        ["gh", "api", "--method", "GET", "repos/o/r/contents/members.txt", "-H", "Accept: application/vnd.github.raw"]
    ]


def test_get_members_ignores_byte_order_mark_and_trailing_comments(fake):
    fake.reply(0, "\ufeffann  # lead\n")
    assert GitHub("o/r", run=fake).get_members() == {"ann"}


def test_viewer_is_lower_cased(fake):
    fake.reply(0, '{"login": "Alice"}')
    assert GitHub("o/r", run=fake).viewer() == "alice"
    assert fake.calls == [["gh", "api", "--method", "GET", "user"]]


def test_failure_raises_with_stderr(fake):
    fake.reply(1, "", "HTTP 403: rate limit exceeded")
    with pytest.raises(GitHubError, match="rate limit"):
        GitHub("o/r", run=fake).viewer()
    assert len(fake.calls) == 1


def test_gh_gets_60_seconds_then_fails(monkeypatch):
    def too_slow(argv, **kwargs):
        assert kwargs["timeout"] == 60
        raise subprocess.TimeoutExpired(argv, kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", too_slow)
    with pytest.raises(GitHubError, match="60 seconds"):
        default_run(["gh", "api", "user"])


def test_missing_gh_is_one_clear_error():
    with pytest.raises(GitHubError, match=r"GitHub CLI \(`gh`\) was not found"):
        default_run(["ainet-no-such-program"])
