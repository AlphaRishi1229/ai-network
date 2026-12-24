"""Every GitHub call, through the member's `gh` login. Returned text is untrusted."""

import json
import subprocess
from collections.abc import Callable

Runner = Callable[[list[str]], tuple[int, str, str]]

REACTIONS = ("+1", "-1", "rocket")
_UNREADABLE = "unreadable reply from GitHub"


class GitHubError(Exception):
    pass


def default_run(argv: list[str]) -> tuple[int, str, str]:
    try:
        done = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8", timeout=60)
    except FileNotFoundError as e:
        raise GitHubError("the GitHub CLI (`gh`) was not found: install it and log in with `gh auth login`") from e
    except subprocess.TimeoutExpired as e:
        raise GitHubError("`gh` did not finish within 60 seconds") from e
    except UnicodeDecodeError as e:  # cut off inside a character
        raise GitHubError(_UNREADABLE) from e
    return done.returncode, done.stdout, done.stderr


class GitHub:
    def __init__(self, repo: str, run: Runner = default_run):
        self.repo = repo
        self.run = run

    def viewer(self) -> str:
        return self._object("login", str, "GET", "user")["login"].lower()

    def list_questions(self) -> list[dict]:
        items = self._pages(f"repos/{self.repo}/issues?state=all&per_page=100")
        return [item for item in items if "pull_request" not in item]

    def get_question(self, number: int) -> dict:
        return self._object("number", int, "GET", f"repos/{self.repo}/issues/{number}")

    def list_comments(self, number: int) -> list[dict]:
        return self._pages(f"repos/{self.repo}/issues/{number}/comments")

    def list_all_comments(self) -> list[dict]:
        return self._pages(f"repos/{self.repo}/issues/comments?per_page=100")

    def list_reactions(self, comment_id: int) -> list[dict]:
        return self._pages(f"repos/{self.repo}/issues/comments/{comment_id}/reactions")

    def create_question(self, title: str, body: str) -> int:
        path = f"repos/{self.repo}/issues"
        return self._object("number", int, "POST", path, "-f", f"title={title}", "-f", f"body={body}")["number"]

    def create_comment(self, number: int, body: str) -> int:
        path = f"repos/{self.repo}/issues/{number}/comments"
        return self._object("id", int, "POST", path, "-f", f"body={body}")["id"]

    def react(self, comment_id: int, content: str) -> None:
        if content not in REACTIONS:
            raise ValueError(f"reaction must be one of {REACTIONS}, not {content!r}")
        self._api("POST", f"repos/{self.repo}/issues/comments/{comment_id}/reactions", "-f", f"content={content}")

    def get_members(self) -> set[str]:
        path = f"repos/{self.repo}/contents/members.txt"
        out = self._api("GET", path, "-H", "Accept: application/vnd.github.raw")
        names = (line.partition("#")[0].strip() for line in out.removeprefix("\ufeff").splitlines())
        return {name.lower() for name in names if name}

    def _api(self, method: str, path: str, *flags: str) -> str:
        code, out, err = self.run(["gh", "api", "--method", method, path, *flags])
        if code != 0:
            raise GitHubError(err.strip())
        return out

    def _object(self, key: str, kind: type, method: str, path: str, *flags: str) -> dict:
        """The reply to one call, which must be an object holding `key` of this type."""
        try:
            reply = json.loads(self._api(method, path, *flags))
        except ValueError as e:
            raise GitHubError(_UNREADABLE) from e
        if not isinstance(reply, dict) or type(reply.get(key)) is not kind:  # `type`: True is not a number
            raise GitHubError(_UNREADABLE)
        return reply

    def _pages(self, path: str) -> list[dict]:
        # `gh api --paginate` can print one JSON array per page, back to back.
        text = self._api("GET", path, "--paginate").strip()
        items = []
        while True:
            try:
                page, end = json.JSONDecoder().raw_decode(text)  # fails on no text at all
            except ValueError as e:
                raise GitHubError(_UNREADABLE) from e
            if not isinstance(page, list) or not all(isinstance(item, dict) for item in page):
                raise GitHubError(_UNREADABLE)
            items += page
            text = text[end:].lstrip()
            if not text:
                return items
