"""Every GitHub call, through the member's `gh` login. Returned text is untrusted."""

import json
import subprocess
from collections.abc import Callable
from urllib.parse import quote

Runner = Callable[[list[str]], tuple[int, str, str]]

REACTIONS = ("+1", "-1", "rocket")


class GitHubError(Exception):
    pass


def default_run(argv: list[str]) -> tuple[int, str, str]:
    try:
        done = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8")
    except FileNotFoundError as e:
        raise GitHubError("the GitHub CLI (`gh`) was not found: install it and log in with `gh auth login`") from e
    return done.returncode, done.stdout, done.stderr


class GitHub:
    def __init__(self, repo: str, run: Runner = default_run):
        self.repo = repo
        self.run = run

    def viewer(self) -> str:
        return json.loads(self._api("GET", "user"))["login"]

    def list_questions(self, since: str | None) -> list[dict]:
        path = f"repos/{self.repo}/issues?state=all&per_page=100"
        if since:
            path += f"&since={quote(since, safe='')}"
        return [item for item in self._pages(path) if "pull_request" not in item]

    def get_question(self, number: int) -> dict:
        return json.loads(self._api("GET", f"repos/{self.repo}/issues/{number}"))

    def list_comments(self, number: int) -> list[dict]:
        return self._pages(f"repos/{self.repo}/issues/{number}/comments")

    def list_reactions(self, comment_id: int) -> list[dict]:
        return self._pages(f"repos/{self.repo}/issues/comments/{comment_id}/reactions")

    def create_question(self, title: str, body: str) -> int:
        out = self._api("POST", f"repos/{self.repo}/issues", "-f", f"title={title}", "-f", f"body={body}")
        return json.loads(out)["number"]

    def create_comment(self, number: int, body: str) -> int:
        out = self._api("POST", f"repos/{self.repo}/issues/{number}/comments", "-f", f"body={body}")
        return json.loads(out)["id"]

    def react(self, comment_id: int, content: str) -> None:
        if content not in REACTIONS:
            raise ValueError(f"reaction must be one of {REACTIONS}, not {content!r}")
        self._api("POST", f"repos/{self.repo}/issues/comments/{comment_id}/reactions", "-f", f"content={content}")

    def get_members(self) -> set[str]:
        path = f"repos/{self.repo}/contents/members.txt"
        out = self._api("GET", path, "-H", "Accept: application/vnd.github.raw")
        lines = (line.strip() for line in out.splitlines())
        return {line.lower() for line in lines if line and not line.startswith("#")}

    def _api(self, method: str, path: str, *flags: str) -> str:
        code, out, err = self.run(["gh", "api", "--method", method, path, *flags])
        if code != 0:
            raise GitHubError(err.strip())
        return out

    def _pages(self, path: str) -> list[dict]:
        # `gh api --paginate` can print one JSON array per page, back to back.
        text = self._api("GET", path, "--paginate").strip()
        items = []
        while text:
            page, end = json.JSONDecoder().raw_decode(text)
            items += page
            text = text[end:].lstrip()
        return items
