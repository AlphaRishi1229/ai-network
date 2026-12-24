"""Render and parse the text of posts. Bodies read from GitHub are untrusted."""

from dataclasses import dataclass

MARKER_Q = "<!-- ainet:question v1 -->"
MARKER_A = "<!-- ainet:answer v1 -->"
_KINDS = {MARKER_Q: "question", MARKER_A: "answer"}


@dataclass(frozen=True)
class Post:
    kind: str
    fields: dict[str, str]
    text: str


def _render(marker: str, fields: dict[str, str], text: str) -> str:
    # Collapse whitespace so a value cannot add header lines or end the header early.
    header = [f"{key}: {' '.join(value.split())}" for key, value in fields.items()]
    # The blank line stops GitHub rendering the header as a heading.
    return "\n".join([marker, *header, "", "---", text])


def render_question(text: str, expires_days: int = 90, donated: bool = False) -> str:
    fields = {"expires-days": str(expires_days)}
    if donated:
        fields["donated"] = "true"
    return _render(MARKER_Q, fields, text)


def render_answer(text: str, model: str, sources: list[str], donated: bool) -> str:
    fields = {
        "model": model,
        "sources": ", ".join(sources) or "none",
        "donated": "true" if donated else "false",
    }
    return _render(MARKER_A, fields, text)


def parse_post(body: str) -> Post | None:
    if not isinstance(body, str):  # GitHub sends null for an empty issue body
        return None
    marker, *lines = body.replace("\r\n", "\n").split("\n")  # web edits use CRLF
    if marker not in _KINDS or "---" not in lines:
        return None
    end = lines.index("---")
    fields = {}
    for line in lines[:end]:
        key, colon, value = line.partition(":")
        if colon:
            fields[key.strip()] = value.strip()
    return Post(_KINDS[marker], fields, "\n".join(lines[end + 1 :]))


def title_for(text: str) -> str:
    return "Q: " + text.partition("\n")[0].rstrip("\r")[:80]
