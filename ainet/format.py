"""Render and parse the text of posts. Bodies read from GitHub are untrusted."""

import re
from dataclasses import dataclass

MARKER_Q = "<!-- ainet:question v1 -->"
MARKER_A = "<!-- ainet:answer v1 -->"
_KINDS = {MARKER_Q: "question", MARKER_A: "answer"}
# GitHub caps an opening fence at 255 backticks, so a much longer one is closed by a shorter line inside it.
MAX_BACKTICK_RUN = 32
# The kinds of question, in the order they are listed, each with what it means.
QUESTION_TYPES = {
    "fix": "an error or failure, and how to fix it",
    "gotcha": "surprising behaviour tied to a specific tool or version",
    "recent": "a recent release or change the models may not know about",
    "howto": "how to do a specific task that takes trial and error",
    "other": "anything else",
}


class PostError(ValueError):
    """Text that cannot be posted as it is."""


@dataclass(frozen=True)
class Post:
    kind: str
    fields: dict[str, str]
    text: str


def fence_for(content: str) -> str:
    """A backtick fence that nothing in content can close."""
    return "`" * max(3, 1 + max(map(len, re.findall("`+", content)), default=0))


def _render(marker: str, fields: dict[str, str], text: str) -> str:
    # Collapse whitespace so a value cannot add header lines or end the header early.
    header = [f"{key}: {' '.join(value.split())}" for key, value in fields.items()]
    # The body uses "\n" only. A CR before a CRLF stays, so that parsing gives back what replace() would.
    text = re.sub(r"(?<!\r)\r\n", "\n", text)
    if text.endswith("\r"):
        text += "\r"  # else it joins the newline before the closing fence and parsing drops it
    content = "\n".join([*header, "", "---", text])
    # Fenced, so GitHub makes no mention, issue reference, link or HTML out of any of it.
    fence = fence_for(content)
    if len(fence) > MAX_BACKTICK_RUN + 1:
        raise PostError(f"a run of more than {MAX_BACKTICK_RUN} backticks cannot be posted")
    return "\n".join([marker, fence + "text", content, fence])


def render_question(text: str, expires_days: int = 90, donated: bool = False, *, qtype: str) -> str:
    if qtype not in QUESTION_TYPES:
        raise PostError(f"the type must be one of {', '.join(QUESTION_TYPES)}")
    fields = {"type": qtype, "expires-days": str(expires_days)}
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
    lines = body.replace("\r\n", "\n").split("\n")  # web edits use CRLF
    while lines and not lines[-1]:
        lines.pop()
    if len(lines) < 3 or lines[0] not in _KINDS:
        return None
    marker, opening, *lines, fence = lines
    if not 3 <= len(fence) <= MAX_BACKTICK_RUN + 1 or fence.strip("`") or opening not in (fence, fence + "text"):
        return None
    # A line of that many backticks would end the block early, leaving what follows live on GitHub.
    if "---" not in lines or any(len(line) >= len(fence) and not line.strip("`") for line in lines):
        return None
    end = lines.index("---")
    fields = {}
    for line in lines[:end]:
        key, colon, value = line.partition(":")
        if colon:
            fields[key.strip()] = value.strip()
    return Post(_KINDS[marker], fields, "\n".join(lines[end + 1 :]))


def question_type(fields: dict[str, str]) -> str:
    """The type a question's header gives, or "other": nothing else from the board is kept as a type."""
    value = fields.get("type")
    return value if value in QUESTION_TYPES else "other"


def title_for(text: str) -> str:
    return "Q: " + text.partition("\n")[0].rstrip("\r")[:80]
