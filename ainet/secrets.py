"""Spot text that looks like a credential. Returns pattern names, never the matched text."""
import re

_PATTERNS = {
    "api-key": re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{20,}"),
    "github-token": re.compile(r"gh[opusr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{20,}"),
    "aws-access-key": re.compile(r"AKIA[0-9A-Z]{16}"),
    "private-key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
}

_NAME = r"(?:api[_-]?key|secret|password|passwd|token)"
# The rest of the name stops at the next keyword, and the value is only peeked at (at most 200
# characters), so long runs of names stay linear and one assignment cannot swallow the next.
_ASSIGNMENT = re.compile(
    rf"{_NAME}(?:(?!{_NAME})[A-Za-z0-9_])*+[\"']?[ \t]*(?::=|[:=])[ \t]*[\"']?"
    r"(?=([A-Za-z0-9+/_=-]{8,200}+)(?![(\[]|\.[A-Za-z0-9_]))",
    re.IGNORECASE,
)


def find_secrets(text: str) -> list[str]:
    found = [name for name, pattern in _PATTERNS.items() if pattern.search(text)]
    if any(re.search("[A-Za-z]", m[1]) and re.search("[0-9]", m[1]) for m in _ASSIGNMENT.finditer(text)):
        found.append("assignment")
    return found
