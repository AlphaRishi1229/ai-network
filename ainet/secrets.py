"""Spot text that looks like a credential. Returns pattern names, never the matched text."""
import re

_PATTERNS = {
    "api-key": re.compile(r"(?<![A-Za-z0-9])(?:sk-[A-Za-z0-9_-]{20,}|sk_live_[A-Za-z0-9]{16,})"),
    "github-token": re.compile(r"gh[opusr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{20,}"),
    "huggingface-token": re.compile(r"hf_[A-Za-z0-9]{30,}"),
    "slack-token": re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}"),
    "google-api-key": re.compile(r"AIza[A-Za-z0-9_-]{35}"),
    "gitlab-token": re.compile(r"glpat-[A-Za-z0-9_-]{20,}"),
    "aws-access-key": re.compile(r"(?:AKIA|ASIA)[0-9A-Z]{16}"),
    "private-key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY(?: BLOCK)?-----"),
    # the lookbehind allows one start per run, which keeps long runs linear
    "jwt": re.compile(r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}"),
    # both want a digit, so prose and placeholder passwords pass
    "bearer-token": re.compile(r"Bearer\s+(?=[A-Za-z._~+/-]*[0-9])[A-Za-z0-9._~+/-]{20,}"),
    "url-credentials": re.compile(r"://[^/\s:@]+:(?=[^/\s:@0-9]*[0-9])[^/\s:@]{6,}@"),
}

# A name that ends in a keyword, then an optional closing quote and bracket, then the separator,
# which may carry a type annotation. The value is only peeked at (at most 200 characters), so one
# assignment cannot swallow the next and long input stays linear.
_ASSIGNMENT = re.compile(
    r"(?:api[_-]?key|access[_-]?key|secret(?:[_-]?key)?|passw(?:or)?d|token)"
    r"(?:[\"']\]?)?[ \t]*"
    r"(?:(?::[ \t]*[A-Za-z_][A-Za-z0-9_]*[ \t]*)?=|:=|:)[ \t]*[\"']?"
    r"(?=([A-Za-z0-9+/_=-]{8,200}+)(?![(\[]|\.[A-Za-z0-9_]))",
    re.IGNORECASE,
)


def find_secrets(text: str) -> list[str]:
    found = [name for name, pattern in _PATTERNS.items() if pattern.search(text)]
    if any(re.search("[A-Za-z]", m[1]) and re.search("[0-9]", m[1]) for m in _ASSIGNMENT.finditer(text)):
        found.append("assignment")
    return found
