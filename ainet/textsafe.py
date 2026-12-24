"""Make strangers' text safe to print and outgoing text safe to post."""
import re

_ZWSP = "\u200b"
# Unicode category Cc except tab and newline, the zero-width space defuse adds, and bidi controls
_UNPRINTABLE = re.compile("[\x00-\x08\x0b-\x1f\x7f-\x9f\u200b\u202a-\u202e\u2066-\u2069]")
_REFERENCE = re.compile(rf"@(?!{_ZWSP})|#(?=\d)|&(?=[#A-Za-z])|(?i:gh-)(?=\d)|(?i:github\.com)(?=/)")


def clean_for_terminal(text: str) -> str:
    """Remove control characters, U+200B and bidi controls; posted text loses them too (see outgoing)."""
    return _UNPRINTABLE.sub("", text)


def defuse(text: str) -> str:
    """Stop a post from mentioning people or cross-referencing issues, HTML entities included."""
    return _REFERENCE.sub(lambda m: m[0] + _ZWSP, text)


def outgoing(text: str) -> str:
    return defuse(clean_for_terminal(text))
