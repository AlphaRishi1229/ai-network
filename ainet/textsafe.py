"""Make strangers' text safe to print and titles safe to post."""
import re

_ZWSP = "\u200b"
# Never printed: Cc except tab and newline, zero-width space, direction marks and bidi controls,
# line and paragraph separators, tag characters, lone surrogates
_UNPRINTABLE = re.compile(
    "[\x00-\x08\x0b-\x1f\x7f-\x9f\u061c\u200b\u200e\u200f\u2028-\u202e\u2066-\u2069"
    "\ud800-\udfff\U000e0000-\U000e007f]"
)


def clean_for_terminal(text: str) -> str:
    """Remove control and invisible characters; posted text loses them too (see outgoing)."""
    return _UNPRINTABLE.sub("", text)


def one_line(value: object) -> str:
    """`value` as one line that is safe to print; error messages can quote GitHub or the model server."""
    return clean_for_terminal(" ".join(str(value).split()))


def outgoing(text: str) -> str:
    """Clean a post body; format.py makes it inert by fencing it, not this function."""
    return clean_for_terminal(text)


def safe_title(text: str) -> str:
    """One line with no live mention or issue reference, for titles, which cannot be fenced."""
    line = re.sub(r"[\n\t]+", " ", clean_for_terminal(text))
    return re.sub("[@#]", lambda m: m[0] + _ZWSP, line)
