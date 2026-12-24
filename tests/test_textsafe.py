import io
import sys
import time
import unicodedata

import pytest

from ainet.textsafe import clean_for_terminal, outgoing, safe_title


def test_terminal_cleaning():
    assert clean_for_terminal("a\x1b[31mb\x07\n\tc\x00 @\u200bx") == "a[31mb\n\tc @x"


def test_terminal_cleaning_removes_every_control_character():
    controls = "".join(c for c in map(chr, range(sys.maxunicode + 1)) if unicodedata.category(c) == "Cc")
    assert clean_for_terminal(controls + "\u200b") == "\t\n"


@pytest.mark.parametrize("first,last", [
    (0x202A, 0x202E), (0x2066, 0x2069),  # bidi embeddings, overrides and isolates
    (0x200E, 0x200F), (0x061C, 0x061C),  # direction marks
    (0x2028, 0x2029),                    # line and paragraph separators
    (0xE0000, 0xE007F),                  # tag characters
    (0xD800, 0xDFFF),                    # lone surrogates
])
def test_terminal_cleaning_removes_invisible_characters(first, last):
    assert clean_for_terminal("a" + "".join(map(chr, range(first, last + 1))) + "b") == "ab"


def test_cleaned_text_with_a_lone_surrogate_can_be_printed():
    stream = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
    print(clean_for_terminal("a\ud800b"), file=stream, flush=True)
    assert stream.buffer.getvalue().startswith(b"ab")


def test_outgoing_only_cleans():
    code = "@dataclass  # see #12, GH-3, &amp; [x](https://github.com/o/r)"
    assert outgoing(code) == code
    assert outgoing("a\x00\u202e\nb") == "a\nb"


def test_safe_title():
    assert safe_title("ask @bob about #12\nnow") == "ask @\u200bbob about #\u200b12 now"


def test_safe_title_is_one_line_and_stable():
    once = safe_title("@@ ##1\n\n\ta\r\nb\u2028c\x0bd\x85e")
    assert once == "@\u200b@\u200b #\u200b#\u200b1 a bcde"
    assert safe_title(once) == once


@pytest.mark.parametrize("char", ["a", "@", "#", "\n", "\x00", "\u200b", "\u202e", "\ud800"])
def test_long_input_is_fast(char):
    text = char * 200_000
    start = time.perf_counter()
    clean_for_terminal(text), outgoing(text), safe_title(text)
    assert time.perf_counter() - start < 1
