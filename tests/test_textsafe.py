import sys
import time
import unicodedata

import pytest

from ainet.textsafe import clean_for_terminal, defuse, outgoing


def test_terminal_cleaning():
    assert clean_for_terminal("a\x1b[31mb\x07\n\tc\x00 @\u200bx") == "a[31mb\n\tc @x"


def test_terminal_cleaning_removes_every_control_character():
    controls = "".join(c for c in map(chr, range(sys.maxunicode + 1)) if unicodedata.category(c) == "Cc")
    assert clean_for_terminal(controls + "\u200b") == "\t\n"


def test_defuse():
    assert defuse("ask @octocat about #12, see https://GitHub.com/o/r/issues/3; # heading, C# is fine") == \
        "ask @\u200boctocat about #\u200b12, see https://GitHub.com\u200b/o/r/issues/3; # heading, C# is fine"


def test_defuse_handles_every_occurrence():
    assert defuse("@@a #1#2 GITHUB.COM/a github.com/b @") == \
        "@\u200b@\u200ba #\u200b1#\u200b2 GITHUB.COM\u200b/a github.com\u200b/b @\u200b"


def test_defuse_adds_nothing_the_second_time():
    once = defuse("@a #1 github.com/x")
    assert defuse(once) == once


def test_outgoing_cleans_before_it_defuses():
    # a control character must not hide a reference from the defusing
    assert outgoing("#\x001 github.com\x00/x @\u200bbob") == "#\u200b1 github.com\u200b/x @\u200bbob"


def test_outgoing_is_stable_and_reversible_for_reading():
    code = "@dataclass\nclass A: color = '#333'  # go get github.com/x/y"
    assert outgoing(outgoing(code)) == outgoing(code) and clean_for_terminal(outgoing(code)) == code


@pytest.mark.parametrize("char", ["a", "@", "#", "g", "\x00", "\u200b"])
def test_long_input_is_fast(char):
    text = char * 200_000
    start = time.perf_counter()
    clean_for_terminal(text), defuse(text), outgoing(text)
    assert time.perf_counter() - start < 1
