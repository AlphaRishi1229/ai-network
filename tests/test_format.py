import pytest

from ainet.format import MARKER_A, MARKER_Q, parse_post, render_answer, render_question, title_for


def test_question_round_trip():
    p = parse_post(render_question("What is 2+2?", expires_days=30))
    assert (p.kind, p.text, p.fields["expires-days"]) == ("question", "What is 2+2?", "30")


def test_answer_round_trip_with_separator_in_text():
    body = render_answer("line one\n---\nline two", model="m:1", sources=["https://a"], donated=True)
    p = parse_post(body)
    assert p.kind == "answer" and p.text == "line one\n---\nline two"
    assert p.fields == {"model": "m:1", "sources": "https://a", "donated": "true"}


@pytest.mark.parametrize("text", [f"{MARKER_A}\nmodel: x\n---\n{MARKER_Q}", "---", "", "ends with newline\n"])
def test_text_survives_round_trip(text):
    assert parse_post(render_question(text)).text == text
    assert parse_post(render_answer(text, model="m", sources=[], donated=False)).text == text


def test_header_values_cannot_inject_lines():
    body = render_answer("real", model="m\n---\nfake", sources=["https://a\ndonated: true"], donated=False)
    p = parse_post(body)
    assert p.text == "real" and p.fields["donated"] == "false"


def test_crlf_body_from_the_web_editor_parses():
    p = parse_post(render_question("a\nb").replace("\n", "\r\n"))
    assert (p.kind, p.text) == ("question", "a\nb")


def test_blank_line_before_separator_so_github_shows_no_heading():
    for body in (render_question("q"), render_answer("a", model="m", sources=[], donated=False)):
        assert "\n\n---\n" in body and "\n\n\n" not in body


def test_body_without_the_blank_line_still_parses():
    p = parse_post(f"{MARKER_Q}\nexpires-days: 30\n---\nq")
    assert (p.fields, p.text) == ({"expires-days": "30"}, "q")


def test_plain_chat_is_ignored():
    assert parse_post("thanks, this helped!") is None


def test_marker_without_separator_is_ignored():
    assert parse_post("<!-- ainet:answer v1 -->\nmodel: x") is None


@pytest.mark.parametrize(
    "body", [None, "", "---", "\n" + MARKER_Q + "\n---\nx", "quoted " + MARKER_Q + "\n---\nx", "\x00\udcff"]
)
def test_invalid_input_returns_none(body):
    assert parse_post(body) is None


def test_broken_header_lines_are_skipped():
    p = parse_post(f"{MARKER_Q}\nno colon here\n\n---\nq")
    assert (p.fields, p.text) == ({}, "q")


def test_empty_sources_render_as_none():
    assert "sources: none" in render_answer("a", model="m", sources=[], donated=False)


def test_title_is_first_80_characters_of_first_line():
    assert title_for("x" * 100 + "\nsecond") == "Q: " + "x" * 80
    assert title_for("short\r\nsecond") == "Q: short"
    assert title_for("") == "Q: "


def test_donated_header_only_when_donated():
    assert parse_post(render_question("q", donated=True)).fields["donated"] == "true"
    assert "donated" not in parse_post(render_question("q")).fields
