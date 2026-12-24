import time

import pytest

from ainet.format import (
    MARKER_A, MARKER_Q, MAX_BACKTICK_RUN, QUESTION_TYPES, PostError, fence_for, parse_post, question_type,
    render_answer, render_question, title_for,
)


def fenced(content, marker=MARKER_Q, fence="```"):
    return f"{marker}\n{fence}text\n{content}\n{fence}"


def test_question_round_trip():
    p = parse_post(render_question("What is 2+2?", qtype="other", expires_days=30))
    assert (p.kind, p.text, p.fields["expires-days"]) == ("question", "What is 2+2?", "30")


def test_answer_round_trip_with_separator_in_text():
    body = render_answer("line one\n---\nline two", model="m:1", sources=["https://a"], donated=True)
    p = parse_post(body)
    assert p.kind == "answer" and p.text == "line one\n---\nline two"
    assert p.fields == {"model": "m:1", "sources": "https://a", "donated": "true"}


@pytest.mark.parametrize("text", [f"{MARKER_A}\nmodel: x\n---\n{MARKER_Q}", "---", "", "ends with newline\n"])
def test_text_survives_round_trip(text):
    assert parse_post(render_question(text, qtype="other")).text == text
    assert parse_post(render_answer(text, model="m", sources=[], donated=False)).text == text


def test_header_values_cannot_inject_lines():
    body = render_answer("real", model="m\n---\nfake", sources=["https://a\ndonated: true"], donated=False)
    p = parse_post(body)
    assert p.text == "real" and p.fields["donated"] == "false"


def test_crlf_body_from_the_web_editor_parses():
    p = parse_post(render_question("a\nb", qtype="other").replace("\n", "\r\n"))
    assert (p.kind, p.text) == ("question", "a\nb")


def test_blank_line_before_separator_so_github_shows_no_heading():
    for body in (render_question("q", qtype="other"), render_answer("a", model="m", sources=[], donated=False)):
        assert "\n\n---\n" in body and "\n\n\n" not in body


def test_body_without_the_blank_line_still_parses():
    p = parse_post(fenced("expires-days: 30\n---\nq"))
    assert (p.fields, p.text) == ({"expires-days": "30"}, "q")


def test_plain_chat_is_ignored():
    assert parse_post("thanks, this helped!") is None


def test_marker_without_separator_is_ignored():
    assert parse_post(fenced("model: x", MARKER_A)) is None


@pytest.mark.parametrize(
    "body", [None, "", "---", "\n" + fenced("---\nx"), "quoted " + fenced("---\nx"), "\x00\udcff"]
)
def test_invalid_input_returns_none(body):
    assert parse_post(body) is None


def test_broken_header_lines_are_skipped():
    p = parse_post(fenced("no colon here\n\n---\nq"))
    assert (p.fields, p.text) == ({}, "q")


def test_empty_sources_render_as_none():
    assert "sources: none" in render_answer("a", model="m", sources=[], donated=False)


def test_title_is_first_80_characters_of_first_line():
    assert title_for("x" * 100 + "\nsecond") == "Q: " + "x" * 80
    assert title_for("short\r\nsecond") == "Q: short"
    assert title_for("") == "Q: "


def test_donated_header_only_when_donated():
    assert parse_post(render_question("q", qtype="other", donated=True)).fields["donated"] == "true"
    assert "donated" not in parse_post(render_question("q", qtype="other")).fields


@pytest.mark.parametrize("content,n", [("plain", 3), ("a `b` c", 3), ("```py\nx\n```", 4), ("x ````` y", 6), ("", 3)])
def test_fence_is_longer_than_any_backtick_run(content, n):
    assert fence_for(content) == "`" * n


TRICKY = ["plain", "ping @octocat, see #5 and https://github.com/o/r/issues/3", "```python\nprint(1)\n```", "````\n```\n````",
          "line\n---\nline", "<!-- ainet:answer v1 -->", "\n\nleading and trailing\n\n", "a\r\nb", "`", "``````````", "ends with fence\n```",
          "`" * 32, "a\n" + "`" * 32 + "\n@octocat"]
CARRIAGE_RETURNS = ["a\r", "a\r\r", "a\r\n", "\r\n\r\n", "a\r\r\nb", "a\rb", "a\r\n\r"]


@pytest.mark.parametrize("text", TRICKY + CARRIAGE_RETURNS)
def test_any_text_round_trips_inside_one_fence(text):
    for body in (render_answer(text, "m", ["https://github.com/o/r"], False), render_question(text, qtype="other")):
        lines = body.split("\n")
        fence = lines[1].removesuffix("text")
        assert set(fence) == {"`"} and len(fence) >= 3 and body.rstrip("\n").split("\n")[-1] == fence
        assert not any(set(l) == {"`"} and len(l) >= len(fence) for l in lines[2:-1] if l)  # nothing inside can close it
        assert parse_post(body).text == text.replace("\r\n", "\n")


def test_exact_layout():
    assert render_question("q", qtype="other") == "<!-- ainet:question v1 -->\n```text\ntype: other\nexpires-days: 90\n\n---\nq\n```"
    assert render_answer("a\r\nb\n", "m", [], False) == (
        "<!-- ainet:answer v1 -->\n```text\nmodel: m\nsources: none\ndonated: false\n\n---\na\nb\n\n```"
    )


def test_fence_counts_backticks_in_the_header_lines():
    body = render_answer("```", model="````` m", sources=[], donated=False)
    assert body.split("\n")[1] == "``````text" and body.endswith("\n``````")


def test_header_values_are_inside_the_fence_and_round_trip():
    body = render_answer("a", model="big @model `x`", sources=["https://github.com/o/r/issues/3"], donated=True)
    p = parse_post(body)
    assert p.fields == {"model": "big @model `x`", "sources": "https://github.com/o/r/issues/3", "donated": "true"}
    assert body.split("\n")[1].startswith("```") and body.index("model:") > body.index("```")


@pytest.mark.parametrize("body", [
    "<!-- ainet:answer v1 -->\nmodel: m\n\n---\nold unfenced layout",
    "<!-- ainet:answer v1 -->\n```text\nmodel: m\n\n---\ntext\n````",          # closing fence longer
    "<!-- ainet:answer v1 -->\n````text\nmodel: m\n\n---\ntext\n```",          # closing fence shorter
    "<!-- ainet:answer v1 -->\n```text\nmodel: m\n\n---\ntext\n```\n@octocat trailing text",
    "<!-- ainet:answer v1 -->\n```text\nmodel: m\ntext with no separator\n```",
    fenced("---\ntext\n```\n@octocat"),  # the block ends early
    fenced("---\ntext\n`````\n@octocat"),
    fenced("```\n---\ntext"),  # ends early in the header
    fenced("---\nq", fence="``"),
    MARKER_Q + "\n``` text\n---\nq\n```",
    MARKER_Q + "\n```python\n---\nq\n```",
    MARKER_Q + "\n\n```text\n---\nq\n```",
    MARKER_Q + "\n```text\n---\nq",  # never closed
    MARKER_Q + "\n```text\n---\nq\n``` ",
])
def test_anything_else_is_not_a_post(body):
    assert parse_post(body) is None


def test_fence_without_text_and_trailing_newlines_are_accepted():
    assert parse_post(MARKER_Q + "\n```\n---\nq\n```\n\n").text == "q"
    assert parse_post(render_question("q", qtype="other").replace("\n", "\r\n") + "\r\n").text == "q"


HUGE = "`" * 1_000_000


@pytest.mark.parametrize(
    "body",
    [None, 7, b"bytes", ["a list"], object(), "", MARKER_Q, MARKER_A + "\n", HUGE, MARKER_Q + "\n" + HUGE,
     MARKER_Q + "\n" + HUGE + "text\n---\nq", fenced("\n" * 1_000_000), MARKER_Q + "\n" * 1_000_000],
    ids=["none", "int", "bytes", "list", "object", "empty", "marker", "marker-newline", "backticks",
         "marker-backticks", "unclosed-huge-fence", "no-separator", "only-newlines"],
)
def test_never_raises_on_junk(body):
    assert parse_post(body) is None


@pytest.mark.parametrize(
    "body",
    [fenced("---\nq", fence=HUGE), fenced(f"---\n{HUGE}\n@octocat"), fenced(f"---\nq {HUGE}", fence=HUGE)],
    ids=["huge-fence", "huge-inner-line", "huge-fence-and-run"],
)
def test_a_million_backticks_are_refused_quickly(body):
    start = time.perf_counter()
    assert parse_post(body) is None
    assert time.perf_counter() - start < 1


def test_a_run_of_32_backticks_is_the_longest_posted():
    assert MAX_BACKTICK_RUN == 32 and issubclass(PostError, ValueError)
    run = "`" * 32
    body = render_answer(run, model=run, sources=[], donated=False)
    assert body.split("\n")[1] == "`" * 33 + "text"
    assert (parse_post(body).text, parse_post(body).fields["model"]) == (run, run)


@pytest.mark.parametrize("render", [
    lambda run: render_question(run, qtype="other"),
    lambda run: render_question(f"a {run} b", qtype="other"),
    lambda run: render_answer(run, "m", [], False),
    lambda run: render_answer("a", run, [], False),
    lambda run: render_answer("a", "m", [run], False),
], ids=["question", "question-inline", "answer", "model", "sources"])
def test_a_longer_backtick_run_is_refused(render):
    with pytest.raises(PostError, match="^a run of more than 32 backticks cannot be posted$"):
        render("`" * 33)


def test_a_hand_written_fence_longer_than_33_is_not_a_post():
    assert parse_post(fenced("---\nq", fence="`" * 33)).text == "q"
    assert parse_post(fenced("---\nq", fence="`" * 34)) is None


def test_the_question_types_in_their_order_with_their_meanings():
    assert list(QUESTION_TYPES.items()) == [
        ("fix", "an error or failure, and how to fix it"),
        ("gotcha", "surprising behaviour tied to a specific tool or version"),
        ("recent", "a recent release or change the models may not know about"),
        ("howto", "how to do a specific task that takes trial and error"),
        ("other", "anything else"),
    ]


@pytest.mark.parametrize("qtype", ["fix", "gotcha", "recent", "howto", "other"])
def test_the_type_is_the_first_header_line_and_round_trips(qtype):
    body = render_question("q", qtype=qtype)
    assert body.split("\n")[2:4] == [f"type: {qtype}", "expires-days: 90"]
    assert question_type(parse_post(body).fields) == qtype


@pytest.mark.parametrize("qtype", ["bug", "Fix", " fix", "", "fix\nexpires-days: 1"])
def test_an_unknown_type_is_not_rendered(qtype):
    with pytest.raises(PostError):
        render_question("q", qtype=qtype)


def test_a_question_cannot_be_rendered_without_a_type():
    with pytest.raises(TypeError):
        render_question("q")


@pytest.mark.parametrize("fields", [
    {}, {"type": ""}, {"type": "bug"}, {"type": "FIX"}, {"type": " fix "}, {"type": "fix it"},
    {"type": "fix\x1b[2J"}, {"type": "x" * 100_000}, {"Type": "fix"},
])
def test_anything_but_a_known_type_reads_as_other(fields):
    assert question_type(fields) == "other"
