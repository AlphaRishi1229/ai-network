import http.client
import io
import json
import urllib.error
import urllib.request

import pytest

import ainet.llm
from ainet.config import Config
from ainet.llm import (
    CONTEXT_TOKENS, MAX_QUESTION_CHARS, MAX_REFERENCE_CHARS, MAX_REFERENCES,
    ModelUnavailable, build_opener, default_post, embed, generate, generate_reply, list_models,
)


def raising(exc):
    def post(url, payload, timeout):
        raise exc

    return post


def test_size_caps():
    assert (MAX_QUESTION_CHARS, MAX_REFERENCES, MAX_REFERENCE_CHARS, CONTEXT_TOKENS) == (2000, 3, 1200, 8192)


def test_generate_payload_is_exact(fake_post, cfg):
    fake_post.reply({"response": "  hi \n"})
    assert generate("p", cfg, post=fake_post) == "hi"
    url, payload, timeout = fake_post.calls[0]
    assert url == cfg.ollama_url + "/api/generate" and timeout == cfg.answer_timeout_s
    assert payload == {
        "model": cfg.answer_model, "prompt": "p", "stream": False, "think": False,
        "options": {"num_predict": cfg.answer_max_tokens, "num_ctx": CONTEXT_TOKENS},
    }


def test_embed_payload_is_exact(fake_post, cfg):
    fake_post.reply({"embeddings": [[0.5, 0.25]]})
    assert embed("x", cfg, post=fake_post) == [0.5, 0.25]
    url, payload, _ = fake_post.calls[0]
    assert url == cfg.ollama_url + "/api/embed" and payload == {"model": cfg.embed_model, "input": "x"}


@pytest.mark.parametrize("call,model", [(generate, "m"), (embed, "e")])
@pytest.mark.parametrize("exc,needle,kind", [
    (ConnectionRefusedError(), "127.0.0.1:11434.*start Ollama", "unreachable"),
    (urllib.error.URLError("down"), "start Ollama", "unreachable"),
    (http.client.RemoteDisconnected("gone"), "start Ollama", "unreachable"),
    (TimeoutError(), "did not answer within {timeout} seconds", "timeout"),
    (urllib.error.URLError(TimeoutError()), "did not answer within {timeout} seconds", "timeout"),
    (urllib.error.HTTPError("u", 404, "Not Found", {}, None), "ollama pull {model}", "missing-model"),
    (urllib.error.HTTPError("u", 400, "Bad Request", {}, None), "400", "http"),
    (urllib.error.HTTPError("u", 500, "Server Error", {}, None), "500", "http"),
    (http.client.IncompleteRead(b""), "unexpected reply", "malformed"),
    (json.JSONDecodeError("no", "<html>", 0), "unexpected reply", "malformed"),
])
def test_every_transport_failure_is_model_unavailable(cfg, call, model, exc, needle, kind):
    with pytest.raises(ModelUnavailable, match=needle.format(model=model, timeout=cfg.answer_timeout_s)) as caught:
        call("p", cfg, post=raising(exc))
    assert caught.value.kind == kind and caught.value.server_level is (kind in ("unreachable", "missing-model"))
    assert ("start Ollama" in str(caught.value)) is (kind == "unreachable")


@pytest.mark.parametrize("reply", [
    {}, [], {"response": None}, {"response": 1}, {"embeddings": None}, {"embeddings": []}, {"embeddings": [[]]},
    {"embeddings": [None]}, {"embeddings": [["a"]]},
])
def test_malformed_replies_are_model_unavailable(cfg, fake_post, reply):
    fake_post.reply(reply)
    fake_post.reply(reply)
    for call in (generate, embed):
        with pytest.raises(ModelUnavailable, match="unexpected reply") as caught:
            call("p", cfg, post=fake_post)
        assert caught.value.kind == "malformed"


def test_default_post_uses_no_proxy_and_follows_no_redirect(monkeypatch):
    monkeypatch.setenv("http_proxy", "http://proxy.invalid:9")
    kinds = {type(h).__name__ for h in build_opener().handlers}
    assert "ProxyHandler" not in kinds and "NoRedirect" in kinds and "HTTPRedirectHandler" not in kinds


@pytest.mark.parametrize("code", [301, 302, 303, 307, 308])
def test_a_redirect_raises(code):
    req = urllib.request.Request("http://127.0.0.1:11434/api/generate", data=b"{}")
    with pytest.raises(urllib.error.HTTPError) as caught:
        build_opener().error("http", req, io.BytesIO(), code, "Moved", {"location": "http://evil.example/"})
    assert caught.value.code == code


def test_default_post_sends_json_through_that_opener(monkeypatch):
    sent = []

    class Opener:
        def open(self, request, timeout):
            sent.append((request, timeout))
            return io.BytesIO(b'{"response": "ok"}')

    monkeypatch.setattr(ainet.llm, "build_opener", Opener)
    assert default_post("http://127.0.0.1:11434/api/generate", {"a": 1}, 7) == {"response": "ok"}
    (request, timeout), = sent
    assert (request.full_url, request.get_method(), timeout) == ("http://127.0.0.1:11434/api/generate", "POST", 7)
    assert json.loads(request.data) == {"a": 1}
    assert request.get_header("Content-type") == "application/json"


def test_fake_post(cfg, fake_post):
    a, b = fake_post.vector("a"), fake_post.vector("b")
    assert a == fake_post.vector("a") and len(a) >= 16
    assert sum(x * x for x in a) == 1 and abs(sum(x * y for x, y in zip(a, b))) < 0.5
    assert embed("a", cfg, post=fake_post) == a and generate("p", cfg, post=fake_post) == "model answer"
    fake_post.reply_text("t")
    fake_post.reply_embedding([1.0])
    assert generate("q", cfg, post=fake_post) == "t" and embed("a", cfg, post=fake_post) == [1.0]
    fake_post.fail_generate_once(TimeoutError())
    assert embed("a", cfg, post=fake_post) == a
    with pytest.raises(ModelUnavailable):
        generate("r", cfg, post=fake_post)
    fake_post.fail_once(TimeoutError())
    with pytest.raises(ModelUnavailable):
        embed("a", cfg, post=fake_post)
    fake_post.set_all_vectors_equal()
    assert embed("a", cfg, post=fake_post) == embed("b", cfg, post=fake_post)
    assert fake_post.prompts == ["p", "q", "r"]


@pytest.mark.parametrize("reply, truncated", [
    ({"response": " hi ", "done_reason": "length"}, True),
    ({"response": " hi ", "done_reason": "stop"}, False),
    ({"response": " hi "}, False),
])
def test_generate_reply_says_whether_the_text_was_cut_off(fake_post, cfg, reply, truncated):
    fake_post.reply(reply)
    assert generate_reply("p", cfg, post=fake_post) == ("hi", truncated)


@pytest.mark.parametrize("call", [generate, embed])
def test_an_empty_model_name_is_never_sent(fake_post, call):
    with pytest.raises(ModelUnavailable, match="Run ainet setup") as caught:
        call("p", Config(repo="o/r"), post=fake_post)
    assert caught.value.server_level and not fake_post.calls


def test_list_models_gives_each_name_and_its_capabilities(fake_post, cfg):
    fake_post.reply({"models": [
        {"name": "gemma4:12b", "size": 1, "capabilities": ["completion", "vision"]},
        {"name": "old:latest"},
    ]})
    assert list_models(cfg, post=fake_post) == [("gemma4:12b", ["completion", "vision"]), ("old:latest", None)]
    assert fake_post.calls == [(cfg.ollama_url + "/api/tags", None, 5)]


def test_list_models_may_find_none(fake_post, cfg):
    fake_post.reply({"models": []})
    assert list_models(cfg, post=fake_post) == []


@pytest.mark.parametrize("exc,kind", [
    (ConnectionRefusedError(), "unreachable"), (urllib.error.URLError("down"), "unreachable"),
    (TimeoutError(), "timeout"), (urllib.error.URLError(TimeoutError()), "timeout"),
    (urllib.error.HTTPError("u", 404, "Not Found", {}, None), "http"),
    (urllib.error.HTTPError("u", 500, "Server Error", {}, None), "http"),
    (json.JSONDecodeError("no", "<html>", 0), "malformed"),
])
def test_a_failure_to_list_models_is_model_unavailable(cfg, exc, kind):
    with pytest.raises(ModelUnavailable) as caught:
        list_models(cfg, post=raising(exc))
    assert caught.value.kind == kind


@pytest.mark.parametrize("reply", [
    [], {}, {"models": None}, {"models": {}}, {"models": ["m"]}, {"models": [{}]}, {"models": [{"name": 1}]},
    {"models": [{"name": "m", "capabilities": "completion"}]},
    {"models": [{"name": ""}]}, {"models": [{"name": "  "}]},
])
def test_a_models_reply_of_another_shape_is_malformed(cfg, fake_post, reply):
    fake_post.reply(reply)
    with pytest.raises(ModelUnavailable, match="unexpected reply") as caught:
        list_models(cfg, post=fake_post)
    assert caught.value.kind == "malformed"


def test_models_are_listed_with_a_get_through_that_opener(monkeypatch, cfg):
    sent = []

    class Opener:
        def open(self, request, timeout):
            sent.append((request.full_url, request.get_method(), request.data, timeout))
            return io.BytesIO(b'{"models": []}')

    monkeypatch.setattr(ainet.llm, "build_opener", Opener)
    assert list_models(cfg) == []
    assert sent == [("http://127.0.0.1:11434/api/tags", "GET", None, 5)]
