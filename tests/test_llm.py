import time

import httpx
import pytest

from app import llm
from app.config import settings

OK = {"choices": [{"message": {"content": "hello"}}]}


@pytest.fixture
def server(monkeypatch):
    llm._resting.clear()
    monkeypatch.setattr(settings, "openrouter_api_key", "k")
    monkeypatch.setattr(settings, "openrouter_models", "a,b")
    monkeypatch.setattr(settings, "groq_api_key", "")
    monkeypatch.setattr(settings, "patience_seconds", 1)

    def use(handler):
        monkeypatch.setattr(llm, "_client", httpx.Client(transport=httpx.MockTransport(handler)))
    return use


def model(request):
    import json
    return json.loads(request.content)["model"]


def test_falls_through_to_next_model_and_rests_the_first(server):
    calls = []

    def handler(req):
        calls.append(model(req))
        return httpx.Response(429, json={"error": "busy"}) if model(req) == "a" else httpx.Response(200, json=OK)
    server(handler)
    assert llm.chat([])["content"] == "hello"
    llm.chat([])
    assert calls == ["a", "b", "b"]


@pytest.mark.parametrize("bad", [httpx.Response(200, text="<html>"), httpx.Response(200, json={"choices": []}),
                                 httpx.Response(500, json={"error": "x"}),
                                 httpx.Response(200, json={"choices": [{"message": {"content": None}}]})])
def test_garbage_from_every_model_is_unavailable(server, bad):
    server(lambda req: bad)
    with pytest.raises(llm.LLMUnavailable):
        llm.chat([])


def test_slow_drip_is_cut_off(server, monkeypatch):
    monkeypatch.setattr(settings, "model_seconds", 0.3)

    class Drip(httpx.SyncByteStream):
        def __iter__(self):
            for _ in range(100):
                time.sleep(0.05)
                yield b" "
    server(lambda req: httpx.Response(200, stream=Drip()))
    started = time.monotonic()
    with pytest.raises(llm.LLMUnavailable):
        llm.chat([])
    assert time.monotonic() - started < 2


def test_stalled_model_is_hedged(server, monkeypatch):
    monkeypatch.setattr(settings, "hedge_seconds", 0.2)

    def handler(req):
        if model(req) == "a":
            time.sleep(1.5)
        return httpx.Response(200, json={"choices": [{"message": {"content": model(req)}}]})
    server(handler)
    started = time.monotonic()
    assert llm.chat([])["content"] == "b"
    assert time.monotonic() - started < 1


def test_quick_model_is_not_hedged(server):
    calls = []

    def handler(req):
        calls.append(model(req))
        return httpx.Response(200, json=OK)
    server(handler)
    llm.chat([])
    assert calls == ["a"]


def test_turn_deadline_is_respected(server):
    server(lambda req: time.sleep(1.5) or httpx.Response(200, json=OK))
    started = time.monotonic()
    with pytest.raises(llm.LLMUnavailable):
        llm.chat([], deadline=time.monotonic() + 0.4)
    assert time.monotonic() - started < 1


@pytest.mark.parametrize("reply,expected", [
    (httpx.Response(200, json={"data": [{"id": "good"}]}), "ok"),
    (httpx.Response(200, json={"data": [{"id": "other"}]}), "model good no longer exists"),
    (httpx.Response(401, json={"error": "bad key"}), "key rejected (401)"),
])
def test_groq_status_notices_retired_models_and_bad_keys(server, monkeypatch, reply, expected):
    monkeypatch.setattr(settings, "groq_api_key", "k")
    monkeypatch.setattr(settings, "groq_model", "good")
    server(lambda req: reply)
    assert llm.groq_status() == expected


def test_groq_is_tried_first(server, monkeypatch):
    monkeypatch.setattr(settings, "groq_api_key", "k")
    server(lambda req: httpx.Response(200, json=OK))
    assert llm.chat([])["_model"] == settings.groq_model.split(",")[0]


def test_busy_model_is_retried_when_it_says_it_is_back(server):
    calls = []

    def handler(req):
        calls.append(model(req))
        if len(calls) <= 2:
            return httpx.Response(429, json={"error": "busy"}, headers={"retry-after": "0.3" if model(req) == "a" else "60"})
        return httpx.Response(200, json=OK)
    server(handler)
    assert llm.chat([])["content"] == "hello" and calls == ["a", "b", "a"]


def test_does_not_wait_for_a_model_that_is_gone_for_long(server):
    server(lambda req: httpx.Response(429, json={"error": "busy"}, headers={"retry-after": "300"}))
    started = time.monotonic()
    with pytest.raises(llm.LLMUnavailable):
        llm.chat([])
    assert time.monotonic() - started < 0.8


def test_always_busy_model_does_not_loop_forever(server):
    server(lambda req: httpx.Response(429, json={"error": "busy"}, headers={"retry-after": "0"}))
    started = time.monotonic()
    with pytest.raises(llm.LLMUnavailable):
        llm.chat([])
    assert time.monotonic() - started < 5
