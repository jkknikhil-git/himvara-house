"""One chat call, tried across models until one answers."""
import json
import logging
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait

import httpx

from app.config import settings

log = logging.getLogger("llm")


class LLMUnavailable(Exception):
    pass


_resting: dict[str, float] = {}  # model -> time it may be tried again
_workers = ThreadPoolExecutor(16, thread_name_prefix="llm")
_client = httpx.Client(timeout=httpx.Timeout(20, connect=8))


def _providers() -> list[tuple[str, str, str, dict]]:
    """In the order they are tried. Groq is much faster, so it leads and the free OpenRouter models back it up."""
    out = []
    if settings.groq_api_key:
        for m in settings.groq_model.split(","):
            out.append(("https://api.groq.com/openai/v1/chat/completions", settings.groq_api_key,
                        m.strip(), {"reasoning_effort": "low"}))
    if settings.openrouter_api_key:
        for m in settings.openrouter_models.split(","):
            if m.strip():
                out.append(("https://openrouter.ai/api/v1/chat/completions", settings.openrouter_api_key,
                            m.strip(), {"reasoning": {"effort": "low"}}))
    return out


def groq_status() -> str:
    """Can Groq be used? Asks for its model list, which costs no chat quota.

    Providers retire models, and the fallbacks hide it when one stops working.
    """
    if not settings.groq_api_key:
        return "not set"
    try:
        r = _client.get("https://api.groq.com/openai/v1/models",
                        headers={"Authorization": f"Bearer {settings.groq_api_key}"})
        if r.status_code != 200:
            return f"key rejected ({r.status_code})"
        known = {m["id"] for m in r.json()["data"]}
        gone = [m.strip() for m in settings.groq_model.split(",") if m.strip() not in known]
        return f"model {', '.join(gone)} no longer exists" if gone else "ok"
    except (httpx.HTTPError, ValueError, KeyError) as e:
        return f"unreachable ({type(e).__name__})"


def _post(url: str, key: str, body: dict, seconds: float) -> tuple[int, dict, float | None]:
    """httpx times out between bytes, but OpenRouter sends keep-alive bytes, so enforce a total limit."""
    stop = time.monotonic() + seconds
    with _client.stream("POST", url, headers={"Authorization": f"Bearer {key}"}, json=body) as r:
        raw = b""
        for part in r.iter_bytes():
            raw += part
            if time.monotonic() > stop:
                raise httpx.ReadTimeout(f"no answer in {seconds:.0f}s")
        try:
            wait_for = float(r.headers.get("retry-after", ""))
        except ValueError:
            wait_for = None
        return r.status_code, json.loads(raw), wait_for


def _ask(provider: tuple[str, str, str, dict], messages: list[dict], tools: list[dict] | None,
         seconds: float) -> dict | None:
    """One model, one try. None means it failed and is rested for a while."""
    url, key, model, extra = provider
    body = {"model": model, "messages": messages, "temperature": 0.2, "max_tokens": 700, **extra}
    if tools:
        body["tools"] = tools
    started, wait_for = time.monotonic(), None
    try:
        status, data, wait_for = _post(url, key, body, seconds)
        if status == 200 and data.get("choices"):
            msg = data["choices"][0]["message"]
            if msg.get("content") or msg.get("tool_calls"):
                log.info("%s answered in %.1fs, %s tokens", model, time.monotonic() - started,
                         (data.get("usage") or {}).get("total_tokens"))
                return {"role": "assistant", "content": msg.get("content") or "", "_model": model,
                        **({"tool_calls": msg["tool_calls"]} if msg.get("tool_calls") else {})}
        error = str(data.get("error") or "empty reply")
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as e:
        error = repr(e)
    # Believe the provider about when to come back. A spent daily quota will not recover in a minute.
    rest = wait_for if wait_for is not None else 900 if "per-day" in error else 20
    _resting[model] = time.time() + min(rest, 900)
    log.warning("%s failed: %s", model, error[:200])
    return None


def chat(messages: list[dict], tools: list[dict] | None = None, deadline: float | None = None) -> dict:
    """Return the assistant message. Raises LLMUnavailable when every model fails.

    Hedged: free models are usually quick but sometimes stall, so after `hedge_seconds`
    of silence the next model is asked as well and the first good answer wins. A model
    that fails outright is replaced at once.

    `deadline` is a time.monotonic() value shared by all calls in one chat turn.
    """
    stop = min(deadline or float("inf"), time.monotonic() + settings.model_seconds + settings.hedge_seconds)
    everyone = _providers()
    ready = lambda p: _resting.get(p[2], 0)
    queue = [p for p in everyone if ready(p) <= time.time()]
    messages = list(messages)  # a losing request may still be reading this after we return
    running: set[Future] = set()

    def wait_for_someone() -> list:
        """Nobody is free. If one is back within a few seconds, a short wait beats a poor answer."""
        soonest = min(everyone, key=ready)
        pause = max(ready(soonest) - time.time(), 0) + 0.2
        if pause > min(settings.patience_seconds, stop - time.monotonic()):
            return []
        time.sleep(pause)
        return [soonest]

    if not queue and everyone:
        queue = wait_for_someone()
    tries = len(everyone) + 2
    while queue or running:
        left = stop - time.monotonic()
        if left <= 0:
            break
        if queue:
            tries -= 1
            running.add(_workers.submit(_ask, queue.pop(0), messages, tools, min(left, settings.model_seconds)))
        done, running = wait(running, timeout=min(left, settings.hedge_seconds) if queue else left,
                             return_when=FIRST_COMPLETED)
        for f in done:
            if f.result():
                return f.result()
        if not queue and not running and tries > 0:
            queue = wait_for_someone()
    raise LLMUnavailable
