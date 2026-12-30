"""Where the brochure comes from, and which version is in use.

With GOOGLE_DOC set, the hotel's owner edits a Google Doc and the chatbot follows within
minutes. The Doc only needs "anyone with the link can view", so no Google key is stored.

A bad edit must not break the chatbot. A new version is used only if it passes `check`;
otherwise the last good one stays. Good versions are saved in Postgres, because free
hosts wipe local files. If even that is missing, the text in data/brochure is used.
"""
import hashlib
import logging
import re
import threading
from datetime import datetime, timezone

import httpx

from app.config import settings
from app.rag import vectors
from app.rag.ingest import built_in_text, parse

log = logging.getLogger("brochure")
_lock = threading.Lock()
_state: dict = {"chunks": None, "version": "", "text": "", "from": "built-in", "changed": None, "problem": None}


class BadBrochure(Exception):
    """Readable by the hotel's owner: it is shown in /healthz."""


def current() -> list[dict]:
    if _state["chunks"] is None:
        _state.update(chunks=parse(), text=built_in_text())
        _state["version"] = _digest(_state["text"])
    return _state["chunks"]


def version() -> str:
    current()
    return _state["version"]


def status() -> dict:
    return {"from": _state["from"], "sections": len(current()), "changed": _state["changed"], "problem": _state["problem"]}


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def use(text: str, origin: str) -> None:
    """Switch to this text. New sections are added before old ones go, so a search never finds nothing."""
    chunks = parse(text)
    vectors.add(chunks)
    _state.update(chunks=chunks, version=_digest(text), text=text, changed=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  **{"from": origin})
    vectors.keep_only(chunks)


def check(text: str) -> None:
    """Catch accidents such as an emptied Doc or lost headings."""
    chunks = parse(text)
    if len(text) > 300_000:
        raise BadBrochure("The Doc is too long (over 300,000 characters).")
    if len(chunks) < 5:
        raise BadBrochure(f"Only {len(chunks)} sections found. Use the Heading 1 style for chapters and Heading 2 for sections.")
    if len(chunks) < len(current()) / 2:
        raise BadBrochure(f"More than half of the sections are gone ({len(current())} before, {len(chunks)} now). "
                          "If this is intended, remove them in two steps.")


def fetch() -> str:
    doc = re.search(r"/d/([\w-]{20,})|^([\w-]{20,})$", settings.google_doc.strip())
    if not doc:
        raise BadBrochure("GOOGLE_DOC is not a Google Docs link.")
    url = f"https://docs.google.com/document/d/{doc[1] or doc[2]}/export?format=md"
    try:
        r = httpx.get(url, follow_redirects=True, timeout=15)
    except httpx.HTTPError as e:
        raise BadBrochure(f"Google Docs could not be reached ({type(e).__name__}).") from e
    if r.status_code == 200 and r.headers.get("content-type", "").startswith("text/") and "html" not in r.headers["content-type"]:
        return r.content.decode("utf-8-sig")
    if r.status_code in (200, 401, 403, 404):  # 200 with HTML is Google's sign-in page
        raise BadBrochure("The Doc cannot be opened. Share it as 'Anyone with the link' and 'Viewer'.")
    raise BadBrochure(f"Google Docs answered with error {r.status_code}.")


def sync() -> bool:
    """Look at the Doc once. True if a new version is now in use. Never raises."""
    if not settings.google_doc:
        return False
    with _lock:
        try:
            text = fetch()
            if _digest(text) != version():
                check(text)
                use(text, "Google Doc")
                _save(text)
                log.info("brochure updated: %d sections", len(current()))
                changed = True
            else:
                _state["from"], changed = "Google Doc", False
            _state["problem"] = None
            return changed
        except BadBrochure as e:
            problem = str(e)
        except Exception as e:  # noqa: BLE001  the chatbot must outlive any surprise in here
            log.exception("brochure sync failed")
            problem = f"Update failed ({type(e).__name__})."
        if problem != _state["problem"]:
            log.warning("keeping the last good brochure: %s", problem)
        _state["problem"] = problem
        return False


def start() -> None:
    """Load the newest good version, then keep watching the Doc."""
    use(built_in_text(), "built-in")
    if not settings.google_doc:
        return
    if not sync() and _state["from"] != "Google Doc" and (saved := _saved()):
        use(saved, "last good copy")
    threading.Thread(target=_watch, daemon=True, name="brochure").start()


def _watch() -> None:
    while not _stop.wait(settings.brochure_minutes * 60):
        sync()


_stop = threading.Event()


def _save(text: str) -> None:
    from app.db import pool
    with pool().connection() as conn:
        conn.execute("""INSERT INTO brochure_copy (id, content) VALUES (1, %s)
                        ON CONFLICT (id) DO UPDATE SET content = excluded.content, saved_at = now()""", (text,))


def _saved() -> str | None:
    from app.db import pool
    with pool().connection() as conn:
        row = conn.execute("SELECT content FROM brochure_copy WHERE id = 1").fetchone()
    return row["content"] if row else None
