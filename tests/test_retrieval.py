import httpx
import pytest

from app import agent
from app.config import settings
from app.db import pool
from app.rag import bm25, source, vectors
from app.rag.ingest import built_in_text, parse
from app.rag.retrieve import search

DOC = "https://docs.google.com/document/d/1abcdefghijklmnopqrstuvwxyz0123456789/edit?usp=sharing"


@pytest.fixture(autouse=True)
def fresh():
    source.use(built_in_text(), "built-in")
    source._state.update(problem=None)
    with pool().connection() as c:
        c.execute("TRUNCATE brochure_copy")
    yield
    source.use(built_in_text(), "built-in")


@pytest.fixture
def google(monkeypatch):
    """A pretend Google Doc. Call it with new text, or with a response to simulate trouble."""
    monkeypatch.setattr(settings, "google_doc", DOC)
    now = {}

    def set_to(content):
        now["r"] = content

    def get(url, **_):
        assert url.endswith("/document/d/1abcdefghijklmnopqrstuvwxyz0123456789/export?format=md")
        r = now["r"]
        if isinstance(r, Exception):
            raise r
        return r if isinstance(r, httpx.Response) else httpx.Response(
            200, content=r.encode(), headers={"content-type": "text/x-markdown; charset=utf-8"})
    monkeypatch.setattr(source.httpx, "get", get)
    return set_to


def edited(old, new):
    text = built_in_text()
    assert old in text
    return text.replace(old, new)


# --- search ------------------------------------------------------------------

def test_bm25_matches_word_forms_and_ignores_filler():
    assert bm25.query("dog", 1)[0]["heading"] == "Policies: Pets"          # the brochure says "dogs"
    assert bm25.query("can we do it for you", 5) == []


def test_both_indexes_share_ids():
    found = search("Can I bring my dog?", k=12)
    assert len({d["id"] for d in found}) == len(found)    # one entry per section, not one per index
    assert found[0]["heading"] == "Policies: Pets"


# --- the owner edits the Doc ---------------------------------------------------

def test_edit_reaches_both_searches_and_embeds_only_what_changed(google, monkeypatch):
    embedded = []
    real = vectors.embed_passages
    monkeypatch.setattr(vectors, "embed_passages", lambda t: embedded.extend(t) or real(t))
    google(edited("We cannot take cats or other animals", "Cats are welcome too. We cannot take parrots"))
    assert source.sync() is True
    assert len(embedded) == 1
    for hits in (vectors.query("are cats welcome", 1), bm25.query("cats", 1), search("can I bring my cat", k=1)):
        assert "Cats are welcome" in hits[0]["content"]
    assert len(vectors._collection().get(include=[])["ids"]) == len(source.current())     # the old text is gone
    assert source.status()["from"] == "Google Doc"
    assert source.sync() is False                                                          # nothing new


def test_saved_answers_are_dropped_after_an_edit(google):
    before = agent._cache_key("can I bring my dog?")
    google(edited("₹800 per dog", "₹900 per dog"))
    source.sync()
    assert agent._cache_key("can I bring my dog?") != before


@pytest.mark.parametrize("trouble,says", [
    ("", "Only 0 sections"),
    ("Everything in one paragraph, headings lost. " * 50, "Heading 1"),
    ("# Policies\n" + "".join(f"## Rule {i}\nText {i}.\n" for i in range(8)), "More than half"),
    (httpx.Response(200, text="<html>Sign in</html>", headers={"content-type": "text/html"}), "Anyone with the link"),
    (httpx.Response(404), "Anyone with the link"),
    (httpx.Response(503), "error 503"),
    (httpx.ConnectTimeout("slow"), "could not be reached"),
])
def test_trouble_keeps_the_last_good_version(google, trouble, says):
    google(edited("₹800 per dog", "₹900 per dog"))
    source.sync()
    google(trouble)
    assert source.sync() is False
    assert says in source.status()["problem"]
    assert "₹900 per dog" in search("can I bring my dog")[0]["content"]
    google(edited("₹800 per dog", "₹950 per dog"))                                        # and it recovers
    assert source.sync() and source.status()["problem"] is None


def test_restart_while_google_is_down_uses_the_saved_copy(google, monkeypatch):
    google(edited("₹800 per dog", "₹900 per dog"))
    source.sync()
    monkeypatch.setattr(source.threading.Thread, "start", lambda self: None)
    google(httpx.ConnectError("down"))
    source.start()                                                                         # a fresh server
    assert source.status()["from"] == "last good copy"
    assert "₹900 per dog" in search("can I bring my dog")[0]["content"]


def test_google_formatting_is_cleaned():
    text = """# **Policies** {#policies}

## Pets \\& children {#pets}

Dogs are **welcome** at ₹800\\. See [our page](https://x.example).
* Two dogs at most
* No cats\\!

### Fees
Paid at the desk\\.

![][image1]

## Quiet hours
From 10 pm\\.

[image1]: <data:image/png;base64,AAAA>
"""
    pets, quiet = parse(text)
    assert pets["heading"] == "Policies: Pets & children" and quiet["heading"] == "Policies: Quiet hours"
    assert pets["content"] == ("Dogs are welcome at ₹800. See our page. Two dogs at most. No cats! Fees: Paid at the desk.")
    assert quiet["content"] == "From 10 pm."


def test_long_sections_are_split_and_repeats_dropped():
    chunks = parse("# A\n## Long\n" + "".join(f"This is sentence number {i} of many. " for i in range(100)) + "\n## Same\nHi.\n## Same\nHi.")
    assert [c["heading"] for c in chunks] == ["A: Long"] * 3 + ["A: Same"]


def test_brochure_page_shows_the_current_text_safely(google):
    from fastapi.testclient import TestClient
    from app.main import app
    google(edited("Quiet hours are 10 pm to 7 am.", "Quiet hours are 9 pm. <script>alert(1)</script>"))
    source.sync()
    page = TestClient(app).get("/brochure").text
    assert "Quiet hours are 9 pm." in page and "<script>alert" not in page and "Orchard Room" in page
