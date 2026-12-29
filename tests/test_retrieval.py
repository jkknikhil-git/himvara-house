from app.rag import bm25, vectors
from app.rag.ingest import ingest, parse
from app.rag.retrieve import search


def test_index_follows_the_brochure():
    chunks = parse()
    ingest()
    assert vectors.sync(chunks) == 0                      # nothing changed, nothing embedded
    edited = [{**chunks[0], "id": "edited", "content": "We now have a helipad."}, *chunks[1:]]
    assert vectors.sync(edited) == 1
    assert vectors.query("is there a helipad", 1)[0]["id"] == "edited"
    ids = set(vectors._collection().get(include=[])["ids"])
    assert chunks[0]["id"] not in ids and len(ids) == len(chunks)
    vectors.sync(chunks)


def test_bm25_matches_word_forms_and_ignores_filler():
    assert bm25.query("dog", 1)[0]["heading"] == "Policies: Pets"          # the brochure says "dogs"
    assert bm25.query("can we do it for you", 5) == []


def test_both_indexes_share_ids():
    ingest()
    found = search("Can I bring my dog?", k=12)
    assert len({d["id"] for d in found}) == len(found)    # one entry per section, not one per index
    assert found[0]["heading"] == "Policies: Pets"
