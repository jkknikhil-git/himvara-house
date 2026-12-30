"""Vector search in an embedded Chroma database (a local folder, no server)."""
from functools import lru_cache

import chromadb

from app.config import settings
from app.rag.models import EMBEDDER, embed_passages, embed_query


@lru_cache(1)
def _collection():
    client = chromadb.PersistentClient(settings.chroma_dir, chromadb.Settings(anonymized_telemetry=False))
    # We pass our own vectors, so Chroma must not load an embedding model of its own.
    return client.get_or_create_collection(
        "brochure", embedding_function=None,
        metadata={"embedder": EMBEDDER}, configuration={"hnsw": {"space": "cosine"}})


def add(chunks: list[dict]) -> int:
    """Index sections that are not there yet. Returns how many had to be embedded."""
    known = set(_collection().get(include=[])["ids"])
    new = [c for c in chunks if c["id"] not in known]
    if new:
        _collection().upsert(
            ids=[c["id"] for c in new],
            embeddings=embed_passages([f"{c['heading']}. {c['content']}" for c in new]),
            documents=[c["content"] for c in new],
            metadatas=[{"source": c["source"], "heading": c["heading"]} for c in new])
    return len(new)


def keep_only(chunks: list[dict]) -> None:
    gone = set(_collection().get(include=[])["ids"]) - {c["id"] for c in chunks}
    if gone:
        _collection().delete(ids=list(gone))


def query(text: str, k: int) -> list[dict]:
    r = _collection().query(query_embeddings=[list(embed_query(text))], n_results=k,
                            include=["documents", "metadatas", "distances"])
    return [{"id": i, "content": doc, **meta, "similarity": 1 - dist}
            for i, doc, meta, dist in zip(r["ids"][0], r["documents"][0], r["metadatas"][0], r["distances"][0])]
