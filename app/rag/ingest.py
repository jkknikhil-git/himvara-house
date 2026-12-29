"""Brochure -> one chunk per section -> embeddings and full-text index in Postgres.

Each "##" section answers one kind of question, so it is a natural chunk.
Splitting by token count would cut policies in half.
"""
import hashlib
from pathlib import Path

from app.config import ROOT
from app.db import pool
from app.rag.models import embed_passages

BROCHURE = ROOT / "data" / "brochure"


def parse(folder: Path = BROCHURE) -> list[dict]:
    chunks = []
    for path in sorted(folder.glob("*.md")):
        title, heading, body = "", None, []

        def flush():
            text = " ".join(body).strip()
            if heading and text:
                chunks.append({"source": path.stem, "heading": f"{title}: {heading}", "content": text})

        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("## "):
                flush()
                heading, body = line[3:].strip(), []
            elif line.startswith("# "):
                title = line[2:].strip()
            else:
                body.append(line.strip())
        flush()
    for c in chunks:
        digest = hashlib.sha256(f"{c['heading']}\n{c['content']}".encode()).hexdigest()[:16]
        c["id"] = f"{c['source']}-{digest}"
    return chunks


def ingest() -> tuple[int, int]:
    """Sync the index with the brochure. Only new or edited sections are embedded."""
    chunks = parse()
    ids = [c["id"] for c in chunks]
    with pool().connection() as conn:
        conn.execute("SELECT pg_advisory_xact_lock(7003)")
        known = {r["id"] for r in conn.execute("SELECT id FROM chunks").fetchall()}
        new = [c for c in chunks if c["id"] not in known]
        conn.execute("DELETE FROM chunks WHERE NOT (id = ANY(%s))", (ids,))
        if new:
            vectors = embed_passages([f"{c['heading']}. {c['content']}" for c in new])
            for c, v in zip(new, vectors):
                conn.execute(
                    """INSERT INTO chunks (id, source, heading, content, embedding)
                       VALUES (%s, %s, %s, %s, %s::vector)""",
                    (c["id"], c["source"], c["heading"], c["content"], str(v)))
    return len(chunks), len(new)
