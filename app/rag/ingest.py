"""Brochure -> one chunk per section -> vectors in Chroma. BM25 is built in memory from the same chunks.

    python -m app.rag.ingest      build the index (the Dockerfile does this)

Each "##" section answers one kind of question, so it is a natural chunk.
Splitting by token count would cut policies in half.
"""
import hashlib
from pathlib import Path

from app.config import ROOT
from app.rag import vectors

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
    """Sync the Chroma index. Ids are content hashes, so only new or edited sections are embedded."""
    chunks = parse()
    return len(chunks), vectors.sync(chunks)


if __name__ == "__main__":
    print("%d sections, %d embedded" % ingest())
