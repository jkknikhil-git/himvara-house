"""Brochure text -> one chunk per section.

    python -m app.rag.ingest      build the search index from data/brochure (the Dockerfile does this)

"# " starts a chapter and "## " a section. Each section answers one kind of question, so it
is a natural chunk; cutting by length would split policies in half.
"""
import hashlib
import re
from pathlib import Path

from app.config import ROOT

BROCHURE = ROOT / "data" / "brochure"
ORDER = ["rooms", "dining", "facilities", "location", "policies"]
MAX_WORDS = 300  # the embedding model reads about 512 tokens; longer sections are split


def built_in_text(folder: Path = BROCHURE) -> str:
    return "\n\n".join((folder / f"{name}.md").read_text(encoding="utf-8") for name in ORDER)


def _clean(line: str) -> str:
    """Undo what Google's Markdown export adds: escapes, bold marks, links, anchors, bullets."""
    line = re.sub(r"!\[[^\]]*\](\([^)]*\)|\[[^\]]*\])", "", line)
    line = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", line)
    line = re.sub(r"\s*\{#[^}]*\}\s*$", "", line)
    line = re.sub(r"(?<!\\)(\*\*|__|\*)(?=\S)(.+?)(?<=\S)(?<!\\)\1", r"\2", line)
    bullet = re.match(r"\s*(?:[*+-]|\d+\.)\s+(.*)", line)
    if bullet:
        line = bullet[1].rstrip()
        line += "" if not line or line[-1] in ".!?:;," else "."
    return re.sub(r"\\([\\`*_{}\[\]()#+\-.!~>|&$<=])", r"\1", line).strip()


def _pieces(text: str) -> list[str]:
    if len(text.split()) <= MAX_WORDS:
        return [text]
    out, words = [""], 0
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        n = len(sentence.split())
        if words and words + n > MAX_WORDS:
            out.append("")
            words = 0
        out[-1] = f"{out[-1]} {sentence}".strip()
        words += n
    return out


def parse(text: str | None = None) -> list[dict]:
    chunks: dict[str, dict] = {}
    title, heading, body = "", None, []

    def flush():
        content = " ".join(b for b in body if b).strip()
        if not content or not (title or heading):
            return
        name = f"{title}: {heading or 'About'}" if title else heading
        source = re.sub(r"[^a-z0-9]+", "-", (title or "brochure").lower()).strip("-") or "brochure"
        for piece in _pieces(content):
            digest = hashlib.sha256(f"{name}\n{piece}".encode()).hexdigest()[:16]
            c = {"id": f"{source}-{digest}", "source": source, "heading": name, "content": piece}
            chunks[c["id"]] = c

    for line in (built_in_text() if text is None else text).splitlines():
        if re.match(r"\[[^\]]+\]:\s", line):  # image data at the end of an export
            continue
        mark = re.match(r"(#{1,6})\s+(.*)", line)
        if not mark:
            body.append(_clean(line))
            continue
        words = _clean(mark[2])
        if not words:
            continue
        if len(mark[1]) == 1:
            flush()
            title, heading, body = words, None, []
        elif len(mark[1]) == 2:
            flush()
            heading, body = words, []
        else:
            body.append(words.rstrip(":") + ":")
    flush()
    return list(chunks.values())


if __name__ == "__main__":
    from app.rag import source
    source.use(built_in_text(), "built-in")
    print(f"{len(source.current())} sections indexed")
