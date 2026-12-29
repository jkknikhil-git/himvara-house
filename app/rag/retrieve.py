"""Hybrid retrieval: vector + keyword search, rank fusion, optional rerank."""
import re

from app.db import pool
from app.rag.models import embed_query, rerank

RRF_K = 60


def _vector(conn, query: str, k: int) -> list[dict]:
    return conn.execute(
        """SELECT id, source, heading, content, 1 - (embedding <=> %(v)s::vector) AS similarity
           FROM chunks ORDER BY embedding <=> %(v)s::vector LIMIT %(k)s""",
        {"v": str(list(embed_query(query))), "k": k}).fetchall()


def _keyword(conn, query: str, k: int) -> list[dict]:
    # OR the words together: a guest's sentence rarely matches a passage word for word.
    words = re.findall(r"[a-z0-9]+", query.lower())
    if not words:
        return []
    return conn.execute(
        """SELECT id, source, heading, content, ts_rank_cd(tsv, q, 1) AS score
           FROM chunks, to_tsquery('english', %s) q
           WHERE tsv @@ q ORDER BY score DESC, id LIMIT %s""",
        (" | ".join(words), k)).fetchall()


def fuse(result_sets: list[tuple[float, list[dict]]]) -> list[dict]:
    """Weighted reciprocal rank fusion: rewards passages that several searches agree on."""
    score, doc = {}, {}
    for weight, results in result_sets:
        for rank, d in enumerate(results, 1):
            score[d["id"]] = score.get(d["id"], 0) + weight / (RRF_K + rank)
            doc.setdefault(d["id"], d)
    return [doc[i] for i in sorted(score, key=score.get, reverse=True)]


def search(queries: str | list[str], k: int = 4, mode: str = "hybrid", candidates: int = 12) -> list[dict]:
    """`queries` is the question, plus any rephrasings written by the LLM.

    mode: "vector", "keyword", "hybrid" or "rerank" (hybrid, reordered by the cross-encoder).

    Hybrid is the default because evals/retrieval.py shows it finds the right passage
    in the top 4 as often as reranking does, at a fraction of the CPU. Keyword search
    gets half a vote because on its own it is far less accurate.
    """
    queries = [queries] if isinstance(queries, str) else list(dict.fromkeys(q for q in queries if q.strip()))
    if not queries:
        return []
    with pool().connection() as conn:
        sets = []
        for q in queries:
            if mode != "keyword":
                sets.append((1.0, _vector(conn, q, candidates)))
            if mode != "vector":
                sets.append((0.5, _keyword(conn, q, candidates)))
    merged = fuse(sets)[:candidates]
    if mode == "rerank" and merged:
        for d, s in zip(merged, rerank(queries[0], [f"{d['heading']}. {d['content']}" for d in merged])):
            d["rerank_score"] = float(s)
        merged.sort(key=lambda d: d["rerank_score"], reverse=True)
    return merged[:k]
