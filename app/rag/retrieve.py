"""Hybrid retrieval: BGE vectors in Chroma + BM25, merged with reciprocal rank fusion."""
from app.rag import bm25, vectors
from app.rag.models import rerank

RRF_K = 60


def fuse(result_sets: list[list[dict]]) -> list[dict]:
    """score(d) = sum of 1 / (60 + rank). Rewards passages that both searches agree on."""
    score, doc = {}, {}
    for results in result_sets:
        for rank, d in enumerate(results, 1):
            score[d["id"]] = score.get(d["id"], 0) + 1 / (RRF_K + rank)
            doc.setdefault(d["id"], d)
    return [doc[i] for i in sorted(score, key=score.get, reverse=True)]


def search(queries: str | list[str], k: int = 4, mode: str = "hybrid", candidates: int = 12) -> list[dict]:
    """`queries` is the question, plus any rephrasings written by the LLM.

    mode: "vector", "bm25", "hybrid" or "rerank" (hybrid, reordered by the cross-encoder).

    Hybrid is the default because evals/retrieval.py shows it finds the right passage in
    the top 4 at least as often as reranking does, at a fraction of the CPU.
    """
    queries = [queries] if isinstance(queries, str) else list(dict.fromkeys(q for q in queries if q.strip()))
    if not queries:
        return []
    sets = []
    for q in queries:
        if mode != "bm25":
            sets.append(vectors.query(q, candidates))
        if mode != "vector":
            sets.append(bm25.query(q, candidates))
    merged = fuse(sets)[:candidates]
    if mode == "rerank" and merged:
        for d, s in zip(merged, rerank(queries[0], [f"{d['heading']}. {d['content']}" for d in merged])):
            d["rerank_score"] = float(s)
        merged.sort(key=lambda d: d["rerank_score"], reverse=True)
    return merged[:k]
