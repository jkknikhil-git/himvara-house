"""Small ONNX models that run on CPU. No API calls, no quota."""
from functools import lru_cache

from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder

from app.config import settings

EMBEDDER = "BAAI/bge-small-en-v1.5"
RERANKER = "Xenova/ms-marco-MiniLM-L-6-v2"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@lru_cache(1)
def _embedder() -> TextEmbedding:
    return TextEmbedding(EMBEDDER, cache_dir=settings.model_cache_dir or None, threads=1)


@lru_cache(1)
def _reranker() -> TextCrossEncoder:
    return TextCrossEncoder(RERANKER, cache_dir=settings.model_cache_dir or None, threads=1)


def embed_passages(texts: list[str]) -> list[list[float]]:
    return [v.tolist() for v in _embedder().embed(texts, batch_size=8)]


@lru_cache(2048)
def embed_query(text: str) -> tuple[float, ...]:
    return tuple(next(iter(_embedder().embed([QUERY_PREFIX + text]))).tolist())


# Used only by the evals, as the thing hybrid search is compared with.
def rerank(query: str, passages: list[str]) -> list[float]:
    return list(_reranker().rerank(query, passages))


def warm_up() -> None:
    embed_query("warm up")
