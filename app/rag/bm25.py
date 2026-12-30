"""BM25 keyword search over the brochure, in memory."""
import re
from functools import lru_cache

import snowballstemmer
from rank_bm25 import BM25Okapi

_stem = snowballstemmer.stemmer("english").stemWord
STOP = set("""a about an and any are as at be by can could did do does for from get have how i if in is it its me my of
on or our so that the there they this to us was we what when where which who will with would you your""".split())


def tokenise(text: str) -> list[str]:
    """Stemmed so "pet" matches "pets", without stop words so "can we" matches nothing.

    This matters: on evals/questions.yaml, fused hit@4 is 98% with it and 81% without.
    """
    tokens = [t for t in re.findall(r"[\w₹%.]+", text.lower().replace(",", "")) if len(t) > 1]
    return [_stem(t.strip(".")) for t in tokens if t.strip(".") not in STOP]


class Index:
    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenise(f"{c['heading']}. {c['content']}") for c in chunks])

    def query(self, text: str, k: int) -> list[dict]:
        scores = self.bm25.get_scores(tokenise(text))
        best = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [{**self.chunks[i], "bm25": float(scores[i])} for i in best if scores[i] > 0]


@lru_cache(2)
def _index(version: str) -> Index:
    from app.rag import source
    return Index(source.current())


def query(text: str, k: int) -> list[dict]:
    from app.rag import source
    return _index(source.version()).query(text, k)
