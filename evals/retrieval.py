"""Does each retrieval stage earn its place? No LLM and no database, so it costs nothing to run.

    python -m evals.retrieval [--set heldout] [--min-hit4 0.9]

`questions` was used while tuning. `heldout` was written afterwards and never tuned on.
--min-hit4 gives a non-zero exit below the bar, for CI.
"""
import argparse
import statistics
import time

import yaml

from app.config import ROOT
from app.rag import models
from app.rag import source
from app.rag.retrieve import search


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-hit4", type=float, default=0.0)
    ap.add_argument("--set", default="questions", choices=["questions", "heldout"])
    ap.add_argument("-v", action="store_true", help="list misses")
    args = ap.parse_args()
    source.use(source.built_in_text(), "built-in")
    models.warm_up()
    models.rerank("warm up", ["warm up"])
    cases = yaml.safe_load((ROOT / "evals" / f"{args.set}.yaml").read_text(encoding="utf-8"))
    print(f"{len(cases)} questions\n{'mode':<10}{'hit@1':>7}{'hit@2':>7}{'hit@3':>7}{'hit@4':>7}{'MRR':>7}{'ms (median)':>13}")
    hit4 = 0.0
    for mode in ("bm25", "vector", "hybrid", "rerank"):
        ranks, ms, misses = [], [], []
        for c in cases:
            models.embed_query.cache_clear()
            t = time.perf_counter()
            got = [d["heading"].split(": ", 1)[1] for d in search(c["q"], k=10, mode=mode)]
            ms.append((time.perf_counter() - t) * 1000)
            rank = got.index(c["want"]) + 1 if c["want"] in got else 99
            ranks.append(rank)
            if rank > 4:
                misses.append(f"    {c['q']!r} wanted {c['want']!r}, got {got[:3]}")
        at = lambda k: sum(r <= k for r in ranks) / len(ranks)
        if mode == "hybrid":  # what the app uses
            hit4 = at(4)
        mrr = sum(1 / r for r in ranks if r < 99) / len(ranks)
        print(f"{mode:<10}{at(1):>7.0%}{at(2):>7.0%}{at(3):>7.0%}{at(4):>7.0%}{mrr:>7.2f}{statistics.median(ms):>13.0f}")
        if args.v and misses:
            print("\n".join(misses))
    return int(hit4 < args.min_hit4)


if __name__ == "__main__":
    raise SystemExit(main())
