"""RAGAS scores on hand-checked question-and-answer pairs (evals/golden.yaml).

    python -m evals.ragas_eval check      which pairs still need a person to review them
    python -m evals.ragas_eval answer     ask the chatbot every question       (app environment)
    python -m evals.ragas_eval judge      score the answers with RAGAS         (requirements-eval.txt)

Both steps save after every item and carry on where they stopped, so a spent daily
quota costs nothing: run the same command again later. `--fresh` starts over and
`--limit N` tries a few first.

Faithfulness       is everything in the reply supported by the retrieved passages?
Answer relevancy   does the reply address the question?
Context precision  are the useful passages ranked first?
Context recall     do the passages contain everything in the checked answer?

The judge is a different model from the chatbot's, so it does not mark its own work.
Set JUDGE_BASE_URL, JUDGE_API_KEY and JUDGE_MODEL; with only GROQ_API_KEY, Groq is used.
"""
import argparse
import asyncio
import hashlib
import json
import os
import statistics
import sys
import uuid
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "evals" / "results"
ANSWERS, SCORES = RESULTS / "answers.json", RESULTS / "scores.json"
THRESHOLDS = {"faithfulness": 0.85, "answer_relevancy": 0.75, "context_precision": 0.75, "context_recall": 0.90}


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save(path: Path, data: dict) -> None:
    RESULTS.mkdir(exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def golden() -> list[dict]:
    return yaml.safe_load((ROOT / "evals" / "golden.yaml").read_text(encoding="utf-8"))


def check() -> int:
    text = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "data" / "brochure").glob("*.md"))
    headings = {line[3:].strip() for line in text.splitlines() if line.startswith("## ")}
    pairs = golden()
    wrong = [(p["q"], s) for p in pairs for s in p["source"] if s not in headings]
    todo = [p for p in pairs if not p["reviewed"]]
    for q, s in wrong:
        print(f"NO SUCH SECTION {s!r}: {q}")
    for p in todo:
        print(f"\nQ: {p['q']}\nA: {p['a']}\n   check against: {', '.join(p['source']) or 'nothing in the brochure'}")
    print(f"\n{len(pairs) - len(todo)} of {len(pairs)} pairs reviewed")
    return int(bool(wrong))


def collect(limit: int | None) -> int:
    from app import agent, db
    from app.rag import source
    db.migrate()
    db.seed()
    source.use(source.built_in_text(), "built-in")
    done = load(ANSWERS)
    for p in golden()[:limit]:
        if p["q"] in done:
            continue
        r = agent.answer(f"ragas-{uuid.uuid4()}", p["q"])
        if r["degraded"]:
            print(f"No LLM available. {len(done)} answers saved; run this again later.")
            break
        done[p["q"]] = {"response": r["reply"], "contexts": r["contexts"]}
        save(ANSWERS, done)
        print(f"Q: {p['q']}\nA: {r['reply']}\n")
    with db.pool().connection() as conn:
        conn.execute("DELETE FROM chat_messages WHERE session_id LIKE 'ragas-%'")
    db.close_pool()
    return 0


def _metrics() -> dict:
    os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")  # no usage tracking
    from dotenv import load_dotenv
    from fastembed import TextEmbedding
    from openai import AsyncOpenAI
    from ragas.embeddings.base import BaseRagasEmbedding
    from ragas.llms import llm_factory
    from ragas.metrics.collections import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness

    load_dotenv(ROOT / ".env")
    env = os.environ.get
    key = env("JUDGE_API_KEY") or env("GROQ_API_KEY")
    if not key:
        sys.exit("No judge. Set GROQ_API_KEY, or JUDGE_BASE_URL, JUDGE_API_KEY and JUDGE_MODEL.")
    client = AsyncOpenAI(base_url=env("JUDGE_BASE_URL") or "https://api.groq.com/openai/v1", api_key=key,
                         max_retries=5, timeout=60)
    llm = llm_factory(env("JUDGE_MODEL") or "openai/gpt-oss-120b", client=client, temperature=0, max_tokens=2048)

    class BGE(BaseRagasEmbedding):
        """The same local embedding model the chatbot uses, so this part is free."""
        model = TextEmbedding("BAAI/bge-small-en-v1.5", cache_dir=env("MODEL_CACHE_DIR") or None)

        def embed_text(self, text, **_):
            return next(iter(self.model.embed([text]))).tolist()

        async def aembed_text(self, text, **_):
            return self.embed_text(text)

    return {
        "faithfulness": lambda q, a, ref, ctx, m=Faithfulness(llm=llm): m.ascore(
            user_input=q, response=a, retrieved_contexts=ctx),
        # One generated question instead of three: a third of the calls, slightly noisier.
        "answer_relevancy": lambda q, a, ref, ctx, m=AnswerRelevancy(llm=llm, embeddings=BGE(), strictness=1): m.ascore(
            user_input=q, response=a),
        "context_precision": lambda q, a, ref, ctx, m=ContextPrecision(llm=llm): m.ascore(
            user_input=q, reference=ref, retrieved_contexts=ctx),
        "context_recall": lambda q, a, ref, ctx, m=ContextRecall(llm=llm): m.ascore(
            user_input=q, retrieved_contexts=ctx, reference=ref),
    }


async def judge(limit: int | None) -> int:
    answers, scores = load(ANSWERS), load(SCORES)
    metrics = _metrics()
    pairs = [p for p in golden()[:limit] if p["q"] in answers]
    if not pairs:
        sys.exit("No answers yet. Run `python -m evals.ragas_eval answer` first.")
    # Nothing in the brochure to compare with, so RAGAS does not apply: it just has to admit it.
    unknown = [p for p in pairs if not p["source"]]
    honest = [p for p in unknown if any(w in answers[p["q"]]["response"].lower()
                                        for w in ("don't", "do not", "not ", "no ", "front desk"))]
    pairs = [p for p in pairs if p["source"]]
    keys, failures = {}, 0
    for p in pairs:
        a = answers[p["q"]]
        # Tied to the content, so an edited answer is never given an old score.
        key = keys[p["q"]] = hashlib.sha256(json.dumps([p["q"], p["a"], a]).encode()).hexdigest()[:16]
        row = scores.setdefault(key, {"q": p["q"]})
        for name, run in metrics.items():
            if name in row or failures >= 3:
                continue
            try:
                value = float((await run(p["q"], a["response"], p["a"], a["contexts"])).value)
                if value != value:
                    raise ValueError("score is NaN")
                row[name], failures = round(value, 3), 0
                save(SCORES, scores)
            except Exception as e:  # noqa: BLE001  any judge failure means "not scored", never zero
                failures += 1
                print(f"not scored: {name} for {p['q']!r}: {str(e)[:160]}")
    if failures >= 3:
        print("The judge keeps failing, probably its quota. Scores so far are saved; run this again later.")

    print(f"\n{'':<20}{'mean':>6}{'lowest':>8}{'target':>8}{'scored':>9}")
    ok = True
    for name, target in THRESHOLDS.items():
        got = [scores[keys[p["q"]]][name] for p in pairs if name in scores[keys[p["q"]]]]
        ok &= len(got) == len(pairs) and statistics.mean(got) >= target
        mean, low = (f"{statistics.mean(got):.2f}", f"{min(got):.2f}") if got else ("-", "-")
        print(f"{name:<20}{mean:>6}{low:>8}{target:>8.2f}{len(got):>5}/{len(pairs)}")
    if unknown:
        print(f"{'admits not knowing':<20}{len(honest)}/{len(unknown)}")
        ok &= len(honest) == len(unknown)
    weak = sorted(((v, k, p["q"]) for p in pairs for k, v in scores[keys[p["q"]]].items() if k in THRESHOLDS and v < 0.7))
    if weak:
        print("\nLook at these first:")
        for v, k, q in weak[:8]:
            print(f"  {v:.2f} {k}: {q}")
    if n := sum(not p["reviewed"] for p in golden()):
        print(f"\nNote: {n} reference answers have not been reviewed by a person yet.")
    return int(not ok)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["check", "answer", "judge"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()
    if args.fresh and args.step != "check":
        (ANSWERS if args.step == "answer" else SCORES).unlink(missing_ok=True)
    if args.step == "check":
        return check()
    return collect(args.limit) if args.step == "answer" else asyncio.run(judge(args.limit))


if __name__ == "__main__":
    raise SystemExit(main())
