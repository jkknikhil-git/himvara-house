# Himvara House: a hotel website with a booking assistant

**Live demo:** https://himvara-house.onrender.com (free hosting: the first load after a quiet spell takes about a minute)  
**Hotel brochure:** https://himvara-house.onrender.com/himvara-house-brochure.pdf

A chatbot inside a hotel website that can:

1. **Answer property questions** from the hotel's brochure, with its sources.
2. **Check availability** against a live database.
3. **Hold and book rooms**, safely, even when many guests want the last one.

It understands and replies in English and Hinglish.

The hotel is fictional. No real bookings or payments are taken.

## How it works

```
Website + chat widget
        │
     FastAPI ── rate limit
        │
   chat turn ── hybrid search runs first (local, free) ──► passages go in with the question
        │
   one LLM call ──► answer, or a tool call:
        ├─ search_property_info   the same search again, using the LLM's rephrasings
        ├─ check_availability     SQL, read-only
        └─ create_hold            SQL transaction, 10-minute hold
        │
   checks: invented prices? invented bookings?
        │
   reply + cards drawn from database results
        │
   guest presses Confirm ──► booking   (never passes through the LLM)
```

**Postgres** holds rooms, reservations and chat history. **Chroma** holds the brochure vectors as a local folder,
built into the Docker image so a restart on free hosting has nothing to rebuild. BM25 runs in memory.

## Design decisions

### The LLM understands and explains. The database decides.

Dates, room counts and prices are never in the prompt or the brochure. The LLM can ask for a hold, but there is
no tool to confirm a booking, change a price or cancel. If a guest talks it into something, the worst outcome is
an unwanted 10-minute hold. Names and emails go straight from the booking card to the database, so the LLM
provider never sees them.

### Two guests, one room

| Problem | What handles it |
|---|---|
| Overlapping stays in one room | A Postgres **exclusion constraint** on (room, dates). It holds even if the app code has a bug. |
| Many guests at the same instant | `FOR UPDATE SKIP LOCKED` hands each one a different free room instead of making them queue. |
| A locked room mistaken for a sold-out one | If every free room is locked, the request waits and looks again before saying "sold out". |
| Guest wanders off | Holds expire after 10 minutes. They count as free at once and are cleaned up by the next hold, so there is no background job. |
| Double click or retry | A per-guest lock and the hold id make both hold and confirm safe to repeat. |
| Page refreshed mid-booking | The chat, the hold with its countdown and any booking are restored from the database. |
| Back-to-back stays | Stays are `[check-in, check-out)`, so one guest can arrive the day another leaves. |
| One visitor holding the whole hotel | Three open holds per guest at most. |

### Low load without losing accuracy

| Choice | Effect |
|---|---|
| Search locally before calling the LLM | Most property questions need 1 LLM call, not 2 |
| The LLM writes query rephrasings as a tool argument | Query expansion without a separate model call |
| Hold and plain availability replies are written from the database | 1 call each, not 2. If the guest also asked something else, the LLM writes the reply. |
| Exact-match cache for opening questions | Repeat questions cost 0 calls. Not a semantic cache: "pets in the cottage" and "pets in the loft" look alike but have opposite answers. |
| Hedged requests | If a model is silent for 4 seconds, the next one is asked too and the first answer wins |
| No LLM available | The two best brochure passages are shown, and the date search and booking still work |

### Retrieval: measured, not assumed

BGE-small embeddings in Chroma, plus BM25, merged with reciprocal rank fusion.

| Mode | Tuning set (48) hit@1 | hit@4 | Second set (30) hit@1 | hit@4 | Median time |
|---|---|---|---|---|---|
| BM25 | 44% | 75% | 63% | 73% | 1 ms |
| Vector | 77% | 92% | 87% | 100% | 12 ms |
| **Hybrid (used)** | 73% | **98%** | 87% | **100%** | 12 ms |
| Hybrid + reranker | 85% | 92% | 93% | 97% | 290 ms |

The LLM reads the top 4 passages, so hit@4 is what counts. BM25 tokens are stemmed and stop words dropped: without
that, hybrid hit@4 falls to 81% and 90%. A cross-encoder reranker is better at picking the single best passage, but it did not improve hit@4, and it needs
over 20 times the CPU and 100 MB of memory. With no LLM available, showing hybrid's top two passages is as accurate
as showing the reranker's best one (85% and 93%), so the reranker stays in the evals and out of the app.

The second set, `heldout`, was written after the first round of tuning. Both sets are small and written by the same author
as the brochure, so read them as a regression check, not a benchmark.

At 35 sections the whole brochure would fit in a prompt. Retrieval is here because a real hotel group would have
far more text, and because it keeps each request to about 2,000 tokens.

## Run it locally

Needs Python 3.11 or 3.12. No Docker or Postgres install.

```bash
python -m venv .venv
.venv\Scripts\activate             # macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env               # add OPENROUTER_API_KEY

python scripts/dev_db.py           # leave running; copy the DATABASE_URL it prints into .env
uvicorn app.main:app --port 8010   # in a second terminal, then open http://localhost:8010
```

The first start downloads a small embedding model. Tables, rooms and the brochure index are created automatically.

## Let the owner edit the brochure in Google Docs

1. Make a Google Doc with **Heading 1** for chapters and **Heading 2** for sections.
   `python scripts/build_brochure.py --word` makes a Word file of the current text to upload as a start.
2. Share it as **Anyone with the link: Viewer**, and give the owner edit access. No Google key is needed.
3. Set `GOOGLE_DOC` to its link.

The chatbot and the `/brochure` page follow the Doc within about 3 minutes while the site is awake, or at the next
start. Only edited sections are embedded again. An emptied Doc, lost headings, a sharing mistake or a Google outage
keeps the last good version, which is saved in Postgres; `/healthz` says what is wrong. Room prices and availability
are not in the Doc: they stay in the database, so a typo cannot change what a guest pays.

## Tests

```bash
pytest                                  # real Postgres, scripted LLM
python -m evals.retrieval -v            # retrieval accuracy, no LLM
python -m evals.live                    # 8 conversations with the real LLM, about 12 requests
```

The race tests start up to 50 threads against a real database. The agent tests script an LLM that misbehaves:
invented prices, claimed bookings, bad dates, endless tool calls, going offline mid-answer.

### Answer quality with RAGAS

`evals/golden.yaml` has 24 question-and-answer pairs written from the brochure, each with a `reviewed` flag for a
person to set after checking it. RAGAS scores faithfulness, answer relevancy, context precision and context recall.

```bash
python -m evals.ragas_eval check        # pairs still waiting for review
python -m evals.ragas_eval answer       # ask the chatbot, in the app's environment

python -m venv .venv-eval               # RAGAS gets its own environment
.venv-eval\Scripts\pip install -r requirements-eval.txt
.venv-eval\Scripts\python -m evals.ragas_eval judge      # needs GROQ_API_KEY
```

The judge is a different model from the chatbot's. Progress is saved after every score, so a spent quota only means
running the command again later, and a failed score is reported as missing, never counted as zero. It runs on
demand because it makes several LLM calls per question; the retrieval check above runs free on every push.

## Deploy

The app is one Docker container plus a Postgres database.

1. Create a free database at [Neon](https://neon.tech) and copy its connection string.
2. On [Render](https://render.com), choose New > Blueprint and select this repository. It reads `render.yaml`.
3. Enter `DATABASE_URL` and `OPENROUTER_API_KEY` when asked. `GROQ_API_KEY` is optional but makes
   replies faster: Groq is tried first, with OpenRouter's free models behind it. `/healthz` shows whether Groq is usable.

A free Render service sleeps when idle, so the first visit after a while takes about a minute.

## Limits and next steps

- **Free LLM quota.** The OpenRouter free tier allows 50 requests a day and its speed varies a lot. In the last
  full run of `evals.live`, 7 of 8 conversations passed; in the eighth every free model was down or too slow, and
  the guest got the fallback message. Adding a second provider or a paid model changes only environment variables.
- **One room per hold.** Groups needing three or more rooms are sent to the front desk.
- **Rate limits are kept in memory**, which is right for one instance. Several would need them in Postgres or Redis.
- **Not built:** payments, confirmation emails, staff login, cancelling a confirmed booking online.

## Layout

```
app/booking.py       availability, holds, confirmation
app/schema.sql       tables and the no_double_booking constraint
app/agent.py         chat turn, tools, reply checks, fallback
app/llm.py           model fallback and hedging
app/rag/             brochure parsing, Google Doc sync, Chroma, BM25, rank fusion
app/prompts/v1.yaml  the system prompt
data/                brochure text and room inventory; scripts/build_brochure.py makes the PDF
evals/               retrieval, RAGAS and live conversation checks
web/                 the website, no build step
```
