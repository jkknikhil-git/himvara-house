import logging
import os
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from datetime import date
from typing import Annotated
from uuid import UUID

from fastapi import FastAPI, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StringConstraints

from app import agent, booking, brochure_page, db, llm
from app.config import ROOT, settings
from app.rag import source
from app.rag.retrieve import search

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("app")


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_pool()
    db.migrate()
    db.seed()
    source.start()
    search("warm up")
    app.state.groq = llm.groq_status()
    log.info("groq: %s", app.state.groq)
    log.info("ready: brochure %s", source.status())
    yield
    db.close_pool()


app = FastAPI(title="Himvara House assistant", lifespan=lifespan)

# The browser makes this up and keeps it; whoever holds it can confirm the holds made with it.
SessionId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9-]{20,64}$")]
Text = lambda n: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=n)]


class ChatIn(BaseModel):
    session_id: SessionId
    message: Text(500)


class HoldIn(BaseModel):
    session_id: SessionId
    room_type: Text(40)
    check_in: date
    check_out: date
    guests: int = Field(ge=1, le=60)


class ConfirmIn(BaseModel):
    session_id: SessionId
    name: Text(80)
    email: Annotated[str, StringConstraints(strip_whitespace=True, max_length=120,
                                            pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")]


@app.exception_handler(booking.BookingError)
async def booking_error(_: Request, e: booking.BookingError):
    status = {"not_found": 404, "sold_out": 409, "hold_expired": 410, "too_many_holds": 429, "busy": 503}
    return JSONResponse({"code": e.code, "message": e.message}, status.get(e.code, 422))


_hits: dict[tuple[str, int], deque] = defaultdict(deque)


def _limited(ip: str) -> bool:
    """Stops one visitor from spending the shared LLM quota. In memory: one instance."""
    now = time.time()
    if len(_hits) > 5000:
        _hits.clear()
    windows = ((60, settings.chat_per_minute), (86400, settings.chat_per_day_per_ip))
    for span, limit in windows:
        q = _hits[(ip, span)]
        while q and q[0] < now - span:
            q.popleft()
        if len(q) >= limit:
            return True
    for span, _ in windows:
        _hits[(ip, span)].append(now)
    return False


@app.post("/api/chat")
def chat(body: ChatIn, request: Request):
    ip = request.headers.get("x-forwarded-for", request.client.host if request.client else "?").split(",")[0].strip()
    if _limited(ip):
        return JSONResponse({"code": "slow_down", "message":
                             "That's a lot of messages. Please wait a minute, or use the date search on this page."}, 429)
    result = agent.answer(body.session_id, body.message)
    return {k: v for k, v in result.items() if k != "contexts"}  # contexts are for the evals


class SessionIn(BaseModel):
    session_id: SessionId


@app.post("/api/session")
def session(body: SessionIn):
    """POST, so the session id stays out of URLs and server logs."""
    return agent.restore(body.session_id)


@app.get("/api/availability")
def availability(check_in: date, check_out: date, guests: Annotated[int, Query(ge=1, le=60)] = 2):
    return booking.check_availability(check_in, check_out, guests)


@app.post("/api/holds", status_code=201)
def hold(body: HoldIn):
    return booking.create_hold(body.session_id, body.room_type, body.check_in, body.check_out, body.guests)


@app.post("/api/holds/{hold_id}/confirm")
def confirm(hold_id: UUID, body: ConfirmIn):
    return booking.confirm(hold_id, body.session_id, body.name, body.email)


@app.delete("/api/holds/{hold_id}", status_code=204)
def release(hold_id: UUID, session_id: Annotated[SessionId, Query()]):
    booking.release(hold_id, session_id)


@app.get("/api/grid")
def grid(days: Annotated[int, Query(ge=1, le=31)] = 14):
    return booking.grid(booking.hotel_today(), days)


@app.get("/brochure", response_class=HTMLResponse)
def brochure():
    return brochure_page.render(source.current())


@app.get("/healthz")
def healthz(request: Request):
    with db.pool().connection() as conn:
        conn.execute("SELECT 1")
    return {"ok": True, "commit": os.environ.get("RENDER_GIT_COMMIT", "local")[:7], 
            "groq": getattr(request.app.state, "groq", "not checked"), "brochure": source.status()}


app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")
