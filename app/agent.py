"""The chat turn: free local retrieval first, then as few LLM calls as possible."""
import json
import logging
import re
import time
from collections import OrderedDict
from datetime import date, datetime, timedelta

import yaml
from psycopg.types.json import Jsonb
from pydantic import BaseModel, Field, ValidationError

from app import booking, hinglish, llm
from app.config import HOTEL_TZ, ROOT, settings
from app.db import pool
from app.rag import source
from app.rag.retrieve import search

log = logging.getLogger("agent")
PROMPT = yaml.safe_load((ROOT / "app" / "prompts" / "v1.yaml").read_text(encoding="utf-8"))["system"]
HISTORY = 8          # past messages sent to the LLM
CONFIDENT = 0.54     # similarity above which passages can be shown without an LLM


class SearchArgs(BaseModel):
    query: str = Field(description="The guest's question as a clear, complete sentence")
    rephrasings: list[str] = Field(default=[], max_length=3,
                                   description="Up to 3 broader or differently worded versions")


class AvailabilityArgs(BaseModel):
    check_in: date = Field(description="YYYY-MM-DD")
    check_out: date = Field(description="YYYY-MM-DD, the morning the guest leaves")
    guests: int = Field(ge=1, le=60)


class CheckArgs(AvailabilityArgs):
    room_type: str | None = Field(default=None, description="Slug, only if the guest asked about one room type")
    also_asked: str = Field(default="unknown", description=(
        "Copy anything else the guest asked in this message, such as pets, food or directions. "
        "Empty string if they only asked about free rooms or prices."))


class HoldArgs(AvailabilityArgs):
    room_type: str = Field(description="Slug from ROOM TYPES, for example ridge")


def _tool(name: str, description: str, args: type[BaseModel]) -> dict:
    schema = args.model_json_schema()
    schema.pop("title", None)
    for field in schema["properties"].values():
        field.pop("title", None)  # repeats the name, costs tokens
    return {"type": "function", "function": {"name": name, "description": description, "parameters": schema}}


TOOLS = [
    _tool("search_property_info", "Search the hotel brochure: rooms, policies, food, location, facilities.", SearchArgs),
    _tool("check_availability", "Live rooms left and total price for a stay. Read-only.", CheckArgs),
    _tool("create_hold", "Hold one room for a few minutes. Only after the guest has chosen a room and dates.", HoldArgs),
]


class Turn:
    """What one reply was built from. The website draws its cards from this, never from LLM text."""

    def __init__(self):
        self.passages: list[dict] = []
        self.availability: dict | None = None
        self.hold: dict | None = None
        self.tools: list[str] = []
        self.evidence: list[str] = []
        self.llm_calls = 0
        self.models: list[str] = []
        self.hinglish = False
        self.room_facts = ""                 # availability in words, always written from the database
        self.ready_reply: str | None = None  # set when the database alone can answer

    def add_passages(self, found: list[dict]) -> str:
        lines = []
        for d in found:
            known = next((i for i, p in enumerate(self.passages, 1) if p["id"] == d["id"]), None)
            if not known:
                self.passages.append(d)
                known = len(self.passages)
            lines.append(f"[{known}] {d['heading']}. {d['content']}")
        text = "\n".join(lines) or "Nothing found."
        self.evidence.append(text)
        return text


# A second question joined on: "..., and can we bring our dog?" Backs up the model's own answer in `also_asked`.
SECOND_QUESTION = re.compile(r"\?.*\w.*\?|\baur\b.*\b(kya|kitna|kaise|kahan|sakte|milega|hai)\b|\b(and|also|plus|but)\b[^.?!]*\b(can|could|is|are|do|does|what|which|how|where|when|"
                             r"will|would|should|need|want|tell|bring|allow\w*)\b", re.I | re.S)


# "This weekend" has one meaning, unless the guest gives a length or another day.
THIS_WEEKEND = re.compile(r"^(?!.*\b(\d+|one|two|three|a) ?nights?\b)(?!.*\b(mon|sat|sun)(day)?\b).*\b(this|is|the|coming) weekend\b",
                          re.I | re.S)


def _weekend() -> tuple[date, date]:
    """Friday to Sunday; on a Saturday, what is left of it. On a Sunday, the next one."""
    today = booking.hotel_today()
    start = today if today.weekday() == 5 else today + timedelta(days=(4 - today.weekday()) % 7)
    return start, start + timedelta(days=(6 - start.weekday()))


def run_tool(name: str, raw: str, session_id: str, turn: Turn, message: str) -> str:
    """Errors go back to the LLM as data, so it can explain or correct them."""
    turn.tools.append(name)
    try:
        if name == "search_property_info":
            a = SearchArgs.model_validate_json(raw)
            return turn.add_passages(search([a.query, *a.rephrasings]))
        if name == "check_availability":
            a = CheckArgs.model_validate_json(raw)
            friday, sunday = _weekend()
            if THIS_WEEKEND.search(message) and friday <= a.check_in <= sunday:
                a.check_in, a.check_out = friday, sunday
            turn.availability = booking.check_availability(a.check_in, a.check_out, a.guests)
            turn.room_facts = (hinglish.availability(turn.availability, a.room_type, _nice) if turn.hinglish
                               else _availability_reply(turn.availability, a.room_type))
            if a.also_asked.strip() or SECOND_QUESTION.search(message):
                result = {**turn.availability, "already_told_guest": turn.room_facts, "your_task": (
                    "The guest has been told the sentence above. Now answer only the other things they asked, in one "
                    "or two sentences. Do not list rooms, prices or dates again."
                    + (" Write in Hinglish." if turn.hinglish else ""))}
            else:
                turn.ready_reply = turn.room_facts
                result = turn.availability
        elif name == "create_hold":
            a = HoldArgs.model_validate_json(raw)
            turn.hold = booking.create_hold(session_id, a.room_type, a.check_in, a.check_out, a.guests)
            result = {k: v for k, v in turn.hold.items() if k not in ("id", "reference", "expires_at")}
            result["held_for_minutes"] = settings.hold_minutes
            turn.ready_reply = (
                hinglish.hold(turn.hold, settings.hold_minutes, _nice(turn.hold["check_in"]), _nice(turn.hold["check_out"]))
                if turn.hinglish else _hold_reply(turn.hold))
        else:
            return json.dumps({"error": f"There is no tool called {name}."})
    except booking.BookingError as e:
        result = {"error": e.message, "code": e.code}
    except ValidationError as e:
        result = {"error": "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors())}
    text = json.dumps(result, ensure_ascii=False)
    turn.evidence.append(text)
    return text


def _amounts(text: str) -> set[int]:
    """Rupee amounts only. A bare 1 in "rooms_left": 1 must not make "₹1" look legitimate."""
    found = re.findall(r"(?:₹|\brs\.?|\binr|_inr\":)\s*([\d,]+)|([\d,]+)\s*(?:rupees|inr\b)", text, re.I)
    return {int(d) for pair in found if (d := "".join(pair).replace(",", ""))}


CLAIM = re.compile(r"\b(i've|i have|we've|we have|is now|successfully|has been|now)\b[^.?!]{0,40}"
                   r"\b(held|on hold|holding|booked|reserved|confirmed)\b"
                   r"|\b(hold|book|reserve|confirm) (ho|kar) (gaya|gayi|di|diya|chuka|chuki)\b", re.I)


def problem_with(reply: str, turn: Turn, trusted: str, has_reservation: bool) -> str | None:
    """Cheap checks without an LLM: invented prices and invented holds."""
    invented = _amounts(reply) - _amounts(" ".join(turn.evidence) + " " + trusted)
    if invented:
        return f"These amounts are not in any tool result: {sorted(invented)}. Use only amounts you were given."
    if turn.availability:
        full = [t["name"] for t in turn.availability["room_types"] if not t["rooms_left"]]
        for sentence in re.split(r"[.!?;\n]", reply):
            wrong = [n for n in full if n.lower().replace(" room", "") in sentence.lower()]
            if wrong and re.search(r"\b(free|available|open|we have|hold|khaa?li)\b", sentence, re.I) and not re.search(
                    r"\b(full|sold out|booked|unavailable|not|no|isn't|aren't|nahin?)\b", sentence.replace("’", "'"), re.I):
                return f"{', '.join(wrong)} is full on those dates. Do not say it is free."
    if CLAIM.search(reply) and not turn.hold and not has_reservation:
        return "Nothing is held or booked for this guest. Do not say that it is."
    return None


def _reservations(session_id: str) -> list[dict]:
    with pool().connection() as conn:
        rows = conn.execute(
            """SELECT id FROM reservations WHERE session_id = %s
               AND (status = 'confirmed' OR (status = 'held' AND hold_expires_at > now()))
               ORDER BY created_at""", (session_id,)).fetchall()
        return [booking.describe(conn, r["id"]) for r in rows]


def _system(reservations: list[dict]) -> str:
    now = datetime.now(HOTEL_TZ)
    friday, sunday = _weekend()
    days = [now.date() + timedelta(days=i) for i in range(14)]
    with pool().connection() as conn:
        types = conn.execute("SELECT slug, name, max_guests, summary FROM room_types ORDER BY id").fetchall()
    return PROMPT.format(
        hold_minutes=settings.hold_minutes,
        today=now.strftime("%A %Y-%m-%d"),
        friday=friday, sunday=sunday,
        calendar=", ".join(d.strftime("%a %Y-%m-%d") for d in days),
        room_types="; ".join(f"{t['slug']} = {t['name']}, sleeps {t['max_guests']}. {t['summary']}" for t in types),
        reservations="; ".join(
            f"{r['room_type']} {r['check_in']} to {r['check_out']}, {r['guests']} guests, ₹{r['total_inr']}, {r['status']}"
            + (f", reference {r['reference']}" if r["reference"] else "") for r in reservations) or "none",
    )


def restore(session_id: str) -> dict:
    """What a guest needs back after refreshing the page: the conversation, open holds and bookings."""
    with pool().connection() as conn:
        rows = conn.execute("SELECT message FROM chat_messages WHERE session_id = %s ORDER BY id DESC LIMIT 40",
                            (session_id,)).fetchall()
    return {"messages": [r["message"] for r in reversed(rows)], "reservations": _reservations(session_id)}


def _parts(message: str) -> list[str]:
    """"Rooms free this weekend, and can we bring our dog?" is two searches, not one blurred one."""
    pieces = re.split(r"[?!;]+|\.\s|,?\s+\b(?:and also|and|also|plus|but)\b\s+(?=(?:can|could|is|are|do|does|what|which|how|"
                      r"where|when|will|would|should)\b)", message, flags=re.I)
    return [p.strip(" ,") for p in pieces if p and len(p.split()) > 1][:4]


def _history(session_id: str) -> list[dict]:
    with pool().connection() as conn:
        rows = conn.execute("SELECT message FROM chat_messages WHERE session_id = %s ORDER BY id DESC LIMIT %s",
                            (session_id, HISTORY)).fetchall()
    return [r["message"] for r in reversed(rows)]


def _save(session_id: str, user: str, reply: str) -> None:
    with pool().connection() as conn:
        for m in ({"role": "user", "content": user}, {"role": "assistant", "content": reply}):
            conn.execute("INSERT INTO chat_messages (session_id, message) VALUES (%s, %s)", (session_id, Jsonb(m)))


# Repeat questions are answered without an LLM. The match is exact on purpose:
# "pets in the cottage" and "pets in the loft" look alike to a semantic cache
# but have opposite answers. Anything that touched availability is never cached.
_cache: OrderedDict[tuple, tuple[float, dict]] = OrderedDict()


def _cache_key(message: str) -> tuple:
    return booking.hotel_today(), source.version(), " ".join(re.findall(r"\w+", message.lower()))


def answer(session_id: str, message: str) -> dict:
    history = _history(session_id)
    reservations = _reservations(session_id)
    key = _cache_key(message)
    cacheable = not history and not reservations
    if cacheable and key in _cache and _cache[key][0] > time.time():
        result = {**_cache[key][1], "llm_calls": 0, "models": [], "cached": True}
        _save(session_id, message, result["reply"])
        return result

    turn = Turn()
    # A follow-up like "and for cats?" only makes sense with the question before it.
    previous = next((m["content"] for m in reversed(history) if m["role"] == "user"), "")
    turn.hinglish = hinglish.is_hinglish(message, previous)
    parts = _parts(message)
    queries = [message, *(parts if len(parts) > 1 else []), *([f"{previous} {message}"] if previous else [])]
    found = search(queries, k=5 if len(parts) > 1 else 4)
    context = turn.add_passages(found)

    messages = [{"role": "system", "content": _system(reservations)}, *history,
                {"role": "user", "content": f"Brochure passages that may help:\n{context}\n\nGuest: {message}"
                                            + ("\n(Reply in Hinglish: Hindi in English letters.)" if turn.hinglish else "")}]
    # Earlier replies were already checked. The guest's own words are left out: "you said ₹1" proves nothing.
    trusted = " ".join([messages[0]["content"], *(m["content"] for m in history if m["role"] == "assistant")])
    degraded = False
    try:
        reply = _converse(messages, session_id, turn, trusted, bool(reservations), message)
    except llm.LLMUnavailable:
        degraded = True
        reply = _without_llm(turn, message)

    reply = re.sub(r"【(\d+)[^】]*】", r"[\1]", reply)  # some models cite like this
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", reply)})
    sources = [turn.passages[n - 1]["heading"] for n in cited if 0 < n <= len(turn.passages)]
    reply = re.sub(r"\s*\[\d+(?:\s*,\s*\d+)*\]", "", reply).strip()
    _save(session_id, message, reply)
    result = {"reply": reply, "sources": sources, "availability": turn.availability, "hold": turn.hold,
              "tools": turn.tools, "llm_calls": turn.llm_calls, "models": turn.models, "cached": False, "degraded": degraded,
              "contexts": [f"{p['heading']}. {p['content']}" for p in turn.passages]}
    if cacheable and not degraded and sources and set(turn.tools) <= {"search_property_info"}:
        _cache[key] = (time.time() + 3600, result)
        if len(_cache) > 500:
            _cache.popitem(last=False)
    return result


def _converse(messages: list[dict], session_id: str, turn: Turn, trusted: str, has_reservation: bool, message: str) -> str:
    corrected = False
    deadline = time.monotonic() + settings.turn_seconds
    for round_no in range(settings.max_tool_rounds + 1):
        last = round_no == settings.max_tool_rounds
        # One extra search is enough; a second one only costs quota.
        tools = [t for t in TOOLS if t["function"]["name"] not in turn.tools or t is not TOOLS[0]]
        msg = llm.chat(messages, None if last else tools, deadline)
        turn.llm_calls += 1
        turn.models.append(msg.pop("_model", "?"))
        messages.append(msg)
        if msg.get("tool_calls") and not last:
            for call in msg["tool_calls"]:
                f = call["function"]
                messages.append({"role": "tool", "tool_call_id": call["id"],
                                 "content": run_tool(f["name"], f.get("arguments") or "{}", session_id, turn, message)})
            if turn.ready_reply:
                return turn.ready_reply  # every fact is in the database, so no second LLM call
            if turn.availability:
                deadline = min(deadline, time.monotonic() + settings.wording_seconds)
            continue
        problem = problem_with(msg["content"], turn, trusted, has_reservation)
        if not problem:
            return f"{turn.room_facts}\n\n{msg['content']}" if turn.room_facts else msg["content"]
        log.warning("reply rejected: %s", problem)
        if corrected or last:
            break
        corrected = True
        messages.append({"role": "user", "content": f"[Automatic check] {problem} Rewrite your reply to the guest."})
    if turn.availability:
        return turn.room_facts
    return ("I couldn't verify that answer, so I'd rather not guess. The front desk can help at stay@himvara.example.")


def _nice(iso: str) -> str:
    d = date.fromisoformat(iso)
    far = (d - booking.hotel_today()).days > 60  # "25 Nov" alone could mean this year or next
    return f"{d:%a} {d.day} {d:%b}" + (f" {d.year}" if far else "")


def _hold_reply(h: dict) -> str:
    return (f"Your {h['room_type']} is on hold for {settings.hold_minutes} minutes: {_nice(h['check_in'])} to "
            f"{_nice(h['check_out'])}, ₹{h['total_inr']:,} in total. To book it, enter your name and email on the "
            "card below and press Confirm booking.")


def _availability_reply(a: dict, room_type: str | None = None) -> str:
    when = f"{_nice(a['check_in'])} to {_nice(a['check_out'])}"
    nights = f"{a['nights']} night{'s' * (a['nights'] > 1)}"
    asked = next((t for t in a["room_types"] if t["slug"] == room_type), None)
    if asked and not asked["fits_party"]:
        bigger = [t["name"] for t in a["room_types"] if t["fits_party"] and t["rooms_left"]]
        return (f"The {asked['name']} sleeps {asked['max_guests']}, so it's too small for {a['guests']}. "
                + (f"For {when} you could take: {', '.join(bigger)}." if bigger else f"No larger room is free for {when}."))
    if asked and asked["rooms_left"]:
        return (f"Yes, the {asked['name']} is free from {when}, with {asked['rooms_left']} left. "
                f"It's ₹{asked['total_inr']:,} in total for {nights} and {a['guests']} guest{'s' * (a['guests'] > 1)}, "
                "breakfast and taxes included. Shall I hold it for you?")
    if asked:
        near = asked.get("next_free")
        others = [t["name"] for t in a["room_types"] if t["fits_party"] and t["rooms_left"]]
        return (f"Sorry, the {asked['name']} is full for {when}."
                + (f" It's next free from {_nice(near['check_in'])} to {_nice(near['check_out'])}." if near else "")
                + (f" On your dates we still have: {', '.join(others)}." if others else ""))
    free = [f"{t['name']} (₹{t['total_inr']:,})" for t in a["room_types"] if t["rooms_left"] and t["fits_party"]]
    if free:
        return f"For {when}, {a['guests']} guest{'s' * (a['guests'] > 1)}, we have: {', '.join(free)}. Totals cover the whole stay ({nights}), breakfast and taxes included. Which would you like?"
    if not any(t["fits_party"] for t in a["room_types"]):
        return f"No single room sleeps {a['guests']}. Try splitting your group across rooms, or write to the front desk."
    return f"We're full for {when}. The card below shows the nearest free dates."


def _without_llm(turn: Turn, message: str) -> str:
    """Every model is down or out of quota. Stay useful with what the database knows."""
    if turn.availability:
        return turn.room_facts
    if THIS_WEEKEND.search(message) and re.search(r"\b(rooms?|free|available|khaa?li|stay)\b", message, re.I):
        n = re.search(r"\b(\d{1,2})\b", message)
        turn.availability = booking.check_availability(*_weekend(), int(n[1]) if n and int(n[1]) else 2)
        facts = (hinglish.availability(turn.availability, None, _nice) if turn.hinglish
                 else _availability_reply(turn.availability))
        rest = [p for p in _parts(message) if not THIS_WEEKEND.search(p)]
        extra = next(iter(search(rest[0], k=1, mode="vector")), None) if rest else None
        return facts + (f"\n\nFrom our brochure: {extra['content']}" if extra and extra["similarity"] >= CONFIDENT else "")
    # Two passages hold the answer as often as the reranker's single best one (evals/retrieval.py),
    # without keeping a 100 MB model in memory.
    best = search(message, k=2)
    if max((d.get("similarity", 0) for d in best), default=0) >= CONFIDENT:
        turn.add_passages(best)
        number = {p["id"]: n for n, p in enumerate(turn.passages, 1)}
        return ("I can't write a full reply right now, but this is what our brochure says:\n\n"
                + "\n\n".join(f"{d['content']} [{number[d['id']]}]" for d in best))
    return ("I'm having trouble answering right now. You can still check dates and book a room with the "
            "date search on this page.")
