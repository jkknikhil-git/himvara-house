"""Availability, holds and bookings.

This module is the only code that touches inventory. The LLM can ask for
availability and a hold; only the guest's own click reaches `confirm`.
"""
import secrets
from datetime import date, datetime, timedelta
from uuid import UUID

from psycopg import errors

from app.config import HOTEL_TZ, settings
from app.db import pool

ACTIVE = "('held','confirmed','blocked')"


class BookingError(Exception):
    """A problem the guest can act on. `code` is stable, `message` is readable."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def hotel_today() -> date:
    return datetime.now(HOTEL_TZ).date()


def validate_stay(check_in: date, check_out: date, guests: int) -> None:
    today = hotel_today()
    if check_in < today:
        raise BookingError("past_date", f"Check-in {check_in} is in the past. Today is {today}.")
    if check_out <= check_in:
        raise BookingError("bad_range", "Check-out must be at least one night after check-in.")
    if (check_out - check_in).days > settings.max_nights:
        raise BookingError("too_long", f"Online stays are limited to {settings.max_nights} nights.")
    if (check_in - today).days > settings.booking_window_days:
        raise BookingError("too_far", f"Bookings open {settings.booking_window_days} days ahead.")
    if guests < 1:
        raise BookingError("bad_guests", "At least one guest is needed.")


def quote(room_type: dict, check_in: date, check_out: date) -> int:
    """Total in INR. Friday and Saturday nights use the weekend rate."""
    nights = (check_in + timedelta(days=i) for i in range((check_out - check_in).days))
    return sum(room_type["weekend_rate"] if n.weekday() in (4, 5) else room_type["weekday_rate"]
               for n in nights)


def check_availability(check_in: date, check_out: date, guests: int = 1) -> dict:
    """Read-only. An expired hold counts as free even before it is swept."""
    validate_stay(check_in, check_out, guests)
    with pool().connection() as conn:
        rows = conn.execute(
            f"""SELECT t.*, count(r.id) FILTER (WHERE NOT EXISTS (
                        SELECT 1 FROM reservations x
                        WHERE x.room_id = r.id AND x.stay && daterange(%s, %s)
                          AND x.status IN {ACTIVE}
                          AND NOT (x.status = 'held' AND x.hold_expires_at <= now())
                    )) AS rooms_left
                FROM room_types t JOIN rooms r ON r.room_type_id = t.id
                GROUP BY t.id ORDER BY t.weekday_rate""",
            (check_in, check_out)).fetchall()
        sold_out = [t["id"] for t in rows if not t["rooms_left"] and t["max_guests"] >= guests]
        next_free = _nearest_free(conn, sold_out, check_in, (check_out - check_in).days) if sold_out else {}
    return {
        "check_in": check_in.isoformat(),
        "check_out": check_out.isoformat(),
        "nights": (check_out - check_in).days,
        "guests": guests,
        "room_types": [{
            "slug": t["slug"], "name": t["name"], "summary": t["summary"],
            "max_guests": t["max_guests"], "fits_party": t["max_guests"] >= guests,
            "rooms_left": t["rooms_left"],
            "total_inr": quote(t, check_in, check_out),
            "weekday_rate_inr": t["weekday_rate"], "weekend_rate_inr": t["weekend_rate"],
            **({"next_free": next_free[t["id"]]} if t["id"] in next_free else {}),
        } for t in rows],
    }


def _nearest_free(conn, type_ids: list[int], check_in: date, nights: int) -> dict[int, dict]:
    """Closest start date with a free room, up to 2 weeks either way. One query, so the LLM need not hunt."""
    rows = conn.execute(
        f"""SELECT DISTINCT ON (r.room_type_id) r.room_type_id, d.day
            FROM rooms r
            CROSS JOIN (SELECT %(start)s::date + n AS day FROM generate_series(-14, 14) n) d
            WHERE r.room_type_id = ANY(%(types)s) AND d.day >= %(today)s
              AND NOT EXISTS (
                  SELECT 1 FROM reservations x
                  WHERE x.room_id = r.id AND x.stay && daterange(d.day, d.day + %(nights)s)
                    AND x.status IN {ACTIVE}
                    AND NOT (x.status = 'held' AND x.hold_expires_at <= now()))
            ORDER BY r.room_type_id, abs(d.day - %(start)s::date), d.day""",
        {"start": check_in, "types": type_ids, "today": hotel_today(), "nights": nights}).fetchall()
    return {r["room_type_id"]: {"check_in": r["day"].isoformat(),
                                "check_out": (r["day"] + timedelta(days=nights)).isoformat()} for r in rows}


def _sweep_expired_holds() -> None:
    """Release lapsed holds. Runs before each hold, so no background job is needed.

    Rows are locked in id order so two sweeps can never deadlock.
    """
    with pool().connection() as conn:
        conn.execute(
            """WITH stale AS (
                   SELECT id FROM reservations
                   WHERE status = 'held' AND hold_expires_at <= now()
                   ORDER BY id FOR UPDATE)
               UPDATE reservations r SET status = 'expired' FROM stale WHERE r.id = stale.id""")


def create_hold(session_id: str, room_type: str, check_in: date, check_out: date, guests: int) -> dict:
    """Reserve one room for a few minutes while the guest decides.

    1. Lock a free room with SKIP LOCKED, so simultaneous guests are handed
       different rooms instead of queueing for the same one.
    2. If every free room is locked, wait. The other guest may want different
       dates, so "locked" must not be reported as "sold out".
    3. Insert. If someone else won in the meantime, the exclusion constraint
       rejects it and we look again. Only an empty result means sold out.
    """
    validate_stay(check_in, check_out, guests)
    _sweep_expired_holds()

    skip_locked = True
    for _ in range(20):
        try:
            with pool().connection() as conn:
                # One request at a time per guest, so a double click cannot make two holds.
                conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (session_id,))
                t = conn.execute("SELECT * FROM room_types WHERE slug = %s", (room_type,)).fetchone()
                if not t:
                    raise BookingError("unknown_room", f"There is no room type called '{room_type}'.")
                if guests > t["max_guests"]:
                    raise BookingError("too_many_guests",
                                       f"The {t['name']} sleeps {t['max_guests']}, not {guests}.")

                mine = conn.execute(
                    """SELECT v.id, v.stay, v.guests, r.room_type_id
                       FROM reservations v JOIN rooms r ON r.id = v.room_id
                       WHERE v.session_id = %s AND v.status = 'held' AND v.hold_expires_at > now()""",
                    (session_id,)).fetchall()
                for h in mine:
                    if (h["room_type_id"] == t["id"] and h["stay"].lower == check_in
                            and h["stay"].upper == check_out):
                        conn.execute("UPDATE reservations SET guests = %s WHERE id = %s", (guests, h["id"]))
                        return describe(conn, h["id"])
                if len(mine) >= settings.max_active_holds:
                    raise BookingError("too_many_holds",
                                       f"You already have {len(mine)} rooms on hold. Confirm or release one first.")

                room = conn.execute(
                    f"""SELECT r.id FROM rooms r
                        WHERE r.room_type_id = %s AND NOT EXISTS (
                            SELECT 1 FROM reservations x
                            WHERE x.room_id = r.id AND x.stay && daterange(%s, %s)
                              AND x.status IN {ACTIVE})
                        ORDER BY r.id LIMIT 1
                        FOR UPDATE OF r {'SKIP LOCKED' if skip_locked else ''}""",
                    (t["id"], check_in, check_out)).fetchone()
                if not room:
                    if skip_locked:
                        skip_locked = False
                        continue
                    raise BookingError("sold_out", f"No {t['name']} is free for all of those nights.")

                row = conn.execute(
                    """INSERT INTO reservations
                         (room_id, stay, status, session_id, guests, total_inr, hold_expires_at)
                       VALUES (%s, daterange(%s, %s), 'held', %s, %s, %s, now() + make_interval(mins => %s))
                       RETURNING id""",
                    (room["id"], check_in, check_out, session_id, guests,
                     quote(t, check_in, check_out), settings.hold_minutes)).fetchone()
                return describe(conn, row["id"])
        except errors.ExclusionViolation:
            continue  # lost the race for this room; try the next free one
    raise BookingError("busy", "The booking desk is very busy. Please try again.")


def confirm(hold_id: UUID, session_id: str, name: str, email: str) -> dict:
    """Turn a live hold into a booking. Safe to call twice: the hold id is the idempotency key."""
    with pool().connection() as conn:
        row = conn.execute("SELECT * FROM reservations WHERE id = %s AND session_id = %s FOR UPDATE",
                           (hold_id, session_id)).fetchone()
        if not row:
            raise BookingError("not_found", "That hold does not exist.")
        if row["status"] == "confirmed":
            return describe(conn, hold_id)
        # clock_timestamp, not now(): we may have waited for the row lock.
        updated = conn.execute(
            """UPDATE reservations SET status = 'confirmed', guest_name = %s, guest_email = %s,
                      reference = %s, hold_expires_at = NULL
               WHERE id = %s AND status = 'held' AND hold_expires_at > clock_timestamp()
               RETURNING id""",
            (name, email, "HV-" + secrets.token_hex(4).upper(), hold_id)).fetchone()
        if not updated:
            raise BookingError("hold_expired", "This hold has ended. Check availability to hold a room again.")
        return describe(conn, hold_id)


def release(hold_id: UUID, session_id: str) -> None:
    """Let a hold go early. Confirmed bookings are cancelled through the front desk."""
    with pool().connection() as conn:
        done = conn.execute(
            """UPDATE reservations SET status = 'cancelled'
               WHERE id = %s AND session_id = %s AND status = 'held' RETURNING id""",
            (hold_id, session_id)).fetchone()
    if not done:
        raise BookingError("not_found", "There is no open hold to release.")


def grid(start: date, days: int = 14) -> dict:
    """Room-by-night status for the live board. Contains no guest details."""
    end = start + timedelta(days=days)
    with pool().connection() as conn:
        rooms = conn.execute(
            """SELECT r.id, r.number, t.name AS type FROM rooms r
               JOIN room_types t ON t.id = r.room_type_id ORDER BY r.id""").fetchall()
        stays = conn.execute(
            f"""SELECT room_id, lower(stay) AS a, upper(stay) AS b, status FROM reservations
                WHERE stay && daterange(%s, %s) AND status IN {ACTIVE}
                  AND NOT (status = 'held' AND hold_expires_at <= now())""", (start, end)).fetchall()
    nights = [start + timedelta(days=i) for i in range(days)]
    status = {(s["room_id"], n): s["status"] for s in stays for n in nights if s["a"] <= n < s["b"]}
    return {
        "nights": [n.isoformat() for n in nights],
        "rooms": [{"number": r["number"], "type": r["type"],
                   "nights": [status.get((r["id"], n), "free") for n in nights]} for r in rooms],
    }


def describe(conn, reservation_id) -> dict:
    v = conn.execute(
        """SELECT v.*, t.name AS room_type, t.slug FROM reservations v
           JOIN rooms r ON r.id = v.room_id JOIN room_types t ON t.id = r.room_type_id
           WHERE v.id = %s""", (reservation_id,)).fetchone()
    return {
        "id": str(v["id"]), "status": v["status"], "room_type": v["room_type"], "slug": v["slug"],
        "check_in": v["stay"].lower.isoformat(), "check_out": v["stay"].upper.isoformat(),
        "nights": (v["stay"].upper - v["stay"].lower).days,
        "guests": v["guests"], "total_inr": v["total_inr"], "reference": v["reference"],
        "expires_at": v["hold_expires_at"].isoformat() if v["hold_expires_at"] else None,
    }
