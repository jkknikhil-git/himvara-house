import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from uuid import UUID

import psycopg
import pytest

from app import booking
from app.booking import BookingError, check_availability, confirm, create_hold, hotel_today, release
from app.db import pool

D = lambda n: hotel_today() + timedelta(days=n)


def left(slug, a, b):
    return next(t["rooms_left"] for t in check_availability(D(a), D(b))["room_types"] if t["slug"] == slug)


def run_together(jobs):
    """Start every job at the same instant and collect results or error codes."""
    gate = threading.Barrier(len(jobs))

    def go(job):
        gate.wait()
        try:
            return job()
        except BookingError as e:
            return e.code

    with ThreadPoolExecutor(len(jobs)) as ex:
        return list(ex.map(go, jobs))


def lapse_holds():
    with pool().connection() as c:
        c.execute("UPDATE reservations SET hold_expires_at = now() - interval '1 second' WHERE status = 'held'")


# --- races -----------------------------------------------------------------

def test_fifty_guests_one_cottage():
    out = run_together([lambda i=i: create_hold(f"g{i}", "cedar-cottage", D(10), D(12), 2) for i in range(50)])
    assert sum(isinstance(r, dict) for r in out) == 1
    assert out.count("sold_out") == 49


def test_fifty_guests_five_rooms_fill_exactly():
    out = run_together([lambda i=i: create_hold(f"g{i}", "orchard", D(10), D(12), 2) for i in range(50)])
    assert sum(isinstance(r, dict) for r in out) == 5
    assert out.count("sold_out") == 45


@pytest.mark.parametrize("_", range(10))
def test_same_room_different_dates_both_succeed(_):
    """A locked room is not a sold-out room."""
    out = run_together([lambda i=i: create_hold(f"g{i}", "cedar-cottage", D(10 + 2 * i), D(12 + 2 * i), 2)
                        for i in range(8)])
    assert all(isinstance(r, dict) for r in out), out


def test_double_click_makes_one_hold():
    out = run_together([lambda: create_hold("same", "ridge", D(3), D(5), 2)] * 10)
    assert len({r["id"] for r in out}) == 1
    assert left("ridge", 3, 5) == 3


def test_expired_hold_race_has_one_winner():
    create_hold("old", "cedar-cottage", D(1), D(3), 2)
    lapse_holds()
    out = run_together([lambda i=i: create_hold(f"g{i}", "cedar-cottage", D(1), D(3), 2) for i in range(20)])
    assert sum(isinstance(r, dict) for r in out) == 1


def test_double_confirm_gives_one_reference():
    h = create_hold("a", "ridge", D(3), D(5), 2)
    out = run_together([lambda: confirm(UUID(h["id"]), "a", "Asha", "a@example.com")] * 10)
    assert len({r["reference"] for r in out}) == 1


def test_database_refuses_overlap_even_without_app_code():
    sql = "INSERT INTO reservations (room_id, stay, status) VALUES (401, daterange(%s, %s), 'confirmed')"
    with pool().connection() as c:
        c.execute(sql, (D(1), D(4)))
    with pytest.raises(psycopg.errors.ExclusionViolation):
        with pool().connection() as c:
            c.execute(sql, (D(3), D(6)))


# --- lifecycle -------------------------------------------------------------

def test_back_to_back_stays_share_a_day():
    create_hold("a", "cedar-cottage", D(1), D(3), 2)
    assert create_hold("b", "cedar-cottage", D(3), D(5), 2)["status"] == "held"


def test_expired_hold_frees_room_and_cannot_be_confirmed():
    h = create_hold("a", "cedar-cottage", D(1), D(3), 2)
    assert left("cedar-cottage", 1, 3) == 0
    lapse_holds()
    assert left("cedar-cottage", 1, 3) == 1
    with pytest.raises(BookingError) as e:
        confirm(UUID(h["id"]), "a", "Asha", "a@example.com")
    assert e.value.code == "hold_expired"


def test_confirmed_booking_never_expires():
    h = create_hold("a", "cedar-cottage", D(1), D(3), 2)
    confirm(UUID(h["id"]), "a", "Asha", "a@example.com")
    lapse_holds()
    assert left("cedar-cottage", 1, 3) == 0


def test_release_frees_room():
    h = create_hold("a", "cedar-cottage", D(1), D(3), 2)
    release(UUID(h["id"]), "a")
    assert left("cedar-cottage", 1, 3) == 1


def test_other_guest_cannot_confirm_or_release():
    h = create_hold("a", "ridge", D(1), D(3), 2)
    for act in (lambda: confirm(UUID(h["id"]), "b", "X", "x@example.com"), lambda: release(UUID(h["id"]), "b")):
        with pytest.raises(BookingError) as e:
            act()
        assert e.value.code == "not_found"


def test_one_guest_cannot_hold_the_whole_hotel():
    for i in range(3):
        create_hold("greedy", "orchard", D(i), D(i + 1), 1)
    with pytest.raises(BookingError) as e:
        create_hold("greedy", "orchard", D(9), D(10), 1)
    assert e.value.code == "too_many_holds"


# --- rules -----------------------------------------------------------------

@pytest.mark.parametrize("a,b,guests,slug,code", [
    (-1, 2, 2, "ridge", "past_date"),
    (3, 3, 2, "ridge", "bad_range"),
    (5, 3, 2, "ridge", "bad_range"),
    (1, 40, 2, "ridge", "too_long"),
    (400, 401, 2, "ridge", "too_far"),
    (1, 2, 0, "ridge", "bad_guests"),
    (1, 2, 4, "ridge", "too_many_guests"),
    (1, 2, 2, "penthouse", "unknown_room"),
])
def test_bad_requests(a, b, guests, slug, code):
    with pytest.raises(BookingError) as e:
        create_hold("a", slug, D(a), D(b), guests)
    assert e.value.code == code


def test_weekend_nights_cost_more():
    t = {"weekday_rate": 100, "weekend_rate": 150}
    thursday = next(D(i) for i in range(7) if D(i).weekday() == 3)
    assert booking.quote(t, thursday, thursday + timedelta(days=4)) == 100 + 150 + 150 + 100


def test_price_is_frozen_when_held():
    h = create_hold("a", "ridge", D(1), D(2), 2)
    with pool().connection() as c:
        c.execute("UPDATE room_types SET weekday_rate = weekday_rate + 999, weekend_rate = weekend_rate + 999")
    try:
        assert confirm(UUID(h["id"]), "a", "A", "a@example.com")["total_inr"] == h["total_inr"]
    finally:
        with pool().connection() as c:
            c.execute("UPDATE room_types SET weekday_rate = weekday_rate - 999, weekend_rate = weekend_rate - 999")
