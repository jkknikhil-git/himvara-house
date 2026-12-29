from datetime import timedelta

import pytest
from fastapi.testclient import TestClient

from app import agent, main
from app.booking import hotel_today

A, B = "session-aaaaaaaaaaaaaaaa", "session-bbbbbbbbbbbbbbbb"
D = lambda n: (hotel_today() + timedelta(days=n)).isoformat()
client = TestClient(main.app, raise_server_exceptions=False)  # no lifespan: the fixture owns the database


@pytest.fixture(autouse=True)
def fresh():
    main._hits.clear()


def hold(sid=A, room="cedar-cottage", a=5, b=7, guests=2):
    return client.post("/api/holds", json={"session_id": sid, "room_type": room, "check_in": D(a),
                                           "check_out": D(b), "guests": guests})


def test_book_through_the_api():
    h = hold()
    assert h.status_code == 201
    r = client.post(f"/api/holds/{h.json()['id']}/confirm",
                    json={"session_id": A, "name": "Asha", "email": "asha@example.com"})
    assert r.status_code == 200 and r.json()["reference"].startswith("HV-")
    assert hold(B).status_code == 409


def test_other_session_cannot_confirm():
    h = hold().json()
    r = client.post(f"/api/holds/{h['id']}/confirm", json={"session_id": B, "name": "X", "email": "x@example.com"})
    assert r.status_code == 404


def test_release_then_rebook():
    h = hold().json()
    assert client.delete(f"/api/holds/{h['id']}", params={"session_id": A}).status_code == 204
    assert hold(B).status_code == 201


def test_sold_out_offers_nearest_dates():
    hold(a=5, b=7)
    r = client.get("/api/availability", params={"check_in": D(5), "check_out": D(7), "guests": 2}).json()
    cottage = next(t for t in r["room_types"] if t["slug"] == "cedar-cottage")
    assert cottage["rooms_left"] == 0 and cottage["next_free"] == {"check_in": D(3), "check_out": D(5)}


def test_grid_shows_holds_without_guest_details():
    h = hold().json()
    client.post(f"/api/holds/{h['id']}/confirm", json={"session_id": A, "name": "Asha", "email": "a@example.com"})
    r = client.get("/api/grid")
    row = next(x for x in r.json()["rooms"] if x["number"] == "401")
    assert row["nights"][4:8] == ["free", "confirmed", "confirmed", "free"]
    assert "Asha" not in r.text and "example.com" not in r.text


@pytest.mark.parametrize("change", [{"guests": 0}, {"check_in": "2026-02-30"}, {"session_id": "x"},
                                    {"room_type": "'; DROP TABLE rooms;--"}])
def test_bad_input_is_rejected(change):
    body = {"session_id": A, "room_type": "ridge", "check_in": D(1), "check_out": D(2), "guests": 2, **change}
    assert client.post("/api/holds", json=body).status_code == 422


def test_bad_email_and_blank_name():
    h = hold().json()
    for bad in ({"name": "A", "email": "nope"}, {"name": "  ", "email": "a@example.com"}):
        assert client.post(f"/api/holds/{h['id']}/confirm", json={"session_id": A, **bad}).status_code == 422


def test_chat_rate_limit(monkeypatch):
    monkeypatch.setattr(agent, "answer", lambda s, m: {"reply": "ok"})
    codes = [client.post("/api/chat", json={"session_id": A, "message": "hi"}).status_code for _ in range(10)]
    assert codes == [200] * 8 + [429] * 2


def test_long_message_rejected():
    assert client.post("/api/chat", json={"session_id": A, "message": "x" * 501}).status_code == 422
