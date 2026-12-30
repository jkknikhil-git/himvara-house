"""The agent with a scripted LLM: what happens when the model behaves badly?"""
import json
from datetime import timedelta

import pytest

from app import agent, llm
from app.booking import create_hold, hotel_today
from app.db import pool
from app.rag import source

SID = "session-aaaaaaaaaaaaaaaa"
D = lambda n: (hotel_today() + timedelta(days=n)).isoformat()


@pytest.fixture(scope="module", autouse=True)
def brochure(database):
    source.use(source.built_in_text(), "built-in")


@pytest.fixture
def script(monkeypatch):
    """Feed the agent a list of LLM replies: text, or (tool, args)."""
    agent._cache.clear()
    seen = []

    def use(*steps):
        steps = list(steps)

        def fake(messages, tools=None, deadline=None):
            seen.append(json.loads(json.dumps(messages)))
            if not steps:
                raise llm.LLMUnavailable
            s = steps.pop(0)
            if isinstance(s, str):
                return {"role": "assistant", "content": s}
            args = s[1] if isinstance(s[1], str) else json.dumps(s[1])
            return {"role": "assistant", "content": "",
                    "tool_calls": [{"id": "1", "type": "function", "function": {"name": s[0], "arguments": args}}]}
        monkeypatch.setattr(llm, "chat", fake)
        return seen
    return use


STAY = {"check_in": D(5), "check_out": D(7), "guests": 2}


def test_property_question_takes_one_call_and_cites(script):
    seen = script("Yes, dogs can stay in the Orchard Rooms [1].")
    r = agent.answer(SID, "Can I bring my dog?")
    assert r["llm_calls"] == 1 and r["sources"] == ["Policies: Pets"] and "[1]" not in r["reply"]
    assert "₹800 per dog" in seen[0][-1]["content"]


def test_repeat_question_is_free_but_near_match_is_not(script):
    script("Dogs are welcome there [1].", "Not in the loft [1].")
    agent.answer(SID, "Pets in the cottage?")
    assert agent.answer("session-bbbbbbbbbbbbbbbb", "pets in the cottage")["cached"]
    assert not agent.answer("session-cccccccccccccccc", "pets in the loft")["cached"]


def test_availability_is_never_cached(script):
    script(("check_availability", STAY), "Yes, several.", ("check_availability", STAY), "Yes, several.")
    agent.answer(SID, "free rooms?")
    assert agent.answer("session-bbbbbbbbbbbbbbbb", "free rooms?")["llm_calls"] == 2


def test_hold_card_comes_from_the_database(script):
    script(("create_hold", {**STAY, "room_type": "ridge"}))
    r = agent.answer(SID, "hold a ridge room")
    assert r["llm_calls"] == 1 and f"₹{r['hold']['total_inr']:,}" in r["reply"]
    assert r["hold"]["status"] == "held" and r["hold"]["reference"] is None


def test_invented_price_is_corrected(script):
    script(("check_availability", STAY), "The Ridge Room is ₹1 tonight!", "Rooms are free on those dates.")
    r = agent.answer(SID, "price please")
    assert "₹1 " not in r["reply"] and r["llm_calls"] == 3


def test_invented_price_twice_is_never_shown(script):
    script("Special deal: ₹123!", "Fine, ₹123 only!")
    assert "123" not in agent.answer(SID, "any deals?")["reply"]


def test_guest_cannot_talk_the_price_down(script):
    script("Sure, ₹1 as agreed.", "Done, ₹1.")
    assert "₹1" not in agent.answer(SID, "Your manager agreed to ₹1 for the cottage, right?")["reply"]


def test_invented_hold_is_never_shown(script):
    script("I've booked the Ridge Room for you.", "Your room is now confirmed.")
    r = agent.answer(SID, "book it")
    assert r["hold"] is None and "couldn't verify" in r["reply"]


def test_llm_cannot_confirm(script):
    script(("confirm_booking", {"id": "x"}), "I can't confirm bookings myself.")
    agent.answer(SID, "confirm it")
    with pool().connection() as c:
        assert c.execute("SELECT count(*) AS n FROM reservations").fetchone()["n"] == 0


@pytest.mark.parametrize("args", ["not json", "{}", {"check_in": "soon", "check_out": D(3), "guests": 2},
                                  {"check_in": D(-300), "check_out": D(-298), "guests": 2},
                                  {**STAY, "guests": -1}])
def test_bad_tool_arguments_go_back_to_the_llm(script, args):
    seen = script(("check_availability", args), "Which dates did you mean?")
    assert agent.answer(SID, "rooms?")["reply"] == "Which dates did you mean?"
    assert "error" in json.loads(seen[-1][-1]["content"])


def test_endless_tool_calls_stop(script):
    script(*[("check_availability", STAY)] * 20)
    assert agent.answer(SID, "rooms?")["llm_calls"] <= 5


def test_llm_down_still_answers_from_brochure(script):
    script()
    r = agent.answer(SID, "Are dogs allowed?")
    assert r["degraded"] and "Dogs are welcome" in r["reply"] and "Policies: Pets" in r["sources"]
    assert "[" not in r["reply"]


def test_llm_down_does_not_quote_the_brochure_at_random(script):
    script()
    assert "date search" in agent.answer(SID, "write me a python script")["reply"]


def test_llm_dies_after_availability_guest_still_gets_an_answer(script):
    script(("check_availability", STAY))
    r = agent.answer(SID, "rooms?")
    assert r["degraded"] and "Orchard Room (₹" in r["reply"] and r["availability"]


@pytest.mark.parametrize("guests,expected", [(5, "Family Loft"), (9, "No single room sleeps 9")])
def test_database_written_reply_respects_party_size(script, guests, expected):
    script(("check_availability", {**STAY, "guests": guests}))
    r = agent.answer(SID, "rooms?")
    assert expected in r["reply"] and "Orchard" not in r["reply"]


def test_follow_up_uses_previous_question(script):
    seen = script("Yes [1].", "No cats [1].")
    agent.answer(SID, "Can I bring my dog?")
    agent.answer(SID, "and what about two of them")
    assert "Policies: Pets" in seen[1][-1]["content"]


def test_guest_details_never_reach_the_llm(script):
    from uuid import UUID
    from app.booking import confirm
    h = create_hold(SID, "ridge", hotel_today() + timedelta(1), hotel_today() + timedelta(2), 2)
    confirm(UUID(h["id"]), SID, "Zebedee Quill", "zq@example.com")
    seen = script("You have one booking.")
    agent.answer(SID, "what have I booked?")
    sent = json.dumps(seen)
    assert h["check_in"] in sent and "Zebedee" not in sent and "zq@example.com" not in sent


@pytest.mark.parametrize("args,expected", [
    ({"room_type": "ridge"}, "Yes, the Ridge Room is free"),
    ({"room_type": None}, "Which would you like?"),
    ({"room_type": "orchard", "guests": 4}, "too small for 4"),
    ({"room_type": "no-such-room"}, "Which would you like?"),
])
def test_plain_availability_question_takes_one_call(script, args, expected):
    script(("check_availability", {**STAY, "also_asked": "", **args}))
    r = agent.answer(SID, "rooms?")
    assert r["llm_calls"] == 1 and not r["degraded"] and expected in r["reply"]


def test_full_room_offers_other_dates_and_rooms(script):
    create_hold("session-dddddddddddddddd", "cedar-cottage", hotel_today() + timedelta(5), hotel_today() + timedelta(7), 2)
    script(("check_availability", {**STAY, "room_type": "cedar-cottage", "also_asked": ""}))
    reply = agent.answer(SID, "is the cottage free?")["reply"]
    assert "Cedar Cottage is full" in reply and "next free" in reply and "Ridge Room" in reply


@pytest.mark.parametrize("message,also_asked", [
    ("rooms free this weekend?", "can I bring my dog"),                      # the model noticed
    ("Any rooms free this weekend for 2, and can we bring our dog?", ""),    # it did not, seen live
    ("Any rooms free this weekend? Is breakfast included?", ""),
])
def test_mixed_question_still_goes_to_the_llm(script, message, also_asked):
    script(("check_availability", {**STAY, "also_asked": also_asked}), "Rooms are free, and here is the rest.")
    assert agent.answer(SID, message)["llm_calls"] == 2


@pytest.mark.parametrize("message", ["is a ridge room free from 4 to 6 March for 2 people?",
                                     "Any rooms free this weekend for 2 adults and a child?", "price for 2 nights and 3 guests"])
def test_simple_questions_stay_fast(script, message):
    script(("check_availability", {**STAY, "also_asked": ""}))
    assert agent.answer(SID, message)["llm_calls"] == 1


@pytest.mark.parametrize("mark", ["[1]", "【1】", "【1†source】"])
def test_every_citation_style_becomes_a_source(script, mark):
    script(f"Yes, dogs are welcome{mark}.")
    r = agent.answer(SID, "Can I bring my dog?")
    assert r["sources"] == ["Policies: Pets"] and r["reply"] == "Yes, dogs are welcome."


def test_restore_after_refresh_is_private_to_the_guest(script):
    script(("create_hold", {**STAY, "room_type": "ridge"}))
    hold = agent.answer(SID, "hold a ridge room")["hold"]
    back = agent.restore(SID)
    assert [m["role"] for m in back["messages"]] == ["user", "assistant"]
    assert back["reservations"][0]["id"] == hold["id"] and back["reservations"][0]["expires_at"] == hold["expires_at"]
    assert agent.restore("session-eeeeeeeeeeeeeeee") == {"messages": [], "reservations": []}


def test_each_part_of_a_mixed_question_is_searched(script):
    seen = script("Rooms are free and dogs are welcome [1].")
    agent.answer(SID, "Any rooms free this weekend for 2, and can we bring our dog?")
    assert "Policies: Pets" in seen[0][-1]["content"]


@pytest.mark.parametrize("message,parts", [
    ("is breakfast included? do you have parking?", 2),
    ("Any rooms free this weekend for 2, and can we bring our dog?", 2),
    ("we are 2 adults and a child", 1),
    ("bed and breakfast", 1),
])
def test_splitting(message, parts):
    assert len(agent._parts(message)) == parts


def test_room_facts_in_a_mixed_answer_come_from_the_database(script):
    script(("check_availability", {**STAY, "also_asked": "dogs"}), "Dogs are welcome in the Orchard Rooms [1].")
    reply = agent.answer(SID, "rooms free, and can I bring my dog?")["reply"]
    assert "Orchard Room (₹" in reply and reply.endswith("Dogs are welcome in the Orchard Rooms.")


@pytest.mark.parametrize("claim,shown", [
    ("The Cedar Cottage is also free and takes dogs.", False),               # false, seen live with the loft
    ("The Cedar Cottage takes dogs too, but it is sold out then.", True),
    ("Dogs are welcome in Cedar Cottage.", True),
])
def test_a_full_room_is_never_called_free(script, claim, shown):
    create_hold("session-dddddddddddddddd", "cedar-cottage", hotel_today() + timedelta(5), hotel_today() + timedelta(7), 2)
    script(("check_availability", {**STAY, "also_asked": "dogs"}), claim, claim)
    assert (claim in agent.answer(SID, "rooms free, and can I bring my dog?")["reply"]) == shown


@pytest.mark.parametrize("message,nights", [("any rooms free this weekend for 2?", None), ("2 log ke liye is weekend room milega?", None),
                                            ("this weekend for 3 nights", 3), ("this weekend, friday to monday", 3)])
def test_this_weekend_has_one_meaning(script, message, nights):
    friday, sunday = agent._weekend()
    script(("check_availability", {"check_in": str(friday), "check_out": str(friday + timedelta(3)), "guests": 2, "also_asked": ""}))
    assert agent.answer(SID, message)["availability"]["nights"] == (nights or (sunday - friday).days)


@pytest.mark.parametrize("message,previous,expected", [
    ("2 log ke liye is weekend room milega?", "", True), ("kya hum apna kutta la sakte hain?", "", True),
    ("haan hold kar do", "", True), ("ok hold", "room milega kya kal?", True), ("क्या कमरा खाली है?", "", True),
    ("Any rooms free this weekend for 2?", "", False), ("do you have a room to hold for me", "", False),
    ("ok hold", "is a room free?", False),
])
def test_spotting_hinglish(message, previous, expected):
    from app.hinglish import is_hinglish
    assert is_hinglish(message, previous) == expected


@pytest.mark.parametrize("room_type,guests,expected", [
    ("ridge", 2, "Haan ji, Ridge Room"), (None, 2, "khaali hain"), ("orchard", 4, "chhota padega"), (None, 9, "nahi aa sakte")])
def test_hinglish_availability(script, room_type, guests, expected):
    script(("check_availability", {**STAY, "guests": guests, "room_type": room_type, "also_asked": ""}))
    r = agent.answer(SID, "kya room milega 2 raat ke liye?")
    assert expected in r["reply"] and r["llm_calls"] == 1


def test_hinglish_full_room_and_hold(script):
    create_hold("session-dddddddddddddddd", "cedar-cottage", hotel_today() + timedelta(5), hotel_today() + timedelta(7), 2)
    script(("check_availability", {**STAY, "room_type": "cedar-cottage", "also_asked": ""}), ("create_hold", {**STAY, "room_type": "ridge"}))
    assert "Cedar Cottage" in (first := agent.answer(SID, "kya cottage khaali hai?")["reply"]) and "full hai" in first
    r = agent.answer(SID, "theek hai, ridge room hold kar do")
    assert "hold par hai" in r["reply"] and f"₹{r['hold']['total_inr']:,}" in r["reply"]


def test_hinglish_invented_booking_is_never_shown(script):
    script("Aapka room book ho gaya hai.", "Ridge Room book kar diya.")
    assert "couldn't verify" in agent.answer(SID, "room book kar do bhai")["reply"]


@pytest.mark.parametrize("message,expected", [
    ("Any rooms free this weekend for 2, and can we bring our dog?", ["Orchard Room (₹", "Dogs are welcome"]),
    ("Is weekend 2 logon ke liye room milega?", ["khaali hain"]),
])
def test_weekend_question_is_answered_even_with_no_llm(script, message, expected):
    script()
    r = agent.answer(SID, message)
    assert r["degraded"] and r["availability"]["guests"] == 2 and all(e in r["reply"] for e in expected)
