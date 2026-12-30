"""Hinglish: spotting it, and the replies that are written from the database instead of by the LLM."""
import re

# Only words that are not also common English words ("do", "to", "me" and "the" would misfire).
WORDS = set("""kya hai hain ho hoga hogi milega milegi chahiye chaiye kitna kitne kitni kaise kab kahan kaun kaunsa mein ke ka
ki ko se liye aur bhi nahi nahin haan han ji log logon kar karo kardo karna sakte sakta sakti raha rahe rahenge hum humein
hume mujhe apna apne aap aapke tak wala wali abhi kal parso raat din khana kutta paisa paise accha theek koi yeh ye woh
khaali khali batao bataiye dijiye kijiye bhai""".split())


def is_hinglish(message: str, previous: str = "") -> bool:
    if re.search(r"[\u0900-\u097F]", message):  # Devanagari
        return True
    words = re.findall(r"[a-z]+", message.lower())
    if sum(w in WORDS for w in words) >= 2:
        return True
    # "ok hold" after a Hinglish question carries on in Hinglish.
    return len(words) <= 3 and bool(previous) and is_hinglish(previous)


def hold(h: dict, minutes: int, start: str, end: str) -> str:
    return (f"Aapka {h['room_type']} {minutes} minute ke liye hold par hai: {start} se {end}, total ₹{h['total_inr']:,}. "
            "Booking pakki karne ke liye neeche card mein apna naam aur email bhariye aur Confirm booking dabaiye.")


def availability(a: dict, room_type: str | None, nice) -> str:
    when = f"{nice(a['check_in'])} se {nice(a['check_out'])}"
    stay = f"{a['nights']} raat"
    fits = [t for t in a["room_types"] if t["fits_party"]]
    free = [t for t in fits if t["rooms_left"]]
    names = ", ".join(t["name"] for t in free)
    asked = next((t for t in a["room_types"] if t["slug"] == room_type), None)
    if asked and not asked["fits_party"]:
        return (f"{asked['name']} mein {asked['max_guests']} log reh sakte hain, {a['guests']} ke liye chhota padega. "
                + (f"{when} ke liye yeh rooms le sakte hain: {names}." if free else f"{when} koi bada room khaali nahi hai."))
    if asked and asked["rooms_left"]:
        return (f"Haan ji, {asked['name']} {when} tak khaali hai, {asked['rooms_left']} bache hain. {stay} aur "
                f"{a['guests']} guests ka total ₹{asked['total_inr']:,} hai, breakfast aur tax included. Hold kar doon?")
    if asked:
        near = asked.get("next_free")
        return (f"Maaf kijiye, {asked['name']} {when} full hai."
                + (f" Yeh {nice(near['check_in'])} se {nice(near['check_out'])} khaali hai." if near else "")
                + (f" Aapki dates par yeh rooms khaali hain: {names}." if free else ""))
    if free:
        prices = ", ".join(f"{t['name']} (₹{t['total_inr']:,})" for t in free)
        return (f"{when}, {a['guests']} guests ke liye yeh rooms khaali hain: {prices}. Yeh poore stay ({stay}) ka total hai, breakfast aur tax "
                "included. Aapko kaunsa room chahiye?")
    if not fits:
        return f"Ek room mein {a['guests']} log nahi aa sakte. Alag-alag rooms le sakte hain, ya front desk ko likhiye."
    return f"{when} sab rooms full hain. Neeche card mein sabse kareeb ki khaali dates dekhiye."
