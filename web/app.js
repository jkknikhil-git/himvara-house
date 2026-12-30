"use strict";
const $ = (s) => document.querySelector(s);
const inr = (n) => "₹" + n.toLocaleString("en-IN");
const day = (iso, opts = { weekday: "short", day: "numeric", month: "short" }) =>
  new Date(iso + "T00:00:00").toLocaleDateString("en-IN", opts);

// Text always goes in through textContent, so a reply can never inject HTML.
function el(tag, props = {}, ...kids) {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...kids.filter((k) => k !== null && k !== undefined));
  return e;
}

let returning = false; // true after a refresh
const SID = (() => {
  let id = null;
  try { id = sessionStorage.getItem("sid"); } catch { /* storage blocked */ }
  returning = Boolean(id);
  if (!id) {
    id = Array.from(crypto.getRandomValues(new Uint8Array(16)), (b) => b.toString(16).padStart(2, "0")).join("");
    try { sessionStorage.setItem("sid", id); } catch { /* storage blocked */ }
  }
  return id;
})();

async function api(path, options) {
  let r;
  try {
    r = await fetch(path, options && { ...options, headers: { "Content-Type": "application/json" } });
  } catch {
    throw new Error("No connection. Check your internet and try again.");
  }
  const data = r.status === 204 ? null : await r.json().catch(() => null);
  if (r.ok) return data;
  throw new Error(data?.message || (r.status === 422 ? "Please check what you entered." : "Something went wrong. Please try again."));
}
const post = (path, body) => api(path, { method: "POST", body: JSON.stringify({ session_id: SID, ...body }) });

// ---- chat -------------------------------------------------------------
const log = $("#log"), chat = $("#chat"), opener = $("#open-chat");
const add = (node) => { log.append(node); node.scrollIntoView({ block: "nearest" }); return node; };
const bubble = (text, who) => add(el("div", { className: "bubble " + who, textContent: text }));

let past = { messages: [], reservations: [] };
function openChat() {
  remember("1");
  chat.hidden = false; opener.hidden = true; document.body.classList.add("chatting"); opener.setAttribute("aria-expanded", "true");
  if (!log.childElementCount) {
    bubble("Namaste! Ask me about the house, or tell me your dates and I'll find you a room.", "bot");
    if (past.messages.length || past.reservations.length) {
      for (const m of past.messages) bubble(m.content, m.role === "user" ? "me" : "bot");
      past.reservations.forEach((r) => holdCard(r));
    } else {
      const chips = el("div", { className: "chips" });
      for (const q of ["Can we bring our dog?", "Any rooms free this weekend for 2?", "How do we get there from Delhi?", "Is weekend 2 logon ke liye room milega?"])
        chips.append(el("button", { type: "button", textContent: q, onclick: () => { chips.remove(); send(q); } }));
      add(chips);
    }
  }
  if (matchMedia("(min-width: 481px)").matches) $("#msg").focus();
}
function closeChat() {
  remember("");
  chat.hidden = true; opener.hidden = false; document.body.classList.remove("chatting"); opener.setAttribute("aria-expanded", "false"); opener.focus();
}
opener.onclick = openChat;
$("#close-chat").onclick = closeChat;
chat.addEventListener("keydown", (e) => { if (e.key === "Escape") closeChat(); });

let busy = false;
async function send(text) {
  text = text.trim();
  if (!text || busy) return;
  busy = true; $("#ask button").disabled = true;
  $(".chips")?.remove();
  bubble(text, "me");
  const wait = bubble("", "bot dots");
  try {
    const r = await post("/api/chat", { message: text });
    wait.remove();
    bubble(r.reply, "bot");
    if (r.sources?.length) add(el("div", { className: "src", textContent: "From the brochure: " + r.sources.map((s) => s.split(": ").pop()).join(", ") }));
    if (r.hold) holdCard(r.hold);
    else if (r.availability) availabilityCard(r.availability);
    if (r.hold) drawGrid();
  } catch (e) {
    wait.remove();
    bubble(e.message, "bot");
  } finally {
    busy = false; $("#ask button").disabled = false;
  }
}
$("#ask").onsubmit = (e) => { e.preventDefault(); if (busy) return; const m = $("#msg"); send(m.value); m.value = ""; };

const range = (a, b) => `${day(a)} to ${day(b)}`;
const plural = (n, w) => `${n} ${w}${n === 1 ? "" : "s"}`;

function availabilityCard(a) {
  const card = el("div", { className: "card" }, el("h4", { textContent: "Rooms and totals" }),
    el("div", { className: "dates", textContent: `${range(a.check_in, a.check_out)}, ${plural(a.nights, "night")}, ${plural(a.guests, "guest")}` }));
  const fits = a.room_types.filter((t) => t.fits_party);
  for (const t of fits) card.append(el("div", { className: "opt" },
    el("div", {}, el("div", { textContent: t.name }), el("span", { className: "left", textContent: t.rooms_left ? `${inr(t.total_inr)}, ${t.rooms_left} left` : soldOut(t) })),
    t.rooms_left ? holdButton(t, a) : null));
  if (!fits.length) card.append(el("p", { textContent: "No single room sleeps that many. Try splitting your group across rooms." }));
  add(card);
}
const soldOut = (t) => "Full" + (t.next_free ? `. Free ${range(t.next_free.check_in, t.next_free.check_out)}` : "");

function holdButton(t, a) {
  const b = el("button", { type: "button", className: "primary", textContent: "Hold" });
  b.setAttribute("aria-label", `Hold ${t.name}`);
  b.onclick = async () => {
    b.disabled = true;
    try {
      const h = await post("/api/holds", { room_type: t.slug, check_in: a.check_in, check_out: a.check_out, guests: a.guests });
      openChat(); holdCard(h);
    } catch (e) { openChat(); bubble(e.message, "bot"); }
    b.disabled = false;
    refresh();
  };
  return b;
}

const remember = (open) => { try { sessionStorage.setItem("open", open); } catch { /* storage blocked */ } };
const cards = new Map(); // one card per hold, however many times it is mentioned
function holdCard(h) {
  cards.get(h.id)?.remove();
  const clock = el("span", { className: "clock" });
  const err = el("p", { className: "err", hidden: true });
  err.setAttribute("role", "alert");
  const go = el("button", { className: "primary", textContent: "Confirm booking" });
  const drop = el("button", { type: "button", className: "quiet", textContent: "Release room" });
  const form = el("form", { className: "details" },
    el("label", { textContent: "Name" }, el("input", { name: "name", autocomplete: "name", required: true, maxLength: 80 })),
    el("label", { textContent: "Email" }, el("input", { name: "email", type: "email", autocomplete: "email", required: true, maxLength: 120 })),
    err, go, drop);
  const status = el("p", {}, "Held for you for ", clock);
  const title = el("h4", { textContent: h.room_type });
  const card = el("div", { className: "card hold" }, title,
    el("div", { className: "dates", textContent: `${range(h.check_in, h.check_out)}, ${plural(h.guests, "guest")}, ${inr(h.total_inr)} to pay at the hotel` }),
    status, form);
  cards.set(h.id, card);
  let timer = 0;
  const booked = (r) => { title.textContent = `${r.room_type} booked`; finish(`Your reference is ${r.reference}. Show it at check-in.`); };
  const finish = (text) => { clearInterval(timer); form.remove(); status.textContent = text; card.classList.add("done"); refresh(); };
  if (h.status === "confirmed") return add(card), booked(h);
  const tick = () => {
    const s = Math.floor((new Date(h.expires_at) - Date.now()) / 1000);
    if (s <= 0) return finish("This hold has ended and the room is open to others again.");
    clock.textContent = `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
  };
  timer = setInterval(tick, 1000);
  tick();
  form.onsubmit = async (e) => {
    e.preventDefault();
    go.disabled = true; err.hidden = true;
    try {
      const r = await post(`/api/holds/${h.id}/confirm`, Object.fromEntries(new FormData(form)));
      booked(r);
    } catch (e2) { err.textContent = e2.message; err.hidden = false; go.disabled = false; }
  };
  drop.onclick = async () => {
    try { await api(`/api/holds/${h.id}?session_id=${SID}`, { method: "DELETE" }); finish("Room released."); }
    catch (e2) { err.textContent = e2.message; err.hidden = false; }
  };
  add(card);
}

// ---- rooms and live board ----------------------------------------------
const f = $("#search");
const iso = (d) => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
const plus = (s, n) => { const d = new Date(s + "T00:00:00"); d.setDate(d.getDate() + n); return iso(d); };

async function showRooms() {
  if (!f.check_in.value || !f.check_out.value) return; // dates are not filled in yet
  const q = Object.fromEntries(new FormData(f));
  const list = $("#room-list");
  try {
    const a = await api("/api/availability?" + new URLSearchParams(q));
    $("#rooms-note").textContent = `${range(a.check_in, a.check_out)}, ${plural(a.guests, "guest")}. Breakfast and taxes are included.`;
    list.replaceChildren(...a.room_types.map((t) => {
      const ok = t.rooms_left && t.fits_party;
      return el("article", { className: "room" + (ok ? "" : " off") },
        el("h3", { textContent: t.name }), el("p", { textContent: `${t.summary} Sleeps ${t.max_guests}.` }),
        el("div", { className: "buy" },
          el("div", { className: "price" }, `${inr(t.total_inr)}`,
            el("small", { textContent: !t.fits_party ? `Too small for ${a.guests}` : t.rooms_left ? `${plural(a.nights, "night")}, ${t.rooms_left} left` : soldOut(t) })),
          ok ? holdButton(t, a) : null));
    }));
  } catch (e) { list.replaceChildren(el("p", { className: "err", textContent: e.message })); }
}
f.check_in.onchange = () => {
  if (!f.check_in.value) return;
  f.check_out.min = plus(f.check_in.value, 1);
  if (f.check_out.value <= f.check_in.value) f.check_out.value = plus(f.check_in.value, 2);
};
f.onsubmit = (e) => { e.preventDefault(); showRooms(); $("#rooms").scrollIntoView(); };

const LABEL = { free: "Free", held: "On hold", confirmed: "Booked", blocked: "Closed for repairs" };
async function drawGrid() {
  let g;
  try { g = await api("/api/grid"); } catch { return; }
  const table = $("#grid");
  if (table.dataset.start !== g.nights[0]) {
    table.dataset.start = g.nights[0];
    const head = el("tr", {}, el("th"), ...g.nights.map((n) => {
      const weekend = [5, 6].includes(new Date(n + "T00:00:00").getDay());
      return el("th", { className: weekend ? "we" : "", scope: "col" }, day(n, { weekday: "short" }), el("br"), day(n, { day: "numeric" }));
    }));
    table.replaceChildren(el("thead", {}, head), el("tbody", {}, ...g.rooms.map((r) =>
      el("tr", {}, el("th", { scope: "row" }, el("b", { textContent: r.number }), r.type), ...r.nights.map(() => el("td"))))));
  }
  g.rooms.forEach((r, i) => r.nights.forEach((s, j) => {
    const td = table.tBodies[0].rows[i].cells[j + 1];
    if (td.className === s) return;
    td.className = s;
    td.title = `Room ${r.number}, ${day(g.nights[j])}: ${LABEL[s]}`;
    td.setAttribute("aria-label", LABEL[s]);
  }));
}
const refresh = () => { showRooms(); drawGrid(); };

(async () => {
  if (returning) {
    try {
      past = await post("/api/session", {});
      const open = sessionStorage.getItem("open");
      if (open || past.reservations.some((r) => r.status === "held")) openChat();
    } catch { /* the page still works without the old conversation */ }
  }
  await drawGrid();
  // The hotel's date, not the visitor's: they may be in another time zone.
  const today = $("#grid").dataset.start || iso(new Date());
  f.check_in.min = today; f.check_in.value = plus(today, 3);
  f.check_out.min = plus(today, 4); f.check_out.value = plus(today, 5);
  showRooms();
})();
setInterval(() => { if (!document.hidden) drawGrid(); }, 8000);
