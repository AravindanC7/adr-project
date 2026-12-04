// Presenter panel for the live demo (ADR_DEMO=1, docs/demo.md). Polls the presenter API once a
// second and shows the newest session unless another one is picked. Open it as
// presenter.html#key=<presenter key> (the key is printed on the server console). The key stays
// in the address fragment, so it never reaches the server logs.
"use strict";

const $ = (id) => document.getElementById(id);
const key = new URLSearchParams(location.hash.slice(1)).get("key") || "";
let picked = null;      // session the presenter clicked; null = follow the newest
let thresholds = null;

// Decision while the session is running.
const LABEL = {
  active: "Collecting evidence",
  escalated: "Escalated: harder checks",
  review: "Paused for human review",
  cleared: "Cleared",
};
// Decision once every question is answered (the server's `final`).
const FINAL = {
  review: "Paused for human review",
  cleared: "Finished: cleared",
  undecided: "Finished: no decision (score between the lines)",
};
const SHORT = { active: "active", escalated: "escalated", review: "paused", cleared: "cleared" };

// Plain words for the raw labels the server sends.
const CHECK = {
  canary: "hidden code",
  decoy: "decoy option",
  behaviour: "typing behaviour",
  style: "writing style",
  opinion_trap: "opinion trap",
  glitch_token: "glitch token",
  plain: "no check",
};
const OUTCOME = {
  clean: "no hidden code",
  followed_instruction: "included the hidden code",
  leaked: "mentioned the hidden line",
  paste: "pasted",
  focus_loss: "left the page",
  too_fast: "too fast",
  normal: "normal",
  picked_decoy: "picked the decoy",
  picked_correct: "picked the right answer",
  picked_other: "picked another answer",
  implausible: "implausible",
  contradiction: "contradicts itself",
  plausible: "plausible",
  anomalous: "anomalous",
  high: "AI-like",
  mid: "unsure",
  low: "human-like",
  none: "-",
};
const TYPE = {
  open_text: "open-text",
  mcq: "multiple-choice",
  likert: "agree/disagree",
  ranking: "ranking",
  numeric: "number",
};
const word = (map, raw) => map[raw] || String(raw).replace(/_/g, " ");
const article = (w) => (/^[aeiou]/i.test(w) ? "an" : "a");

class KeyError extends Error {}

async function api(path, method = "GET") {
  const res = await fetch(path, { method, headers: { "X-Presenter-Key": key } });
  if (res.status === 403) throw new KeyError();
  if (!res.ok) throw new Error(`Server error ${res.status}`);
  return res.json();
}

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

function place(score) {
  // Gauge spans 1.5 x the distance between the clear and pause thresholds.
  const lo = thresholds.clear * 1.5, hi = thresholds.review * 1.5;
  return `${Math.max(0, Math.min(100, ((score - lo) / (hi - lo)) * 100))}%`;
}

// Badge class and text for a session: its final state once finished, else its live status.
function badge(s) {
  if (s.final === "undecided") return { cls: "finished", text: "finished" };
  return { cls: s.status, text: SHORT[s.status] || s.status };
}

function drawList(sessions, shown) {
  $("none").hidden = sessions.length > 0;
  $("list").replaceChildren(...sessions.map((s) => {
    const b = badge(s);
    const li = el("li", { className: s.session_id === shown ? "on" : "" },
      el("span", { textContent: `${s.session_id.slice(0, 6)} · ${s.answered}/${s.total}` }),
      el("span", { className: `badge ${b.cls}`, textContent: b.text }));
    li.addEventListener("click", () => { picked = s.session_id; tick(); });
    return li;
  }));
}

// "Cleared at Q4 → reopened at Q5": every change of decision, so nothing flips silently.
function history(timeline) {
  if (!timeline.length) return "";
  return "History: " + timeline.map((t) => {
    const what = t.from === "cleared" && t.to !== "review" ? `reopened (${SHORT[t.to]})` : SHORT[t.to];
    return `${what} at Q${t.question}`;
  }).join(" → ");
}

function drawDetail(d) {
  $("detail").hidden = false;
  const b = badge(d);
  $("decision").replaceChildren(el("span", { className: `badge ${b.cls}`, textContent: b.text }),
    ` ${d.final ? FINAL[d.final] : LABEL[d.status] || d.status}`);
  $("history").textContent = history(d.timeline);
  $("history").hidden = !d.timeline.length;
  $("mark-clear").style.left = place(thresholds.clear);
  // null when escalation can't happen (its line would sit at or past the pause line)
  $("mark-escalate").hidden = thresholds.escalate === null;
  if (thresholds.escalate !== null) $("mark-escalate").style.left = place(thresholds.escalate);
  $("mark-review").style.left = place(thresholds.review);
  $("dot").style.left = place(d.score);
  $("dot").title = `score ${d.score}`;
  if (d.showing_now) {
    const type = word(TYPE, d.showing_now.item_type);
    const why = d.candidates.length ? ` (router's top picks: ${d.candidates.map((c) => word(CHECK, c.mechanism)).join(", ")})` : "";
    $("now").textContent = `Showing now: ${word(CHECK, d.showing_now.check)} on ${article(type)} ${type} question${why}.`;
  } else {
    $("now").textContent = d.final === "review"
      ? "Session stopped early: paused for review."
      : `Session finished, score ${d.score.toFixed(2)}.`;
  }
  let last = "active";
  $("steps").replaceChildren(...d.steps.map((s) => {
    const changed = s.status !== last;
    last = s.status;
    return el("tr", {},
      el("td", { textContent: s.question }),
      el("td", { textContent: word(TYPE, s.item_type) }),
      el("td", { textContent: word(CHECK, s.check) }),
      el("td", { textContent: word(OUTCOME, s.outcome) }),
      el("td", { className: `num ${s.delta > 0 ? "up" : s.delta < 0 ? "down" : ""}`, textContent: (s.delta > 0 ? "+" : "") + s.delta.toFixed(2) }),
      el("td", { className: "num", textContent: s.score.toFixed(2) }),
      el("td", {}, changed ? el("span", { className: `badge ${s.status}`, textContent: SHORT[s.status] || s.status }) : ""));
  }));
}

function showKeyProblem(on) {
  $("keyerr").hidden = !on;
  $("main").hidden = on;
  $("reset").hidden = on;
}

async function tick() {
  try {
    const all = await api("/presenter/api/sessions");
    showKeyProblem(false);
    thresholds = all.thresholds;
    $("synthetic").hidden = !/synthetic/i.test(String(all.map.version));
    // The prototype label names the textbook pause line; say so if the server runs another one.
    if (Math.abs(thresholds.review - 4.554) > 0.01) {
      $("prototype").textContent = `Prototype: scores decoy + canary + behaviour only, pause line ${thresholds.review} (not the textbook 4.55). Evaluated results: see replay.`;
    }
    const r = all.router || { threshold: "nominal Wald A" };
    const inUse = r.run_id ? `frozen router ${r.run_id} at ${r.threshold}` : `router: ${r.threshold}`;
    const esc = thresholds.escalate === null ? "escalate n/a" : `escalate at ${thresholds.escalate}`;
    $("map").textContent = `${inUse} · map ${all.map.version} · pause at ${thresholds.review} · ${esc} · clear at ${thresholds.clear}`;
    if (picked && !all.sessions.some((s) => s.session_id === picked)) picked = null;
    const shown = picked || (all.sessions[0] && all.sessions[0].session_id);
    drawList(all.sessions, shown);
    if (shown) drawDetail(await api(`/presenter/api/session/${shown}`));
    else $("detail").hidden = true;
    $("err").textContent = "";
  } catch (e) {
    if (e instanceof KeyError) showKeyProblem(true);
    else if (e instanceof TypeError) $("err").textContent = "Can't reach the server. Is the terminal still open?";
    else $("err").textContent = e.message;
  }
}

// Two clicks, no pop-up: the first arms the button for 4 seconds, the second resets.
let armed = null;
function disarm() {
  clearTimeout(armed);
  armed = null;
  $("reset").textContent = "Reset demo";
  $("reset").classList.remove("armed");
}
$("reset").addEventListener("click", async () => {
  if (!armed) {
    $("reset").textContent = "Click again to clear every session";
    $("reset").classList.add("armed");
    armed = setTimeout(disarm, 4000);
    return;
  }
  disarm();
  try {
    await api("/presenter/api/reset", "POST");
    picked = null;
    tick();
  } catch (e) {
    if (e instanceof KeyError) showKeyProblem(true);
    else $("err").textContent = e.message;
  }
});

// The key is read once at load: pasting a fixed link into the same tab only changes the hash.
window.addEventListener("hashchange", () => location.reload());

tick();
setInterval(tick, 1000);
