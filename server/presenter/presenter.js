// Presenter panel for the live demo (ADR_DEMO=1, docs/demo.md). Polls the presenter API once a
// second and shows the newest session unless another one is picked. Open it as
// presenter.html#key=<presenter key> (the key is printed on the server console). The key stays
// in the address fragment, so it never reaches the server logs.
"use strict";

const $ = (id) => document.getElementById(id);
const key = new URLSearchParams(location.hash.slice(1)).get("key") || "";
let picked = null;      // session the presenter clicked; null = follow the newest
let thresholds = null;

const LABEL = {
  active: "Collecting evidence",
  escalated: "Escalated: harder checks",
  review: "Paused for human review",
  cleared: "Cleared",
};

async function api(path, method = "GET") {
  const res = await fetch(path, { method, headers: { "X-Presenter-Key": key } });
  if (!res.ok) throw new Error(res.status === 403 ? "Wrong or missing presenter key (add #key=... to the address)." : `Server error ${res.status}`);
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

function drawList(sessions, shown) {
  $("none").hidden = sessions.length > 0;
  $("list").replaceChildren(...sessions.map((s) => {
    const li = el("li", { className: s.session_id === shown ? "on" : "" },
      el("span", { textContent: `${s.session_id.slice(0, 6)} · ${s.answered}/${s.total}` }),
      el("span", { className: `badge ${s.status}`, textContent: s.status }));
    li.addEventListener("click", () => { picked = s.session_id; tick(); });
    return li;
  }));
}

function drawDetail(d) {
  $("detail").hidden = false;
  $("decision").replaceChildren(el("span", { className: `badge ${d.status}`, textContent: d.status }),
    ` ${LABEL[d.status] || d.status}`);
  $("mark-clear").style.left = place(thresholds.clear);
  $("mark-review").style.left = place(thresholds.review);
  $("dot").style.left = place(d.score);
  $("dot").title = `score ${d.score}`;
  if (d.showing_now) {
    const why = d.candidates.length ? ` (router's top picks: ${d.candidates.map((c) => c.mechanism).join(", ")})` : "";
    $("now").textContent = `Showing now: ${d.showing_now.check} on a ${d.showing_now.item_type} question${why}.`;
  } else {
    $("now").textContent = d.status === "review" ? "Session stopped: paused for review." : "Session finished.";
  }
  $("steps").replaceChildren(...d.steps.map((s) => el("tr", {},
    el("td", { textContent: s.question }),
    el("td", { textContent: s.item_type }),
    el("td", { textContent: s.check }),
    el("td", { textContent: s.outcome }),
    el("td", { className: `num ${s.delta > 0 ? "up" : s.delta < 0 ? "down" : ""}`, textContent: (s.delta > 0 ? "+" : "") + s.delta.toFixed(2) }),
    el("td", { className: "num", textContent: s.score.toFixed(2) }))));
}

async function tick() {
  try {
    const all = await api("/presenter/api/sessions");
    thresholds = all.thresholds;
    $("map").textContent = `map ${all.map.version} · pause at ${thresholds.review} · clear at ${thresholds.clear}`;
    if (picked && !all.sessions.some((s) => s.session_id === picked)) picked = null;
    const shown = picked || (all.sessions[0] && all.sessions[0].session_id);
    drawList(all.sessions, shown);
    if (shown) drawDetail(await api(`/presenter/api/session/${shown}`));
    else $("detail").hidden = true;
    $("err").textContent = "";
  } catch (e) {
    $("err").textContent = e.message;
  }
}

$("reset").addEventListener("click", async () => {
  if (!confirm("Clear every demo session and start fresh?")) return;
  try {
    await api("/presenter/api/reset", "POST");
    picked = null;
    tick();
  } catch (e) {
    $("err").textContent = e.message;
  }
});

tick();
setInterval(tick, 1000);
