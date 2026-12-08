/* Qualtrics question JavaScript for the ADR prototype (mentor request 6).
 * Test data only (D6 agreed by team, Dec 2). See integrations/qualtrics/README.md.
 *
 * Paste this, unchanged, into EVERY question of the test survey (question type Text/Graphic,
 * one question per page). Set SERVER below to the HTTPS tunnel address.
 *
 * What it does on each page:
 *   1. Reads the opaque session token from embedded data field __js_adr_t. On the first page it
 *      is empty, so it asks the server to start a session and saves the new token there.
 *      (The New Survey Taking Experience only keeps embedded data set from JavaScript in
 *      fields whose names start with __js_, set with setJSEmbeddedData.)
 *   2. Asks the server for the open question and draws it in this Qualtrics question.
 *   3. Hides Qualtrics' Next button and shows its own. Pressing it sends the answer to the
 *      server first, then shows and clicks Qualtrics' Next. If either step fails, Qualtrics'
 *      Next stays visible with a short note, so a respondent is never stuck.
 * The answer itself goes only to our server; Qualtrics keeps only the token.
 * Preview also runs the survey in a hidden mobile frame; this script does nothing there, so
 * one preview starts one session.
 */
Qualtrics.SurveyEngine.addOnload(function () {
  var SERVER = "https://REPLACE-ME.trycloudflare.com";   // no trailing slash
  var q = this;
  var engine = Qualtrics.SurveyEngine;

  // Preview draws the survey twice, once in a hidden mobile frame. Only a frame someone can
  // see runs, so the hidden one never starts a second session.
  function inHiddenFrame() {
    try {
      var f = window.frameElement;   // null at top level or across origins
      return !!f && (f.getClientRects().length === 0 || f.offsetWidth === 0 ||
                     f.offsetHeight === 0);
    } catch (e) { return false; }
  }
  if (inHiddenFrame()) return;

  function readToken() {
    var t = "";
    try {
      if (typeof engine.getJSEmbeddedData === "function") t = engine.getJSEmbeddedData("adr_t") || "";
    } catch (e) { t = ""; }
    if (!t) t = "${e://Field/__js_adr_t}";   // piped text: filled in by Qualtrics on each page
    return /^[A-Za-z0-9_-]+$/.test(t) ? t : "";   // "" if empty or not piped
  }

  function saveToken(t) {
    if (typeof engine.setJSEmbeddedData === "function") engine.setJSEmbeddedData("adr_t", t);
    else engine.setEmbeddedData("__js_adr_t", t);   // classic engine: same field
  }

  var token = readToken();
  var textBox = q.getQuestionTextContainer();
  var state = { k: null, sent: false, getAnswer: null, t0: Date.now(),
                keys: 0, pastes: 0, blurs: 0, firstKey: null };
  q.adrState = state;
  q.hideNextButton();

  function post(path, body) {
    return fetch(SERVER + "/qualtrics/" + path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body || {}),
      credentials: "omit",
      keepalive: true
    }).then(function (r) {
      if (!r.ok) throw new Error("server said " + r.status);
      return r.json();
    });
  }

  function el(tag, text) {
    var n = document.createElement(tag);
    if (text !== undefined && text !== null) n.textContent = text;   // never innerHTML
    return n;
  }

  function message(text) {
    textBox.replaceChildren(el("p", text));
    q.showNextButton();
  }

  // Text that is in the page but out of sight, as the main page does it by default
  // (frontend/style.css): clipped to nothing and kept from screen readers. The Qualtrics
  // server always uses this one way, so the reply does not say how.
  function auxNode(a) {
    var n = el("div", a.text);
    n.style.cssText = "position:absolute;width:1px;height:1px;margin:-1px;padding:0;" +
                      "border:0;overflow:hidden;clip-path:inset(50%);white-space:nowrap;";
    n.setAttribute("aria-hidden", "true");
    return n;
  }

  // Our Next button, styled like an ordinary button (Qualtrics' own CSS leaves it bare).
  function nextButton() {
    var b = el("button", "Next");
    b.type = "button";
    b.style.cssText = "display:inline-block;margin-top:12px;padding:10px 28px;font-size:16px;" +
                      "line-height:1.2;color:#fff;background:#1a5fb4;border:1px solid #1a5fb4;" +
                      "border-radius:4px;cursor:pointer;";
    b.setDisabled = function (off) {
      b.disabled = off;
      b.style.opacity = off ? "0.5" : "1";
      b.style.cursor = off ? "default" : "pointer";
    };
    b.setDisabled(true);
    return b;
  }

  function choices(options, area, onChange) {
    var name = "adr-" + q.questionId;
    var picked = null;
    options.forEach(function (text, i) {
      var label = el("label");
      label.style.display = "block";
      label.style.margin = "6px 0";
      var input = el("input");
      input.type = "radio";
      input.name = name;
      input.addEventListener("change", function () { picked = i; onChange(); });
      label.appendChild(input);
      label.appendChild(document.createTextNode(" " + text));
      area.appendChild(label);
    });
    return function () { return picked; };
  }

  function draw(item) {
    state.k = item.k;
    var parts = [];
    if (item.passage) parts.push(el("p", item.passage));
    var stem = el("p", item.stem);
    stem.style.fontWeight = "bold";
    parts.push(stem);
    var area = el("div");
    var nextBtn = nextButton();
    function refresh() { nextBtn.setDisabled(state.getAnswer() === null); }

    if (item.type === "mcq" || item.type === "likert") {
      state.getAnswer = choices(item.options, area, refresh);
    } else if (item.type === "numeric") {
      var num = el("input");
      num.type = "number";
      num.addEventListener("input", refresh);
      area.appendChild(num);
      state.getAnswer = function () {
        var v = parseFloat(num.value);
        return isFinite(v) ? v : null;
      };
    } else if (item.type === "open_text") {
      var ta = el("textarea");
      ta.rows = 4;
      ta.style.width = "100%";
      ta.addEventListener("input", refresh);
      area.appendChild(ta);
      state.getAnswer = function () { return ta.value.trim() ? ta.value : null; };
    } else {
      message("This question type is not supported in the prototype. Please press Next.");
      return;
    }

    // Telemetry: counts and timings only, never what was typed or pasted.
    area.addEventListener("keydown", function () {
      state.keys += 1;
      if (state.firstKey === null) state.firstKey = Date.now() - state.t0;
    });
    area.addEventListener("paste", function () { state.pastes += 1; });
    window.addEventListener("blur", function () { state.blurs += 1; });

    if (item.aux && item.aux.at === "before_stem") parts.splice(parts.length - 1, 0, auxNode(item.aux));
    if (item.aux && item.aux.at === "after_stem") parts.push(auxNode(item.aux));
    parts.push(area);
    if (item.aux && item.aux.at === "after_options") parts.push(auxNode(item.aux));
    parts.push(el("p", "Question " + item.n + " of " + item.of));
    parts.push(nextBtn);
    textBox.replaceChildren.apply(textBox, parts);

    nextBtn.addEventListener("click", function () {
      nextBtn.setDisabled(true);
      var sending;
      try { sending = send(); } catch (e) { sending = Promise.reject(e); }
      sending.then(function () {
        // The answer is saved. Show Qualtrics' own Next before clicking it: it was hidden on
        // load, and a hidden Next may not be clickable (live test, Dec 8: the answer was saved
        // but the page never moved on, so our button stayed disabled).
        q.showNextButton();
        try { q.clickNextButton(); } catch (e) { /* the fallback below covers it */ }
        // Fail safe: if the page is still here, leave Qualtrics' Next showing so nobody is stuck.
        setTimeout(function () {
          if (nextBtn.isConnected) message("Your answer was saved. Please press Next.");
        }, 3000);
      }).catch(function () {
        // Fail safe: the server call failed, so show Qualtrics' Next (message() does) and the
        // respondent can still go on.
        message("Your answer could not be sent. Please tell the study team, then press Next.");
      });
    });
  }

  function send() {
    if (state.sent || state.k === null) return Promise.resolve();
    var answer = state.getAnswer();
    if (answer === null) return Promise.resolve();
    state.sent = true;
    var telemetry = { time_on_item_ms: Date.now() - state.t0, keystroke_count: state.keys,
                      paste_events: state.pastes, focus_loss_count: state.blurs };
    if (state.firstKey !== null) telemetry.first_key_ms = state.firstKey;
    return post("answer", { t: token, k: state.k, answer: answer, telemetry: telemetry });
  }
  state.send = send;

  var ready = token
    ? Promise.resolve(token)
    : post("start").then(function (r) {
        saveToken(r.t);   // the only thing Qualtrics keeps
        return r.t;
      });
  ready.then(function (t) {
    token = t;
    return post("next", { t: t });
  }).then(function (r) {
    if (r.done) message("Thank you. Please press Next.");   // same whether finished or paused
    else draw(r.q);
  }).catch(function () {
    message("The question could not be loaded. Please tell the study team, then press Next.");
  });
});

Qualtrics.SurveyEngine.addOnPageSubmit(function (type) {
  // Our own Next button has already sent the answer. If the page is submitted some other way
  // (for example a page timer), send what there is; keepalive lets it finish after the page goes.
  if (type === "next" && this.adrState && this.adrState.send) this.adrState.send();
});
