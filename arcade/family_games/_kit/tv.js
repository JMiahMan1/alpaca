/* The phone's "Show on a TV" sheet, the same in every game that has a TV page.
   Screens are found by Jarvis (Google Cast, LG, Samsung, Android TV, Roku); nothing here names a device.
   Inside the Jarvis app a request goes through the app, which knows who is asking; elsewhere through the
   games server. Added to a game's page by family.build_html when the page calls FamilyKit.tvSheet. */
(function () {
  "use strict";
  const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const CSS = `
    .fk-tv { position: fixed; inset: 0; z-index: 90; display: none; align-items: flex-end; justify-content: center; background: rgba(10, 6, 20, .66); }
    .fk-tv.on { display: flex; }
    .fk-tv-body { width: 100%; max-width: 520px; max-height: 88vh; overflow-y: auto; box-sizing: border-box; padding: 18px 16px calc(18px + env(safe-area-inset-bottom));
      border-radius: 22px 22px 0 0; background: #fff; color: #1f1a2e; font: 600 15px/1.4 system-ui, -apple-system, Roboto, sans-serif; text-align: left; }
    .fk-tv-body h2 { margin: 0 0 6px; font-size: 21px; }
    .fk-tv-body p { margin: 0 0 12px; color: #4b4560; overflow-wrap: anywhere; }
    .fk-tv-body button { font: inherit; font-weight: 800; min-height: 48px; border-radius: 14px; border: 0; padding: 10px 14px; background: #ece8f7; color: #1f1a2e; cursor: pointer; }
    .fk-tv-body button:disabled { opacity: .6; }
    .fk-tv-body .fk-tv-item { display: flex; align-items: center; gap: 12px; width: 100%; margin-bottom: 8px; text-align: left; border: 2px solid transparent; }
    .fk-tv-body .fk-tv-item.live { border-color: #1a9c5b; background: #e2f6ea; }
    .fk-tv-item span { font-size: 24px; }
    .fk-tv-item b { display: block; overflow-wrap: anywhere; }
    .fk-tv-item small { font-size: 13px; font-weight: 600; color: #4b4560; }
    .fk-tv-say { padding: 10px 12px; margin-bottom: 10px; border-radius: 12px; background: #f1eefa; }
    .fk-tv-say.ok { background: #e2f6ea; } .fk-tv-say.error { background: #fde8e6; }
    .fk-tv-row { display: flex; gap: 10px; margin-top: 12px; } .fk-tv-row button { flex: 1; }
    .fk-tv-row .fk-tv-done { background: #5b35c9; color: #fff; }`;

  /* game: "party" | "jubilee" | "checkers" (the server's name for it); stage: its TV page's address part;
     what: what the TV shows ("game", "board"); about: one sentence; code() and player(): who asks;
     changed(screen): called when a TV got it or lost it. */
  window.FamilyKit.tvSheet = function (cfg) {
    const box = document.createElement("div");
    box.className = "fk-tv";
    box.innerHTML = `<style>${CSS}</style><div class="fk-tv-body" role="dialog" aria-label="Show on a TV"></div>`;
    document.body.appendChild(box);
    const body = box.lastElementChild;
    let screens = [], loading = false, problem = "", busy = "", stopping = false, active = null, say = null, relay = false, timer = 0;

    const toApp = (message) => {
      try { if (window.parent && window.parent !== window) window.parent.postMessage(Object.assign({ source: "arcade-game" }, message), "*"); } catch (_) { /* no app around us */ }
    };
    const merge = (list) => {
      const byId = new Map(screens.map((t) => [t.id, t]));
      (list || []).forEach((t) => { if (t && t.id) byId.set(t.id, t); });
      screens = Array.from(byId.values()).filter((t) => t.display !== "none");
    };
    const isOpen = () => box.classList.contains("on");
    const close = () => box.classList.remove("on");

    function draw() {
      if (!isOpen()) return;
      let list;
      if (screens.length) {
        list = screens.map((t) => {
          const live = active && active.id === t.id;
          const how = (t.display === "video" ? "Live video, a few seconds behind" : `Live ${cfg.what}`)
            + (t.state === "off" ? ". Off, will wake it" : t.state === "unavailable" ? ". May be offline" : "");
          return `<button type="button" class="fk-tv-item${live ? " live" : ""}" data-screen="${esc(t.id)}"${busy ? " disabled" : ""}>
            <span>${busy === t.id ? "⏳" : live ? "📡" : "📺"}</span><div><b>${esc(t.name)}</b><small>${esc(how)}</small></div></button>`;
        }).join("");
      } else if (loading) {
        list = '<div class="fk-tv-say">🔎 Looking for TVs in your home</div>';
      } else {
        // A missing server setting means nothing to a player: say what it means for them.
        const why = /_URL|_SECRET|unavailable/.test(problem) ? "This games server cannot reach the TVs." : problem;
        list = `<div class="fk-tv-say error">No TVs found. ${esc(why)}</div>`;
      }
      body.innerHTML = `<h2>📺 Show on a TV</h2><p>${esc(cfg.about)}</p>
        ${say ? `<div class="fk-tv-say ${say.kind}">${esc(say.text)}</div>` : ""}${list}
        ${active ? `<button type="button" data-tv="stop" style="width:100%">Take it off ${esc(active.name)}</button>` : ""}
        <p style="margin-top:12px">Another screen, here or anywhere else? Open <b>${esc(location.host + cfg.stage + encodeURIComponent(cfg.code()))}</b> in its web browser.</p>
        <div class="fk-tv-row"><button type="button" data-tv="again"${loading ? " disabled" : ""}>${loading ? "Searching" : "↻ Search again"}</button>
        <button type="button" class="fk-tv-done" data-tv="done">Done</button></div>`;
    }
    function load(refresh) {
      loading = true;
      problem = "";
      draw();
      const q = new URLSearchParams({ code: cfg.code(), player_id: cfg.player() || "" });
      if (refresh) q.set("refresh", "1");
      fetch(`/api/${cfg.game}/tvs?${q}`).then((r) => r.json()).then((d) => {
        if (d && Array.isArray(d.tvs)) merge(d.tvs);
        if (d && d.success === false && !relay) problem = d.error || "";
      }).catch(() => { problem = "The games server did not answer."; }).then(() => { loading = false; draw(); });
      toApp({ type: "list-tvs", payload: { refresh: !!refresh } });
    }
    function send(t, stop) {
      if (!t || busy || !cfg.code()) return;
      busy = t.id;
      stopping = stop;
      say = { kind: "", text: stop ? `Taking the ${cfg.what} off ${t.name}` : `Opening the ${cfg.what} on ${t.name}. A sleeping TV can take a few seconds.` };
      draw();
      const payload = { screen_id: t.id, room_code: cfg.code(), stop, player_id: cfg.player() || "", game: cfg.slug };
      if (relay) {
        toApp({ type: "cast", payload });
        clearTimeout(timer);
        timer = setTimeout(() => result({ success: false, error: "Jarvis did not answer. Try again." }), 100000);
        return;
      }
      fetch(`/api/${cfg.game}/cast`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) })
        .then((r) => r.json()).then(result).catch(() => result({ success: false, error: "The games server did not answer." }));
    }
    function result(res) {
      clearTimeout(timer);
      const t = screens.find((s) => s.id === busy), tries = (res && res.attempts) || [];
      busy = "";
      if (!res || !res.success) {
        say = { kind: "error", text: (res && res.error) || (tries.length && tries[tries.length - 1].detail) || "The TV did not respond." };
      } else if (stopping) {
        active = null;
        say = { kind: "ok", text: "The TV is free again." };
      } else {
        active = (res.screen && res.screen.id ? res.screen : t) || active;
        const name = (active && active.name) || "The TV";
        say = { kind: "ok", text: res.display === "video" ? `${name} shows a live video of the ${cfg.what}, a few seconds behind.`
          : res.verified ? `${name} shows the ${cfg.what}!` : `Sent to ${name}. If it does not appear, wake the TV and try again.` };
      }
      draw();
      if (cfg.changed) cfg.changed(active);
    }
    box.addEventListener("click", (e) => {
      if (e.target === box) { close(); return; }
      const b = e.target.closest("button");
      if (!b) return;
      const what = b.getAttribute("data-tv"), id = b.getAttribute("data-screen");
      if (id) send(screens.find((s) => s.id === id), false);
      else if (what === "stop") send(active, true);
      else if (what === "again") load(true);
      else close();
    });
    window.addEventListener("message", (event) => {
      const msg = event.data;
      if (!msg || msg.source !== "arcade-host") return;
      if (msg.type === "tvs" && Array.isArray(msg.tvs)) {
        if (msg.available !== false) relay = true;
        merge(msg.tvs);
        draw();
      } else if (msg.type === "cast-status" && msg.result) result(msg.result);
    });
    return {
      open() { if (!cfg.code()) return; box.classList.add("on"); draw(); if (!screens.length) load(false); },
      close,
      release() { if (active) send(active, true); },  // the game is over: free the TV
      get active() { return active; },
    };
  };

  /* The game this phone wants to join has begun: "Were you playing?" with the names whose seat waits.
     res: the server's answer; join(seat): asks again for that seat and returns the server's next answer
     (seat undefined: only looks again, for somebody who switched phones a moment ago);
     icon(token): the piece's picture; done(why): the person goes back; fresh(): joins as somebody new, where
     a game takes late players. True when there was something to show. */
  window.FamilyKit.comeBack = function (res, cfg) {
    if (!res || !res.begun) return false;
    const box = document.createElement("div");
    box.className = "fk-tv on";
    box.innerHTML = `<style>${CSS}</style><div class="fk-tv-body" role="dialog" aria-label="Come back to your game"></div>`;
    document.body.appendChild(box);
    let away = res.away || [], busy = false, timer = 0, note = "";
    const end = () => { clearInterval(timer); box.remove(); };
    function draw() {
      box.lastElementChild.innerHTML = `<h2>This game has begun</h2>
        <p>${away.length ? "Were you playing? Tap your name to take your seat again." : "Everybody is connected. Changed to this phone just now? Your name shows up here within two minutes, once the other phone is off."}</p>
        ${note ? `<div class="fk-tv-say error">${esc(note)}</div>` : ""}
        ${away.map((p) => `<button type="button" class="fk-tv-item" data-seat="${esc(p.seat)}"${busy ? " disabled" : ""}><span>${esc((cfg.icon && cfg.icon(p.token)) || "🙋")}</span><div><b>${esc(p.name)}</b><small>That is me</small></div></button>`).join("")}
        <div class="fk-tv-row">${cfg.fresh ? '<button type="button" data-seat="new">I am new here</button>' : ""}<button type="button" class="fk-tv-done" data-seat="">Not now</button></div>`;
    }
    async function ask(seat) {
      if (busy) return;
      busy = true;
      let out = null;
      try { out = await cfg.join(seat); } catch (_) { /* no connection: the next look may do */ }
      busy = false;
      if (!box.isConnected) return;
      if (out && out.success) { end(); return; }
      if (seat !== undefined) note = out && out.begun ? "Somebody is in that seat." : (out && out.error) || "No connection. Try again.";
      if (out && out.begun) away = out.away || [];
      else if (out && out.error && seat === undefined) { end(); cfg.done(out.error); return; }
      draw();
    }
    box.addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (!b) return;
      const seat = b.getAttribute("data-seat");
      if (seat === "new") { end(); cfg.fresh(); } else if (seat) { note = ""; ask(seat); draw(); } else { end(); cfg.done(""); }
    });
    timer = setInterval(() => ask(undefined), 5000);
    draw();
    return true;
  };
})();
