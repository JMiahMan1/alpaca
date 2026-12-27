/* What every TV page of the family games shares: Jubilee, Parable Party, Checkers and the TV home.
   LG (webOS), Samsung (Tizen), Android and Google TV run it in their own browser or in our app; a Roku
   has no browser and gets it as live video. So: ES5, XHR and flexbox only (TV browsers are years behind
   phones), nothing that needs the home network, and every remote's keys under one name. */
(function () {
  "use strict";
  var ua = navigator.userAgent || "", root = document.documentElement;
  var S = window.TVStage = {};

  /* ---------- which screen is this ---------- */
  function param(name) { var m = new RegExp("[?&]" + name + "=([01])").exec(location.search); return m ? m[1] === "1" : null; }
  S.isTv = /Web0S|webOS|Tizen|SMART-TV|SmartTV|NetCast|HbbTV|CrKey|AFT[A-Z]|BRAVIA|Android TV|GoogleTV/i.test(ua);
  /* Rendered into a video for a TV without a browser: seconds behind, no sound, no remote. */
  S.streamed = /HeadlessChrome/.test(ua);
  S.inApp = window.parent !== window;
  S.reducedMotion = !!(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);
  /* "lite": the light look for any TV. "lowfx": LG paints an old Chromium on a slow processor, so 3D,
     filters and blurred shadows crawl there. ?lite= and ?lowfx= force either. */
  if (param("lite") === null ? S.isTv : param("lite")) root.className += " lite";
  if (param("lowfx") === null ? /Web0S|webOS|NetCast/i.test(ua) : param("lowfx")) root.className += " lowfx";

  /* ---------- fit any screen ----------
     A stage is drawn on a 17.778 x 10 rem frame (16:9); 1rem is set so all of it shows. A 4:3 or upright
     screen gets bars instead of another layout. It fits what the screen shows, not the page: a Cast
     receiver can lay a page out larger than its picture, and the edges went missing. */
  var fitted = [];
  function fit() {
    var w = window.innerWidth || 1920, h = window.innerHeight || 1080;
    var sw = (window.screen && screen.width) || 0, sh = (window.screen && screen.height) || 0, i;
    if (sw > 0 && sw < w) w = sw;
    if (sh > 0 && sh < h) h = sh;
    root.style.fontSize = Math.min(h * 0.1, w / 17.778) + "px";
    for (i = 0; i < fitted.length; i++) fitted[i]();
  }
  S.onFit = function (fn) { fitted.push(fn); };
  window.addEventListener("resize", fit);
  fit();

  /* ---------- text and network ---------- */
  S.$ = function (id) { return document.getElementById(id); };
  S.esc = function (s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  };
  /* cb(data or null, status); status 0 = nobody answered. */
  S.xhr = function (method, url, body, cb, binary) {
    var r = new XMLHttpRequest();
    r.open(method, url, true);
    if (binary) r.responseType = "blob";
    if (body) r.setRequestHeader("Content-Type", "application/json");
    r.timeout = binary ? 60000 : 8000;
    r.onload = function () {
      var d = null;
      if (binary) { cb(r.status === 200 ? r.response : null, r.status); return; }
      try { d = JSON.parse(r.responseText); } catch (e) { /* not ours */ }
      cb(d, r.status);
    };
    r.onerror = r.ontimeout = function () { cb(null, 0); };
    r.send(body ? JSON.stringify(body) : null);
  };

  /* The room's clock as this screen sees it: the offset of the quickest recent answers, so what the server
     says happens "at" a moment happens at that moment on every screen. */
  var seen = [];
  S.clock = {
    note: function (serverTime, sent) {
      var got = Date.now();
      if (!serverTime) return;
      seen.push({ rtt: got - sent, off: serverTime * 1000 - (sent + got) / 2 });
      if (seen.length > 30) seen.shift();
    },
    /* A server moment on performance.now()'s scale (now, when no answer has come yet). */
    at: function (serverSeconds) {
      if (!seen.length || !serverSeconds) return performance.now();
      var best = seen.reduce(function (a, b) { return b.rtt < a.rtt ? b : a; });
      return performance.now() + serverSeconds * 1000 - best.off - Date.now();
    }
  };

  /* Told at once: the server answers when something in the room changed, so the TV and every phone show
     it together instead of each finding out at its next look. A newer watch ends the one before. */
  var watch = 0;
  S.watch = function (game, code, changed) {
    var me = ++watch, rev = "";
    (function ask() {
      var r = new XMLHttpRequest(), sent = new Date().getTime();
      function again(ms) { if (me === watch) setTimeout(ask, ms); }
      r.open("GET", "/api/" + game + "/rooms/" + encodeURIComponent(code) + "/changes?since=" + rev, true);
      r.timeout = 40000;
      r.onload = function () {
        var d = null, old = rev;
        try { d = JSON.parse(r.responseText); } catch (e) { /* not ours */ }
        if (me !== watch) return;
        if (!d || !d.rev) { again(4000); return; }
        rev = d.rev;
        if (old && old !== rev) changed();
        again(new Date().getTime() - sent < 100 ? 100 : 0);
      };
      r.onerror = r.ontimeout = function () { again(4000); };
      r.send();
    })();
  };

  /* ---------- the show: things that fly, burst and pop ----------
     One layer over the game; every piece is its own small layer and only its transform and opacity move. */
  function showLayer() {
    var l = document.getElementById("tv-show");
    if (!l) {
      l = document.createElement("div"); l.id = "tv-show";
      l.style.cssText = "position:fixed;left:0;top:0;right:0;bottom:0;z-index:30;pointer-events:none;overflow:hidden";
      document.body.appendChild(l);
    }
    return l;
  }
  function centre(at) {
    if (at && at.getBoundingClientRect) { var r = at.getBoundingClientRect(); return { x: r.left + r.width / 2, y: r.top + r.height / 2 }; }
    return at;
  }
  function piece(css, html) {
    var e = document.createElement("div");
    e.style.cssText = "position:absolute;left:0;top:0;will-change:transform,opacity;" + css;
    if (html) e.innerHTML = html;
    showLayer().appendChild(e);
    return e;
  }
  function run(e, frames, opts) {
    opts.fill = "both";
    var a = e.animate(frames, opts);
    a.onfinish = function () { if (e.parentNode) e.parentNode.removeChild(e); };
  }
  S.canShow = function () { return !S.reducedMotion && !S.streamed && !!document.body.animate && document.getElementsByTagName("*").length < 6000; };
  /* Coins from one place to another in an arc: opts { count, delay, each(i), done } */
  S.coins = function (from, to, opts) {
    opts = opts || {};
    var a = centre(from), b = centre(to), n = Math.max(3, Math.min(12, opts.count || 7)), u = window.innerHeight / 100, i;
    if (!a || !b) return;
    if (!S.canShow()) { if (opts.done) opts.done(); return; }
    for (i = 0; i < n; i++) {
      var size = 4.2 * u, e = piece("width:" + size + "px;height:" + size + "px;border-radius:50%;box-sizing:border-box;background:#ffc83d;border:" + 0.55 * u + "px solid #b7791f;box-shadow:inset 0 0 0 " + 0.35 * u + "px #ffe88a");
      var sx = a.x - size / 2 + (Math.random() - 0.5) * 9 * u, sy = a.y - size / 2 + (Math.random() - 0.5) * 6 * u, ex = b.x - size / 2, ey = b.y - size / 2;
      var mx = (sx + ex) / 2 + (Math.random() - 0.5) * 16 * u, my = Math.min(sy, ey) - (10 + Math.random() * 10) * u;
      function t(x, y, s) { return "translate(" + x.toFixed(1) + "px," + y.toFixed(1) + "px) scale(" + s + ")"; }
      run(e, [{ transform: t(sx, sy, 0), opacity: 1, easing: "ease-out" }, { transform: t(sx, sy - 3 * u, 1.1), opacity: 1, offset: 0.18, easing: "ease-in-out" },
        { transform: t(mx, Math.max(2 * u, my), 1.15), opacity: 1, offset: 0.6, easing: "ease-in" }, { transform: t(ex, ey, 0.6), opacity: 1 }],
        { duration: 760, delay: (opts.delay || 0) + i * 55 });
      if (opts.each) setTimeout(opts.each, (opts.delay || 0) + i * 55 + 740, i);
    }
    if (opts.done) setTimeout(opts.done, (opts.delay || 0) + 760);
  };
  /* Paper streamers from a point: opts { count, colors, power } */
  S.confetti = function (at, opts) {
    opts = opts || {};
    if (!S.canShow()) return;
    var p = centre(at), u = window.innerHeight / 100, n = opts.count || (S.lowfx ? 26 : 60), c = opts.colors || ["#ffc83d", "#2ed3b7", "#ff6b6b", "#8b5cf6", "#7dd3fc", "#fff8e7"], i;
    for (i = 0; i < n; i++) {
      var w = (1 + Math.random()) * u, ang = Math.random() * Math.PI * 2, pow = (opts.power || 34) * (0.35 + Math.random() * 0.75) * u;
      var e = piece("width:" + w.toFixed(1) + "px;height:" + (w * 1.8).toFixed(1) + "px;background:" + c[i % c.length] + ";border-radius:" + (0.2 * u).toFixed(1) + "px");
      var x = p.x + Math.cos(ang) * pow, y = p.y + Math.sin(ang) * pow * 0.7 - 8 * u, spin = (Math.random() - 0.5) * 1400;
      run(e, [{ transform: "translate(" + p.x + "px," + p.y + "px) rotate(0deg) scale(.3)", opacity: 1, easing: "cubic-bezier(.1,.8,.3,1)" },
        { transform: "translate(" + x.toFixed(0) + "px," + y.toFixed(0) + "px) rotate(" + (spin * 0.6).toFixed(0) + "deg) scale(1)", opacity: 1, offset: 0.35, easing: "ease-in" },
        { transform: "translate(" + (x + (Math.random() - 0.5) * 8 * u).toFixed(0) + "px," + (y + (30 + Math.random() * 30) * u).toFixed(0) + "px) rotate(" + spin.toFixed(0) + "deg) scale(1)", opacity: 0 }],
        { duration: 1500 + Math.random() * 900 });
    }
  };
  /* A word or number that rises and fades: "+$200". */
  S.rise = function (at, text, color, delay) {
    if (!S.canShow()) return;
    var p = centre(at), u = window.innerHeight / 100;
    var e = piece("font-weight:900;font-size:" + 5 * u + "px;line-height:1;white-space:nowrap;color:" + color + ";text-shadow:0 " + 0.35 * u + "px 0 rgba(0,0,0,.65)", S.esc(text));
    var x = Math.max(u, Math.min(window.innerWidth - e.offsetWidth - u, p.x - e.offsetWidth / 2)), y = p.y - 3 * u;
    run(e, [{ transform: "translate(" + x + "px," + y + "px) scale(.4)", opacity: 0 }, { transform: "translate(" + x + "px," + (y - 4 * u) + "px) scale(1.15)", opacity: 1, offset: 0.2 },
      { transform: "translate(" + x + "px," + (y - 6 * u) + "px) scale(1)", opacity: 1, offset: 0.7 }, { transform: "translate(" + x + "px," + (y - 10 * u) + "px) scale(1)", opacity: 0 }],
      { duration: 1500, delay: delay || 0 });
  };
  /* An element that gives a jump where it stands. */
  S.bump = function (el, size) {
    if (el && el.animate && !S.reducedMotion) el.animate([{ transform: "scale(1)" }, { transform: "scale(" + (size || 1.12) + ")", offset: 0.35 }, { transform: "scale(1)" }], { duration: 380, easing: "ease-out" });
  };

  /* ---------- the remote ----------
     LG sends 461 for Back, Samsung 10009, an Android TV "GoBack" or 4, a keyboard Escape or Backspace. */
  var KEYS = { 37: "left", 38: "up", 39: "right", 40: "down", 13: "ok", 461: "back", 10009: "back", 27: "back", 8: "back", 166: "back", 4: "back" };
  S.keyName = function (e) { return e.key === "GoBack" || e.key === "BrowserBack" ? "back" : KEYS[e.keyCode] || ""; };
  S.remoteSeen = S.inApp;
  var onKey = null;
  /* fn(name) returns true when it used the key. Back that nobody uses means "go back", and only on the
     app's first page does it mean "close the app" (see S.exitApp). */
  S.onKey = function (fn) { onKey = fn; };
  document.addEventListener("keydown", function (e) {
    var name = S.keyName(e);
    if (!name) return;
    S.remoteSeen = true;
    if (onKey && onKey(name)) { e.preventDefault(); return; }
    if (name !== "back" || !S.inApp) return;
    e.preventDefault();
    if (firstPage) S.exitApp(); else S.leave();
  });
  /* Samsung Tizen: register media/colour keys when available. Back (10009) is already in KEYS. */
  (function registerSamsungKeys() {
    if (!window.tizen || !window.tizen.tvinputdevice || !window.tizen.tvinputdevice.registerKey) return;
    var keys = ["MediaPlay", "MediaPause", "ColorF0Red", "ColorF1Green", "ColorF2Yellow", "ColorF3Blue"];
    for (var i = 0; i < keys.length; i++) {
      try { window.tizen.tvinputdevice.registerKey(keys[i]); } catch (e) { /* key not supported on this firmware */ }
    }
  })();
  /* The remote's keys go to the page that has the focus, and in the TV's app this page sits in a frame of
     the app's own page. When that one has the focus (after the screensaver, a TV that woke up, an app
     that came back) nobody hears the remote: the game list stood there and could not be used. A page
     without the focus takes it back; one whose own game frame has it still counts as having it. */
  S.keepFocus = function () { if (!document.hidden && !document.hasFocus()) window.focus(); };
  if (S.inApp && S.isTv) setInterval(S.keepFocus, 400);
  /* A game goes back to the TV home, the TV home asks the app to close. */
  /* A game is on the screen: keep it lit. The LG app hears it and answers the TV (build_webos_app.py);
     Samsung and other browsers have a call of their own. Every game page says it with each look at its room. */
  var said = 0, lock = null, over = 0, saverOver = 0;
  function tizenScreensaver(on) {
    try {
      if (window.webapis && window.webapis.appcommon) {
        var st = window.webapis.appcommon.AppCommonScreenSaverState;
        window.webapis.appcommon.setScreenSaver(on ? st.SCREEN_SAVER_ON : st.SCREEN_SAVER_OFF);
      }
    } catch (e) { /* screensaver control not available */ }
  }
  S.playing = function () {
    var now = new Date().getTime();
    if (now - said < 30000) return;
    said = now;
    try { window.top.postMessage({ familyGames: "playing" }, "*"); } catch (e) { /* not in an app */ }
    try {
      if (window.FamilyGamesApp) {  // the Android app: lit while a game says so, the menu may rest
        window.FamilyGamesApp.stayAwake(true);
        clearTimeout(over);
        over = setTimeout(function () { window.FamilyGamesApp.stayAwake(false); }, 120000);
      } else if (navigator.wakeLock && !document.hidden && (!lock || lock.released)) {
        navigator.wakeLock.request("screen").then(function (l) { lock = l; }, function () {});
      }
    } catch (e) { /* this TV has neither */ }
    // Samsung Tizen: turn off screensaver while a game is active, turn on again after it ends.
    tizenScreensaver(false);
    clearTimeout(saverOver);
    saverOver = setTimeout(function () { tizenScreensaver(true); }, 120000);
  };
  /* Leave this room or this game: tell the app (and the TV home inside it) that we are going back.
     Nothing more: a game page, a room being left and the end of a game all come through here, and none
     of them may close the app. */
  S.leave = function () {
    tizenScreensaver(true);
    clearTimeout(saverOver);
    window.parent.postMessage({ familyGames: "back" }, "*");
  };
  /* The app's own first page (the TV home) says so once; a game page never does. Back that the first
     page leaves unused closes the app; Back on any other page only asks to go back. */
  var firstPage = false;
  S.isFirstPage = function () { firstPage = true; };
  S.exitApp = function () {
    tizenScreensaver(true);
    clearTimeout(saverOver);
    /* Samsung Tizen app: close it. LG and other TVs are closed by their own app page. */
    try {
      if (window.tizen && window.tizen.application && window.tizen.application.getCurrentApplication) {
        window.tizen.application.getCurrentApplication().exit();
        return;
      }
    } catch (e) { /* not a Tizen app */ }
    /* An app installed before "exit" existed closes at "back"; the newer one is gone by then. */
    try {
      window.top.postMessage({ familyGames: "exit" }, "*");
      window.top.postMessage({ familyGames: "back" }, "*");
    } catch (e) { /* not in an app */ }
  };
  /* The nearest of ``items`` ({x, y}) from ``from`` in the direction of an arrow key. */
  S.nearest = function (items, from, key) {
    var best = null, cost = Infinity, i, dx, dy, along, aside;
    for (i = 0; i < items.length; i++) {
      dx = items[i].x - from.x;
      dy = items[i].y - from.y;
      along = key === "left" ? -dx : key === "right" ? dx : key === "up" ? -dy : dy;
      aside = Math.abs(key === "left" || key === "right" ? dy : dx);
      if (along > 0.01 && along + aside * 2 < cost) { cost = along + aside * 2; best = items[i]; }
    }
    return best;
  };

  /* ---------- emoji ----------
     Some TVs (webOS 5, older Samsungs) have no colour emoji font and draw a box. Measured once: if a
     smiley comes out without colour, every emoji a stage shows becomes its picture in /static/twemoji. */
  var pictured = {}, probe = null, FORCE = (/[?&]emoji=(img|font)/.exec(location.search) || [])[1];
  /* Asked for each emoji by itself: an older TV has a smiley and a house in colour, but a box for the robot. */
  function needsPicture(m) {
    if (/^[\u2713\u2714\u2718]\ufe0f?$/.test(m)) return false;  // plain ticks and crosses, in the text's own colour
    if (pictured[m] !== undefined) return pictured[m];
    if (FORCE) return (pictured[m] = FORCE === "img");
    var need = false;
    try {
      if (!probe) { probe = document.createElement("canvas"); probe.width = probe.height = 24; probe = probe.getContext("2d"); }
      probe.clearRect(0, 0, 24, 24);
      probe.textBaseline = "top";
      probe.font = "20px sans-serif";
      probe.fillText(m, 0, 0);
      var d = probe.getImageData(0, 0, 24, 24).data;
      need = true;
      // Any pixel that is not grey was drawn by a colour font; a few emoji are black or white in every font.
      for (var i = 0; i < d.length; i += 4) {
        if (d[i + 3] > 40 && (Math.abs(d[i] - d[i + 1]) > 12 || Math.abs(d[i + 1] - d[i + 2]) > 12)) { need = false; break; }
      }
    } catch (e) { need = false; }
    return (pictured[m] = need);
  }
  var EMOJI_RE = /(?:\ud83c[\udde6-\uddff]){2}|(?:[\u2300-\u23ff\u2460-\u27bf\u2b00-\u2bff]|[\ud83c-\ud83e][\udc00-\udfff])\ufe0f?(?:\u200d(?:[\u2600-\u27bf]|[\ud83c-\ud83e][\udc00-\udfff])\ufe0f?)*(?:\ud83c[\udffb-\udfff])?/g;
  function emojiFile(seq) {
    var cps = [], zwj = false;
    for (var i = 0; i < seq.length; i++) {
      var c = seq.charCodeAt(i);
      if (c >= 0xd800 && c <= 0xdbff && i + 1 < seq.length) {
        c = (c - 0xd800) * 0x400 + (seq.charCodeAt(i + 1) - 0xdc00) + 0x10000;
        i++;
      }
      if (c === 0x200d) zwj = true;
      cps.push(c.toString(16));
    }
    if (!zwj) { var out = []; for (var j = 0; j < cps.length; j++) if (cps[j] !== "fe0f") out.push(cps[j]); cps = out; }
    return cps.join("-");
  }
  function emojify(html) {
    if (!html) return html;
    var parts = String(html).split(/(<[^>]*>)/);
    for (var i = 0; i < parts.length; i++) {
      if (parts[i].charAt(0) === "<") continue;  // only text, never inside a tag
      parts[i] = parts[i].replace(EMOJI_RE, function (m) {
        return needsPicture(m) ? '<img class="emo" alt="' + m + '" src="/static/twemoji/' + emojiFile(m) + '.svg" onerror="TVStage.noPicture(this)">' : m;
      });
    }
    return parts.join("");
  }
  S.emojify = emojify;
  /* We have no picture of it: the sign itself again, and never another try. */
  S.noPicture = function (img) {
    pictured[img.alt] = false;
    if (img.parentNode) img.parentNode.replaceChild(document.createTextNode(img.alt), img);
  };
  /* Whatever a page writes on the screen: a sign this TV cannot draw becomes its picture. */
  function pictures(node) {
    var kids, i, html, box;
    if (node.nodeType === 3) {
      if (!node.parentNode || node.parentNode.namespaceURI !== "http://www.w3.org/1999/xhtml" || !EMOJI_RE.test(node.data)) return;
      EMOJI_RE.lastIndex = 0;
      html = emojify(S.esc(node.data));
      if (html.indexOf("<img") < 0) return;
      box = document.createElement("div");
      box.innerHTML = html;
      while (box.firstChild) node.parentNode.insertBefore(box.firstChild, node);
      node.parentNode.removeChild(node);
    } else if (node.nodeType === 1 && !/^(script|style|svg|textarea)$/i.test(node.nodeName)) {
      kids = [].slice.call(node.childNodes);
      for (i = 0; i < kids.length; i++) pictures(kids[i]);
    }
  }
  function watchPictures() {
    var style = document.createElement("style");
    style.textContent = "img.emo{width:1.05em;height:1.05em;vertical-align:-.15em;margin:0 .04em}";
    document.head.insertBefore(style, document.head.firstChild);
    pictures(document.body);
    new MutationObserver(function (list) {
      for (var i = 0; i < list.length; i++) for (var k = 0; k < list[i].addedNodes.length; k++) pictures(list[i].addedNodes[k]);
    }).observe(document.body, { childList: true, subtree: true });
  }
  if (document.body) watchPictures(); else document.addEventListener("DOMContentLoaded", watchPictures);
  S.emojiFile = emojiFile;

  /* ---------- sound: synthesized, the TV is the room's speaker ---------- */
  var actx = null, master = null;
  S.silent = false;
  S.volume = 1;
  S.audio = function () {
    var AC = window.AudioContext || window.webkitAudioContext;
    if (S.silent) return null;
    if (actx || !AC) return actx;
    try {
      actx = new AC();
      master = actx.createGain();
      master.gain.value = S.volume;
      master.connect(actx.destination);
    } catch (e) { actx = master = null; }
    return actx;
  };
  S.wake = function () {
    var c = S.audio(), p;
    if (c && c.state === "suspended" && c.resume) {
      try { p = c.resume(); if (p && p["catch"]) p["catch"](function () {}); } catch (e) { /* a key press will do it */ }
    }
    return c;
  };
  S.soundBlocked = function () { return !!actx && actx.state === "suspended"; };
  S.level = 1;   // a sound heard again and again is played softer (steps.js)
  S.tone = function (freq, dur, type, vol, delay, slide) {
    var c = S.wake();
    if (!c) return;
    var t0 = c.currentTime + (delay || 0), o = c.createOscillator(), g = c.createGain();
    o.type = type || "sine";
    o.frequency.setValueAtTime(freq, t0);
    if (slide) o.frequency.exponentialRampToValueAtTime(slide, t0 + dur);
    g.gain.setValueAtTime(0.0001, t0);
    g.gain.exponentialRampToValueAtTime((vol || 0.2) * S.level, t0 + Math.min(0.015, dur / 4));
    g.gain.exponentialRampToValueAtTime(0.0001, t0 + dur);
    o.connect(g);
    g.connect(master);
    o.start(t0);
    o.stop(t0 + dur + 0.05);
  };
  function burst(dur, shape, filter, freq, q, vol, delay) {
    var c = S.wake(), i, n, buf, d, src, f, g;
    if (!c || !c.createBuffer) return;
    n = Math.max(1, Math.floor(c.sampleRate * dur));
    buf = c.createBuffer(1, n, c.sampleRate);
    d = buf.getChannelData(0);
    for (i = 0; i < n; i++) d[i] = (Math.random() * 2 - 1) * shape(i / n);
    src = c.createBufferSource();
    f = c.createBiquadFilter();
    g = c.createGain();
    src.buffer = buf;
    f.type = filter;
    f.frequency.value = freq;
    if (q) f.Q.value = q;
    g.gain.value = vol * S.level;
    src.connect(f);
    f.connect(g);
    g.connect(master);
    src.start(c.currentTime + (delay || 0));
  }
  S.noise = function (dur, filter, freq, vol, delay) {
    burst(dur, function (t) { return 1 - t; }, filter || "lowpass", freq || 1800, 0, vol || 0.25, delay);
  };
  /* An audience: noise in claps, swelling and fading, with single hands over the wash. */
  S.applause = function (dur, vol, delay) {
    burst(dur, function (t) {
      return Math.min(1, t * 6) * Math.min(1, (1 - t) * 2.5) * (Math.random() < 0.004 ? 1 : 0.35);
    }, "bandpass", 1800, 0.6, vol || 0.3, delay);
  };
  S.arp = function (notes, step, vol, delay) {
    for (var i = 0; i < notes.length; i++) S.tone(notes[i], 0.24, "triangle", vol, (delay || 0) + i * step);
  };
})();
