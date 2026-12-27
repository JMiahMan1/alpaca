/* Family Games kit: the shared shell every family game is built on.
 *
 * A game calls FamilyKit.create({...}) once and gets: a HUD (score, best,
 * pause, sound), title / pause / game-over cards, a pause-aware game loop, a
 * DPR-correct canvas, pointer input in CSS pixels, synthesized sound effects,
 * haptics, particles and floating text, and the arcade score bridge.
 *
 * Score bridge: on game over the kit posts
 *   {source: "arcade-game", type: "score", slug, score, run_id}
 * to the parent (the arcade play page), which saves it under the signed-in
 * family member. Each run has its own run_id, so every finished game counts
 * once and only once. The kit never writes a "score"-named localStorage key
 * the arcade could mistake for a run.
 */
(function () {
  "use strict";

  const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
  const lerp = (a, b, t) => a + (b - a) * t;
  const easeOutBack = (t) => 1 + 2.70158 * Math.pow(t - 1, 3) + 1.70158 * Math.pow(t - 1, 2);
  const easeOutCubic = (t) => 1 - Math.pow(1 - t, 3);
  const reducedMotion = !!(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);

  /* Drawn signs for the buttons: an emoji looks different on every phone. */
  const SIGNS = {
    sound: '<path d="M4 9v6h4l5 4V5L8 9H4z" fill="currentColor"/><path d="M16 8.5a5 5 0 0 1 0 7M18.6 6a8.5 8.5 0 0 1 0 12"/>',
    muted: '<path d="M4 9v6h4l5 4V5L8 9H4z" fill="currentColor"/><path d="M16.5 9.5l5 5M21.5 9.5l-5 5"/>',
    menu: '<path d="M4.5 7h15M4.5 12h15M4.5 17h15" stroke-width="3"/>',
    pause: '<path d="M8.5 5.5v13M15.5 5.5v13" stroke-width="4"/>',
    play: '<path d="M8 5.2v13.6L19 12 8 5.2z" fill="currentColor"/>',
    again: '<path d="M19.5 12a7.5 7.5 0 1 1-2.4-5.5M19.5 3.5v4h-4"/>',
    how: '<path d="M8.6 9a3.5 3.5 0 1 1 4.9 3.2c-1 .5-1.5 1.1-1.5 2.3M12 18.4v.1" stroke-width="3"/>',
    home: '<path d="M4 11.5L12 4.5l8 7M6.5 10v9h11v-9"/>',
    flag: '<path d="M6 21V4h11l-2.5 4L17 12H6"/>',
    close: '<path d="M6 6l12 12M18 6L6 18" stroke-width="3"/>',
    cup: '<path d="M8 4h8v5a4 4 0 0 1-8 0V4zM8 5.5H4.5C4.5 9 6 10.5 8 10.5M16 5.5h3.5C19.5 9 18 10.5 16 10.5M12 13v4M8.5 20h7M10 17h4"/>',
  };
  function sign(name) {
    return `<svg class="fk-sign" viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">${SIGNS[name]}</svg>`;
  }

  /* The screen stays on during a game: nobody touches it while others take their turn. */
  let awake = false, lock = null;
  function stayAwake(on) {
    if (on !== undefined) awake = on;
    if (window.FamilyGamesApp) return window.FamilyGamesApp.stayAwake(awake);
    if (!awake) {
      if (lock) lock.release().catch(() => {});
      lock = null;
    } else if (navigator.wakeLock && !document.hidden && (!lock || lock.released)) {
      navigator.wakeLock.request("screen").then((l) => { lock = l; if (!awake) stayAwake(); }).catch(() => {});
    }
  }
  if (document.addEventListener) document.addEventListener("visibilitychange", () => stayAwake());

  /* Invite somebody: the phone's own share sheet (chat, messages, mail...); where there is none, the link is
     copied. Resolves to "shared", "copied", "" (closed again) or "failed". */
  async function share(url, title) {
    // A page inside the Android app has no share sheet of its own; the app opens the phone's.
    if (window.FamilyGamesApp) {
      window.FamilyGamesApp.share(url, title || "");
      return "shared";
    }
    if (navigator.share) {
      try {
        await navigator.share({ title, url });
        return "shared";
      } catch (e) {
        if (e && e.name === "AbortError") return "";
      }
    }
    try {
      await navigator.clipboard.writeText(url);
      return "copied";
    } catch (_) {
      const ta = document.createElement("textarea");
      ta.value = url;
      ta.style.cssText = "position:fixed;opacity:0";
      document.body.appendChild(ta);
      ta.select();
      const ok = document.execCommand("copy");
      ta.remove();
      return ok ? "copied" : "failed";
    }
  }

  function store(key, value) {
    try {
      if (value === undefined) return window.localStorage.getItem(key);
      window.localStorage.setItem(key, String(value));
    } catch (_) {
      /* storage blocked (private mode): the game still works */
    }
    return null;
  }

  function el(tag, cls, html) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (html !== undefined) node.innerHTML = html;
    return node;
  }

  function esc(text) {
    return String(text).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
  }

  function fmt(n) {
    return Math.round(n).toLocaleString("en-US");
  }

  /* ---------- Lighter pictures for a device that cannot keep up ----------
   * Nobody has to choose: the kit times the frames of the first seconds. When most of them come too late
   * twice in a row, the page gets the class "fk-light": blur, shadows and endless animations go, the game
   * itself stays. A device remembers it for a week, then it is timed again (it may just have been busy). */
  const LIGHT_KEY = "fk:light-until";
  const light = {
    on: false,
    set(on, remember) {
      light.on = !!on;
      document.documentElement.classList.toggle("fk-light", light.on);
      if (remember) store(LIGHT_KEY, light.on ? Date.now() + 7 * 864e5 : 0);
    },
    /** The middle frame time above which a game no longer looks smooth, in ms. */
    slowMs: 30,
    /** True when the frames of one look were too slow; a look with too few frames says nothing. */
    tooSlow(times) {
      if (times.length < 12) return false;
      const t = times.slice().sort((a, b) => a - b);
      return t[t.length >> 1] > light.slowMs;
    },
    watch() {
      if (light.on || light.watching || typeof requestAnimationFrame !== "function") return;
      light.watching = true;
      let looks = 0, slow = 0, times = [], last = 0, began = 0;
      const frame = (now) => {
        // A page in the background gets few frames or none: that is not a slow phone.
        if (document.hidden) { times = []; last = 0; began = now; }
        else {
          if (last) times.push(now - last);
          last = now;
          if (!began) began = now;
          if (now - began >= 2000) {
            slow = light.tooSlow(times) ? slow + 1 : 0;
            looks += 1; times = []; began = now;
            if (slow >= 2) { light.watching = false; light.set(true, true); return; }
            if (looks >= 8) { light.watching = false; return; }
          }
        }
        requestAnimationFrame(frame);
      };
      requestAnimationFrame(frame);
    },
  };
  if (Number(store(LIGHT_KEY)) > Date.now()) light.set(true);

  /* ---------- Sound: tiny WebAudio synth, no files ---------- */
  function createSound(slug) {
    let ctx = null;
    let master = null;
    let muted = store("fk:muted") === "1";
    // Not the player's choice and never saved: a game sets this while another
    // speaker plays its sound (a TV showing the board), and clears it after.
    let silenced = false;
    function unlock() {
      if (!ctx) {
        const AC = window.AudioContext || window.webkitAudioContext;
        if (!AC) return;
        ctx = new AC();
        master = ctx.createGain();
        master.gain.value = muted ? 0 : 0.6;
        master.connect(ctx.destination);
      }
      if (ctx.state === "suspended") ctx.resume().catch(() => {});
    }
    function tone(freq, dur, opts) {
      if (!ctx || muted || silenced) return;
      const o = opts || {};
      const t0 = ctx.currentTime + (o.delay || 0);
      const osc = ctx.createOscillator();
      const g = ctx.createGain();
      osc.type = o.type || "sine";
      osc.frequency.setValueAtTime(freq, t0);
      if (o.slide) osc.frequency.exponentialRampToValueAtTime(Math.max(20, o.slide), t0 + dur);
      const vol = o.vol === undefined ? 0.3 : o.vol;
      g.gain.setValueAtTime(0.0001, t0);
      g.gain.exponentialRampToValueAtTime(vol, t0 + Math.min(0.015, dur / 4));
      g.gain.exponentialRampToValueAtTime(0.0001, t0 + dur);
      osc.connect(g);
      g.connect(master);
      osc.start(t0);
      osc.stop(t0 + dur + 0.02);
    }
    function noise(dur, opts) {
      if (!ctx || muted || silenced) return;
      const o = opts || {};
      const t0 = ctx.currentTime + (o.delay || 0);
      const len = Math.max(1, Math.floor(ctx.sampleRate * dur));
      const buf = ctx.createBuffer(1, len, ctx.sampleRate);
      const data = buf.getChannelData(0);
      for (let i = 0; i < len; i++) data[i] = (Math.random() * 2 - 1) * (1 - i / len);
      const src = ctx.createBufferSource();
      src.buffer = buf;
      const filter = ctx.createBiquadFilter();
      filter.type = o.filter || "lowpass";
      filter.frequency.value = o.freq || 1800;
      const g = ctx.createGain();
      g.gain.value = o.vol === undefined ? 0.25 : o.vol;
      src.connect(filter);
      filter.connect(g);
      g.connect(master);
      src.start(t0);
    }
    const presets = {
      tap: () => tone(660, 0.06, { type: "triangle", vol: 0.18 }),
      pop: (p) => tone(520 * (p || 1), 0.12, { type: "sine", slide: 900 * (p || 1), vol: 0.3 }),
      coin: () => { tone(988, 0.08, { type: "square", vol: 0.12 }); tone(1319, 0.18, { type: "square", vol: 0.12, delay: 0.07 }); },
      bounce: (p) => tone(240 * (p || 1), 0.16, { type: "sine", slide: 520 * (p || 1), vol: 0.28 }),
      whoosh: () => noise(0.25, { filter: "bandpass", freq: 900, vol: 0.18 }),
      thud: () => { tone(110, 0.18, { type: "sine", slide: 50, vol: 0.4 }); noise(0.08, { freq: 600, vol: 0.15 }); },
      bad: () => { tone(220, 0.18, { type: "sawtooth", slide: 140, vol: 0.14 }); },
      combo: (n) => {
        const base = 523.25 * Math.pow(2, Math.min(12, (n || 1) * 2) / 12);
        tone(base, 0.1, { type: "triangle", vol: 0.22 });
        tone(base * 1.5, 0.16, { type: "triangle", vol: 0.18, delay: 0.06 });
      },
      win: () => [523.25, 659.25, 783.99, 1046.5].forEach((f, i) => tone(f, 0.22, { type: "triangle", vol: 0.22, delay: i * 0.09 })),
      lose: () => [392, 349.23, 293.66, 220].forEach((f, i) => tone(f, 0.26, { type: "triangle", vol: 0.2, delay: i * 0.12 })),
      start: () => [392, 523.25, 783.99].forEach((f, i) => tone(f, 0.14, { type: "triangle", vol: 0.2, delay: i * 0.07 })),
    };
    return {
      unlock,
      tone,
      noise,
      play(name, arg) {
        const fn = presets[name];
        if (fn) fn(arg);
      },
      get muted() {
        return muted;
      },
      setMuted(on) {
        muted = !!on;
        store("fk:muted", muted ? "1" : "0");
        if (master) master.gain.value = muted ? 0 : 0.6;
      },
      get silenced() {
        return silenced;
      },
      setSilenced(on) {
        silenced = !!on;
      },
      _slug: slug,
    };
  }

  /* ---------- Particles, shockwave rings + floating text ---------- */
  function createFx() {
    let fontFamily = "";
    const parts = [];
    const rings = [];
    const texts = [];
    return {
      burst(x, y, color, count, opts) {
        const o = opts || {};
        const n = reducedMotion ? Math.ceil((count || 12) / 3) : count || 12;
        for (let i = 0; i < n; i++) {
          const a = Math.random() * Math.PI * 2;
          const s = (o.speed || 220) * (0.35 + Math.random() * 0.65);
          parts.push({
            x, y,
            vx: Math.cos(a) * s,
            vy: Math.sin(a) * s - (o.lift || 60),
            life: 0,
            max: (o.life || 0.7) * (0.6 + Math.random() * 0.6),
            r: (o.size || 5) * (0.6 + Math.random() * 0.8),
            color: Array.isArray(color) ? color[i % color.length] : color,
            g: o.gravity === undefined ? 520 : o.gravity,
            shape: o.shape || "circle",
            spin: (Math.random() - 0.5) * 10,
            rot: Math.random() * Math.PI,
          });
        }
      },
      ring(x, y, color, maxRadius, opts) {
        if (reducedMotion) return;
        const o = opts || {};
        rings.push({
          x, y,
          color: color || "#ffffff",
          r0: o.from || 8,
          r1: maxRadius || 56,
          width: o.width || 4,
          life: 0,
          max: o.life || 0.42,
        });
      },
      text(x, y, str, opts) {
        const o = opts || {};
        texts.push({ x, y, str, life: 0, max: o.life || 0.9, color: o.color || "#fff", size: o.size || 24 });
      },
      update(dt) {
        for (let i = parts.length - 1; i >= 0; i--) {
          const p = parts[i];
          p.life += dt;
          if (p.life >= p.max) { parts.splice(i, 1); continue; }
          p.vy += p.g * dt;
          p.x += p.vx * dt;
          p.y += p.vy * dt;
          p.rot += p.spin * dt;
        }
        for (let i = rings.length - 1; i >= 0; i--) {
          const r = rings[i];
          r.life += dt;
          if (r.life >= r.max) rings.splice(i, 1);
        }
        for (let i = texts.length - 1; i >= 0; i--) {
          const t = texts[i];
          t.life += dt;
          if (t.life >= t.max) texts.splice(i, 1);
        }
      },
      draw(ctx) {
        for (const r of rings) {
          const k = clamp(r.life / r.max, 0, 1);
          const ek = easeOutCubic(k);
          const rad = lerp(r.r0, r.r1, ek);
          ctx.save();
          ctx.globalAlpha = (1 - k) * 0.85;
          ctx.strokeStyle = r.color;
          ctx.lineWidth = Math.max(1, r.width * (1 - k * 0.65));
          ctx.beginPath();
          ctx.arc(r.x, r.y, rad, 0, Math.PI * 2);
          ctx.stroke();
          ctx.restore();
        }
        for (const p of parts) {
          const k = 1 - p.life / p.max;
          ctx.globalAlpha = clamp(k * 1.4, 0, 1);
          ctx.fillStyle = p.color;
          if (p.shape === "star") {
            ctx.save();
            ctx.translate(p.x, p.y);
            ctx.rotate(p.rot);
            starPath(ctx, 0, 0, p.r * 1.4, p.r * 0.6, 5);
            ctx.fill();
            ctx.restore();
          } else if (p.shape === "spark") {
            ctx.save();
            ctx.translate(p.x, p.y);
            ctx.rotate(Math.atan2(p.vy, p.vx));
            const len = Math.max(p.r * 2.2, Math.hypot(p.vx, p.vy) * 0.035);
            ctx.beginPath();
            ctx.moveTo(len, 0);
            ctx.lineTo(0, p.r * 0.45);
            ctx.lineTo(-len * 0.7, 0);
            ctx.lineTo(0, -p.r * 0.45);
            ctx.closePath();
            ctx.fill();
            ctx.restore();
          } else if (p.shape === "square") {
            ctx.save();
            ctx.translate(p.x, p.y);
            ctx.rotate(p.rot);
            ctx.fillRect(-p.r, -p.r * 0.6, p.r * 2, p.r * 1.2);
            ctx.restore();
          } else {
            ctx.beginPath();
            ctx.arc(p.x, p.y, p.r * (0.5 + 0.5 * k), 0, Math.PI * 2);
            ctx.fill();
          }
        }
        ctx.globalAlpha = 1;
        for (const t of texts) {
          const k = t.life / t.max;
          const scale = k < 0.2 ? easeOutBack(k / 0.2) : 1;
          ctx.globalAlpha = k > 0.7 ? 1 - (k - 0.7) / 0.3 : 1;
          if (!fontFamily) fontFamily = getComputedStyle(document.body).fontFamily || "sans-serif";
          ctx.font = `900 ${Math.round(t.size * scale)}px ${fontFamily}`;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.lineWidth = Math.max(3, t.size / 6);
          ctx.strokeStyle = "rgba(24, 12, 58, 0.68)";
          const y = t.y - k * 42;
          ctx.strokeText(t.str, t.x, y);
          ctx.fillStyle = t.color;
          ctx.fillText(t.str, t.x, y);
        }
        ctx.globalAlpha = 1;
      },
      clear() {
        parts.length = 0;
        rings.length = 0;
        texts.length = 0;
      },
      get count() {
        return parts.length + rings.length + texts.length;
      },
    };
  }

  function starPath(ctx, x, y, outer, inner, points) {
    ctx.beginPath();
    for (let i = 0; i < points * 2; i++) {
      const r = i % 2 === 0 ? outer : inner;
      const a = (Math.PI * i) / points - Math.PI / 2;
      const px = x + Math.cos(a) * r;
      const py = y + Math.sin(a) * r;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.closePath();
  }

  function roundRect(ctx, x, y, w, h, r) {
    const rr = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + rr, y);
    ctx.arcTo(x + w, y, x + w, y + h, rr);
    ctx.arcTo(x + w, y + h, x, y + h, rr);
    ctx.arcTo(x, y + h, x, y, rr);
    ctx.arcTo(x, y, x + w, y, rr);
    ctx.closePath();
  }

  /* ---------- The kit ---------- */
  function create(cfg) {
    const slug = cfg.slug;
    const higherIsBetter = cfg.higherIsBetter !== false;
    const bestKey = `fk:${slug}:pb`;
    const sound = createSound(slug);
    const fx = createFx();
    const embedded = window.parent && window.parent !== window;
    // Opened from the family app (?embed=1): the app runs the game edge to
    // edge like a native game, so it passes the phone's safe-area insets in
    // (env() is always 0 inside an iframe), takes the exit request, and
    // plays haptics through the native layer.
    // The app's details arrive in the #fragment (so the game page is one
    // cacheable URL); the query string is still read for direct links.
    const params = new URLSearchParams(window.location.search);
    new URLSearchParams(window.location.hash.replace(/^#/, "")).forEach((value, key) => params.set(key, value));
    const inApp = embedded && params.get("embed") === "1";
    // Opened from the family app or from the page with all games: there is somewhere to go back to.
    const canLeave = inApp || (embedded && params.get("home") === "1");
    // The signed-in family member, so a player sees who they compete as.
    // Scores are saved under the Jarvis account by the app, not by this name.
    const playerName = (params.get("name") || "").replace(/[^\p{L}\p{N} .'-]/gu, "").slice(0, 24);
    const playingAs = () => (inApp && playerName ? `<div class="fk-player">Playing as <b>${esc(playerName)}</b></div>` : "");
    const safe = (params.get("safe") || "").split(",").map((v) => Math.max(0, Math.min(120, Number(v) || 0)));
    if (inApp && safe.length === 4) {
      ["top", "right", "bottom", "left"].forEach((side, i) =>
        document.documentElement.style.setProperty(`--fk-safe-${side}`, `${safe[i]}px`),
      );
    }

    if (cfg.accent) document.documentElement.style.setProperty("--fk-accent", cfg.accent);
    if (cfg.accent2) document.documentElement.style.setProperty("--fk-accent-2", cfg.accent2);
    document.body.classList.add("fk");
    document.title = cfg.title;

    const stage = document.getElementById("fk-stage") || document.body.appendChild(el("div"));
    stage.id = "fk-stage";
    const hud = el("div");
    hud.id = "fk-hud";
    hud.innerHTML =
      // In the family app, leaving is always one tap away.
      (canLeave ? `<button class="fk-icon-btn fk-exit" type="button" data-fk="exit-hud" aria-label="Exit game">${sign("close")}</button>` : "") +
      `<span class="fk-pill" data-fk="score"><small>${esc(cfg.scoreLabel || "Score")}</small><span>0</span></span>` +
      `<span class="fk-pill fk-extra" data-fk="extra"></span>` +
      `<span class="fk-spacer"></span>` +
      `<span class="fk-pill" data-fk="best"><small>Best</small><span>0</span></span>` +
      `<button class="fk-icon-btn" type="button" data-fk="sound" aria-label="Sound on or off"></button>` +
      `<button class="fk-icon-btn" type="button" data-fk="pause" aria-label="Pause">${sign("pause")}</button>`;
    document.body.appendChild(hud);
    const overlay = el("div");
    overlay.id = "fk-overlay";
    overlay.setAttribute("role", "dialog");
    document.body.appendChild(overlay);
    const toastEl = el("div");
    toastEl.id = "fk-toast";
    document.body.appendChild(toastEl);

    const scoreEl = hud.querySelector('[data-fk="score"] span');
    const scorePill = hud.querySelector('[data-fk="score"]');
    const bestEl = hud.querySelector('[data-fk="best"] span');
    const extraEl = hud.querySelector('[data-fk="extra"]');
    const soundBtn = hud.querySelector('[data-fk="sound"]');
    const pauseBtn = hud.querySelector('[data-fk="pause"]');

    let state = "title"; // title | playing | paused | over
    let score = 0;
    let runId = "";
    let runCount = 0;
    let lastFrame = 0;
    let rafId = 0;
    let updateFn = null;
    let renderFn = null;
    let shakeT = 0;
    let shakeMag = 0;

    function best() {
      const raw = Number(store(bestKey));
      return Number.isFinite(raw) && store(bestKey) !== null ? raw : null;
    }
    function renderBest() {
      const b = best();
      bestEl.textContent = b === null ? "-" : fmt(b);
      // No best yet: hide the pill rather than show a lone dash.
      bestEl.parentElement.style.display = b === null ? "none" : "";
    }
    function renderSound() {
      soundBtn.innerHTML = sign(sound.muted ? "muted" : "sound");
    }
    renderBest();
    renderSound();
    pauseBtn.style.visibility = "hidden";

    function setScore(n, opts) {
      const next = Math.max(0, Math.round(n));
      const changed = next !== score;
      score = next;
      scoreEl.textContent = fmt(score);
      if (changed && !(opts && opts.quiet) && !reducedMotion) {
        scorePill.classList.remove("fk-score-bump");
        void scorePill.offsetWidth;
        scorePill.classList.add("fk-score-bump");
      }
    }
    function addScore(n) {
      setScore(score + n);
    }
    function setExtra(html) {
      extraEl.innerHTML = html || "";
    }

    function haptic(ms) {
      // Muting audio never kills phone vibration; only silenced (TV casting)
      // suppresses haptics too.
      if (sound.muted || sound.silenced) return;
      if (inApp) {
        post({ type: "haptic", ms: ms || 12 });
        return;
      }
      try {
        if (navigator.vibrate) navigator.vibrate(ms || 12);
      } catch (_) {
        /* not allowed in this frame */
      }
    }
    function toast(text, color) {
      toastEl.textContent = text;
      toastEl.style.color = color || "#fff";
      toastEl.classList.remove("fk-on");
      void toastEl.offsetWidth;
      toastEl.classList.add("fk-on");
    }
    function shake(mag, dur) {
      if (reducedMotion) return;
      shakeMag = Math.max(shakeMag, mag || 6);
      shakeT = Math.max(shakeT, dur || 0.25);
    }

    function post(msg) {
      if (!embedded) return;
      try {
        window.parent.postMessage({ source: "arcade-game", slug, ...msg }, "*");
      } catch (_) {
        /* parent gone */
      }
    }

    function exitGame() {
      if (state === "playing") {
        state = "paused";
        if (cfg.onPause) cfg.onPause();
      }
      post({ type: "exit" });
    }
    const exitButton = () =>
      canLeave ? `<button class="fk-btn fk-ghost" type="button" data-fk="exit">${sign("home")} ${inApp ? "Exit game" : "All games"}</button>` : "";
    function bindExit(root) {
      const node = root.querySelector('[data-fk="exit"]');
      if (node) onTap(node, exitGame);
    }

    function hideOverlay() {
      overlay.className = "";
      overlay.innerHTML = "";
      document.body.classList.remove("fk-at-title");
    }
    /* ``kind``: "title" lies over the whole game, "pause" and "result" are cards. */
    function showCard(html, bind, kind) {
      overlay.innerHTML = `<div class="fk-card">${html}</div>`;
      overlay.className = "fk-show" + (kind ? ` fk-${kind}` : "");
      document.body.classList.toggle("fk-at-title", kind === "title");
      if (bind) bind(overlay);
    }
    /* The browser sends a click after the finger lifts. When the tap took its button away (a sheet
       that closes), that click would press whatever lies underneath: it belongs to nobody. */
    function oneTapOnce(up) {
      const swallow = (e) => {
        if (Math.hypot(e.clientX - up.clientX, e.clientY - up.clientY) > 24) return;
        e.preventDefault();
        e.stopPropagation();
      };
      window.addEventListener("click", swallow, true);
      setTimeout(() => window.removeEventListener("click", swallow, true), 450);
    }
    function onTap(node, fn) {
      // pointerup, not click: a click can be swallowed when the finger moved a
      // little, which feels broken on a phone.
      let downAt = null;
      node.addEventListener("pointerdown", (e) => {
        downAt = { x: e.clientX, y: e.clientY };
      });
      node.addEventListener("pointerup", (e) => {
        if (!downAt) return;
        const moved = Math.hypot(e.clientX - downAt.x, e.clientY - downAt.y);
        downAt = null;
        if (moved < 24) {
          e.preventDefault();
          oneTapOnce(e);
          fn(e);
        }
      });
      node.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          fn(e);
        }
      });
    }

    function howToHtml() {
      return (cfg.howTo || [])
        .map((line) => {
          const [icon, text] = Array.isArray(line) ? line : ["•", line];
          return `<li><span class="fk-i">${icon}</span><span>${esc(text)}</span></li>`;
        })
        .join("");
    }

    function showTitle() {
      state = "title";
      stayAwake(false);
      pauseBtn.style.visibility = "hidden";
      const b = best();
      const words = String(cfg.title).split(" ").map((w, i) => `<span style="animation-delay:${0.08 + i * 0.1}s">${esc(w)}</span>`).join(" ");
      const first = (cfg.howTo || [])[0];
      const tip = b === null && first ? (Array.isArray(first) ? first : ["", first]) : null;
      showCard(
        `<div class="fk-logo"><div class="fk-emoji">${cfg.hero || cfg.emoji || "🎮"}</div><h1>${words}</h1>` +
          (cfg.tagline ? `<p class="fk-tag">${esc(cfg.tagline)}</p>` : "") +
          `</div><div class="fk-grow"></div>` +
          (tip && !cfg.choices ? `<div class="fk-tip"><span>${tip[0]}</span>${esc(tip[1])}</div>` : "") +
          playingAs() +
          (b !== null ? `<div class="fk-best-line">${sign("cup")} Your best: ${fmt(b)}</div>` : "") +
          (cfg.titleHtml ? cfg.titleHtml() : "") +
          (cfg.choices || [["▶ Play"]]).map(([label], i) =>
            i ? `<button class="fk-btn fk-ghost" type="button" data-fk="choice" data-i="${i}">${label}</button>`
              : `<button class="fk-btn" type="button" data-fk="go">${label}</button>`).join("") +
          ((cfg.howTo || []).length ? `<button class="fk-btn fk-ghost" type="button" data-fk="how">${sign("how")} How to play</button>` : "") +
          exitButton(),
        (root) => {
          const pick = (i) => {
            const act = cfg.choices && cfg.choices[i][1];
            if (act) act(root);
            startRun();
          };
          onTap(root.querySelector('[data-fk="go"]'), () => pick(0));
          root.querySelectorAll('[data-fk="choice"]').forEach((n) => onTap(n, () => pick(Number(n.dataset.i))));
          const how = root.querySelector('[data-fk="how"]');
          if (how) onTap(how, showHow);
          bindExit(root);
        },
        "title",
      );
    }

    /* A sheet that slides up from below; a tap beside it, Escape or its first main button closes it.
       ``html`` follows the title. Over the title screen, or over a game that draws its own screens. */
    function openSheet(title, html, home) {
      sound.play("tap");
      const sheet = el("div", "fk-sheet");
      sheet.setAttribute("role", "dialog");
      sheet.setAttribute("aria-label", title);
      sheet.innerHTML = `<div class="fk-sheet-in"><i class="fk-grab"></i><h2>${esc(title)}</h2>${html}</div>`;
      if (!home) sheet.classList.add("fk-over");
      (home || document.body).appendChild(sheet);
      const main = sheet.querySelector(".fk-btn:not(.fk-ghost)");
      if (main) onTap(main, () => sheet.remove());
      sheet.addEventListener("pointerup", (e) => {
        if (e.target === sheet) { oneTapOnce(e); sheet.remove(); }
      });
      sheet.addEventListener("keydown", (e) => {
        if (e.key === "Escape") { e.stopPropagation(); sheet.remove(); }
      });
      return sheet;
    }
    /* The rules, over the title. */
    function showHow() {
      openSheet("How to play", `<ul class="fk-how">${howToHtml()}</ul><button class="fk-btn" type="button">Got it</button>`, overlay);
    }

    function startRun() {
      sound.unlock();
      sound.play("start");
      hideOverlay();
      fx.clear();
      runCount += 1;
      runId = `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}-${runCount}`;
      setScore(0, { quiet: true });
      setExtra("");
      state = "playing";
      stayAwake(true);
      pauseBtn.style.visibility = "visible";
      if (cfg.onStart) cfg.onStart();
      post({ type: "start", run_id: runId });
      lastFrame = performance.now();
    }

    function pause() {
      if (state !== "playing") return;
      state = "paused";
      if (cfg.onPause) cfg.onPause();
      showCard(
        `<h2>Paused</h2>` +
          `<div class="fk-stats"><div><b>${fmt(score)}</b><span>${esc(cfg.scoreLabel || "Score")}</span></div></div>` +
          `<button class="fk-btn" type="button" data-fk="resume">${sign("play")} Keep playing</button>` +
          `<button class="fk-btn fk-ghost" type="button" data-fk="quit">${sign("flag")} End this game</button>` +
          exitButton(),
        (root) => {
          onTap(root.querySelector('[data-fk="resume"]'), resume);
          bindExit(root);
          onTap(root.querySelector('[data-fk="quit"]'), () => {
            hideOverlay();
            state = "playing";
            if (cfg.onQuit) cfg.onQuit();  // a game on the server is left there, not just here
            else gameOver({ reason: "Ended early" });
          });
        },
        "pause",
      );
    }
    function resume() {
      if (state !== "paused") return;
      sound.unlock();
      hideOverlay();
      state = "playing";
      lastFrame = performance.now();
      if (cfg.onResume) cfg.onResume();
    }

    /**
     * Finish the run: save the personal best, send the score to the family
     * board and show the result card. `info.stats` is a list of
     * [label, value] pairs; `info.title` / `info.emoji` override the header.
     */
    function gameOver(info) {
      if (state !== "playing") return;
      const o = info || {};
      state = "over";
      pauseBtn.style.visibility = "hidden";
      const prev = best();
      const isBest = prev === null ? score > 0 : higherIsBetter ? score > prev : score < prev;
      if (isBest || prev === null) {
        store(bestKey, score);
        renderBest();
      }
      const finalScore = score;
      // Every finished run is announced; only a scoring run is saved.
      post({ type: "over", score: finalScore, run_id: runId });
      if (finalScore > 0 || cfg.postZero) post({ type: "score", score: finalScore, run_id: runId });
      sound.play(o.win ? "win" : "lose");
      const stats = (o.stats || [])
        .map(([label, value]) => `<div><b>${esc(typeof value === "number" ? fmt(value) : value)}</b><span>${esc(label)}</span></div>`)
        .join("");
      const savedText =
        embedded && finalScore > 0
          ? `Saving${inApp && playerName ? ` for ${esc(playerName)}` : ""} to the family scoreboard…`
          : "";
      showCard(
        `<div class="fk-emoji">${o.emoji || (o.win ? "🏆" : cfg.emoji || "🎮")}</div>` +
          `<h2>${esc(o.title || (o.win ? "You did it!" : "Game over"))}</h2>` +
          (o.reason ? `<p class="fk-tag">${esc(o.reason)}</p>` : "") +
          (o.win || isBest ? confetti() : "") +
          `<div class="fk-big-score">${fmt(finalScore)}</div><div class="fk-sub">${esc(cfg.scoreLabel || "Score")}</div>` +
          (isBest && prev !== null ? `<div class="fk-newbest">⭐ New personal best!</div>` : "") +
          (stats ? `<div class="fk-stats">${stats}</div>` : "") +
          `<div class="fk-saved" data-fk="saved">${savedText}</div>` +
          `<button class="fk-btn" type="button" data-fk="again">${sign("again")} Play again</button>` +
          `<button class="fk-btn fk-ghost" type="button" data-fk="menu">${sign("home")} Main menu</button>` +
          exitButton(),
        (root) => {
          bindExit(root);
          const again = root.querySelector('[data-fk="again"]');
          // A short guard so a frantic tap that ended the game does not
          // immediately start the next one.
          again.disabled = true;
          setTimeout(() => {
            again.disabled = false;
          }, 650);
          onTap(again, () => {
            if (!again.disabled) startRun();
          });
          onTap(root.querySelector('[data-fk="menu"]'), showTitle);
          countUp(root.querySelector(".fk-big-score"), finalScore);
        },
        "result",
      );
    }
    /* The score runs up to its number: a moment to look forward to. */
    function countUp(node, to) {
      if (reducedMotion || to < 5 || document.hidden) return;
      const from = performance.now();
      const step = (now) => {
        if (!node.isConnected) return;
        const k = Math.min(1, (now - from) / 900);
        node.textContent = fmt(Math.round(to * (1 - (1 - k) ** 3)));
        if (k < 1) requestAnimationFrame(step);
      };
      requestAnimationFrame(step);
    }
    function confetti() {
      if (reducedMotion) return "";
      const colors = ["#ffd166", "#ff7ab6", "#5ec8ff", "#7bd389", "#b388ff"];
      return `<div class="fk-confetti" aria-hidden="true">${Array.from({ length: 26 }, (_, i) =>
        `<i style="left:${(i * 37) % 100}%;background:${colors[i % 5]};animation-delay:${((i * 7) % 12) / 10}s;animation-duration:${2 + ((i * 5) % 9) / 6}s"></i>`).join("")}</div>`;
    }

    // The arcade page answers with the saved rank; show it on the card.
    window.addEventListener("message", (event) => {
      const msg = event.data;
      if (!msg || msg.source !== "arcade-host" || msg.slug !== slug) return;
      const saved = overlay.querySelector('[data-fk="saved"]');
      if (!saved) return;
      if (msg.type === "saved") {
        const who = inApp && playerName ? ` for ${playerName}` : "";
        saved.textContent = msg.rank
          ? `Saved${who}! #${msg.rank} on the family board 🎉`
          : `Saved${who} to the family scoreboard ✓`;
      } else if (msg.type === "error") {
        saved.style.color = "#c0392b";
        saved.textContent = "Couldn't save this score.";
      }
    });

    onTap(soundBtn, () => {
      sound.unlock();
      sound.setMuted(!sound.muted);
      renderSound();
      if (!sound.muted) sound.play("tap");
    });
    onTap(pauseBtn, pause);
    const hudExit = hud.querySelector('[data-fk="exit-hud"]');
    if (hudExit) onTap(hudExit, exitGame);

    document.addEventListener("visibilitychange", () => {
      if (document.hidden) pause();
    });
    // Only a hidden page pauses. "blur" fires inside the family app's nested
    // frames on ordinary taps, which paused games mid-move.
    window.addEventListener("keydown", (e) => {
      const tag = e.target && e.target.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || (e.target && e.target.isContentEditable)) return;
      if (e.key === "Escape" || e.key === "p" || e.key === "P") {
        if (state === "playing") pause();
        else if (state === "paused") resume();
      } else if (e.key === "m" || e.key === "M") {
        sound.unlock();
        sound.setMuted(!sound.muted);
        renderSound();
        if (!sound.muted) sound.play("tap");
      } else if ((e.key === "Enter" || e.key === " ") && tag !== "BUTTON") {
        if (state === "title") {
          const go = overlay.querySelector('[data-fk="go"]');
          if (go && !go.disabled) { e.preventDefault(); startRun(); }
        } else if (state === "over") {
          const again = overlay.querySelector('[data-fk="again"]');
          if (again && !again.disabled) { e.preventDefault(); startRun(); }
        }
      }
    });
    // No long-press menus, pinch zoom or double-tap zoom inside the game.
    document.addEventListener("contextmenu", (e) => e.preventDefault());
    document.addEventListener("gesturestart", (e) => e.preventDefault());
    document.addEventListener("dblclick", (e) => e.preventDefault());
    document.addEventListener("pointerdown", () => sound.unlock(), { passive: true });

    /* Canvas with correct device-pixel scaling. Drawing uses CSS pixels. */
    function canvas(onResize) {
      const c = el("canvas");
      stage.appendChild(c);
      const ctx = c.getContext("2d");
      const view = { canvas: c, ctx, w: 0, h: 0, dpr: 1 };
      function resize() {
        const rect = stage.getBoundingClientRect();
        // Cap at 2: Android tablets sit at 2.625-3.5, and every extra DPR
        // step is ~30-60% more fill-rate for pixels nobody can resolve.
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        view.w = Math.max(1, rect.width);
        view.h = Math.max(1, rect.height);
        view.dpr = dpr;
        c.width = Math.round(view.w * dpr);
        c.height = Math.round(view.h * dpr);
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        if (onResize) onResize(view);
      }
      view.resize = resize;
      window.addEventListener("resize", resize);
      if (window.visualViewport) window.visualViewport.addEventListener("resize", resize);
      resize();
      return view;
    }

    /* Pointer input in stage CSS pixels, one finger tracked at a time. */
    function pointer(target, handlers) {
      let activeId = null;
      const node = target || stage;
      const pos = (e) => {
        const r = node.getBoundingClientRect();
        return { x: e.clientX - r.left, y: e.clientY - r.top, id: e.pointerId, t: performance.now() };
      };
      node.addEventListener("pointerdown", (e) => {
        if (state !== "playing" || activeId !== null) return;
        activeId = e.pointerId;
        try {
          node.setPointerCapture(e.pointerId);
        } catch (_) {
          /* synthetic pointer */
        }
        e.preventDefault();
        if (handlers.down) handlers.down(pos(e), e);
      });
      node.addEventListener("pointermove", (e) => {
        if (e.pointerId !== activeId || state !== "playing") return;
        e.preventDefault();
        if (handlers.move) handlers.move(pos(e), e);
      });
      const end = (e) => {
        if (e.pointerId !== activeId) return;
        activeId = null;
        // Always release, even when the game paused mid-touch, so a finger
        // lifted during the pause card never stays "down".
        if (handlers.up) handlers.up(pos(e), e);
      };
      node.addEventListener("pointerup", end);
      node.addEventListener("pointercancel", end);
    }

    /* Game loop: update(dt) only while playing; render(dt) every frame so
     * the title and game-over screens keep their animated background. */
    function run(update, render) {
      updateFn = update;
      renderFn = render;
      if (rafId) return;
      lastFrame = performance.now();
      const frame = (now) => {
        rafId = requestAnimationFrame(frame);
        const dt = Math.min(1 / 30, Math.max(0, (now - lastFrame) / 1000));
        lastFrame = now;
        if (state === "playing" && updateFn) updateFn(dt);
        fx.update(state === "paused" ? 0 : dt);
        if (shakeT > 0) {
          shakeT = Math.max(0, shakeT - dt);
          if (shakeT === 0) shakeMag = 0;
        }
        if (renderFn) renderFn(dt);
      };
      rafId = requestAnimationFrame(frame);
    }

    /** Apply the current screen shake to a context (call inside save/restore). */
    function applyShake(ctx) {
      if (shakeT <= 0) return;
      const m = shakeMag * (shakeT / 0.25);
      ctx.translate((Math.random() - 0.5) * m, (Math.random() - 0.5) * m);
    }

    light.watch();
    post({ type: "ready", bridge: 1 });
    if (cfg.autoTitle !== false) setTimeout(showTitle, 0);

    const api = {
      canvas,
      pointer,
      // Leaves the game for the page it was opened from; null when there is none.
      // For games that hide the kit's own buttons.
      exit: canLeave ? exitGame : null,
      sheet: openSheet,
      onTap,
      oneTapOnce,
      run,
      start: startRun,
      gameOver,
      pause,
      resume,
      showTitle,
      setScore,
      addScore,
      setExtra,
      toast,
      haptic,
      shake,
      applyShake,
      sound,
      fx,
      player: playerName,
      get score() {
        return score;
      },
      get state() {
        return state;
      },
      get best() {
        return best();
      },
      get playing() {
        return state === "playing";
      },
    };
    // Test hook for scripts/family_games_check.mjs; harmless in play.
    window.__familyKit = api;
    return api;
  }

  /* The room's clock as this screen sees it: the offset of the quickest recent answers, so what the server
     says happens "at" a moment happens at that moment on every screen. */
  var seen = [];
  const clock = {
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

  /* Told at once: the server answers when something in the room changed, so every phone and the TV show
   it together (static/tv_stage.js does the same for the TV). Returns a function that ends it. */
  function watch(game, code, changed) {
    let on = true, rev = "";
    (async () => {
      while (on) {
        const sent = Date.now(), old = rev;
        let d = null;
        if (document.hidden) { await new Promise((r) => setTimeout(r, 1500)); continue; }
        try { d = await (await fetch(`/api/${game}/rooms/${encodeURIComponent(code)}/changes?since=${rev}`, { cache: "no-store" })).json(); } catch (_) { /* away */ }
        if (d && d.rev) {
          rev = d.rev;
          if (on && old && old !== rev) changed();
        }
        await new Promise((r) => setTimeout(r, !d || !d.rev ? 4000 : Date.now() - sent < 100 ? 100 : 0));
      }
    })();
    return () => { on = false; };
  }

  /* One id of this phone for every game, so the family scores know that whoever played Checkers
     also played Jubilee. An id an earlier version of a game made is kept. */
  function phone() {
    const read = (k) => { try { return localStorage.getItem(k); } catch (_) { return null; } };
    const id = phone.id || read("phone") || read("jl:device") || read("ck:device")
      || (window.crypto && crypto.randomUUID ? crypto.randomUUID() : `${Date.now().toString(36)}${Math.random().toString(36).slice(2)}`);
    phone.id = id;
    try { localStorage.setItem("phone", id); } catch (_) { /* kept for this visit only */ }
    return id;
  }

  window.FamilyKit = {
    create,
    phone,
    watch,
    clock,
    clamp,
    lerp,
    easeOutBack,
    easeOutCubic,
    roundRect,
    starPath,
    light,
    reducedMotion,
    share,
    stayAwake,
    sign,
    rand: (lo, hi) => lo + Math.random() * (hi - lo),
    randInt: (lo, hi) => Math.floor(lo + Math.random() * (hi - lo + 1)),
    pick: (arr) => arr[Math.floor(Math.random() * arr.length)],
    shuffle(arr) {
      for (let i = arr.length - 1; i > 0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        [arr[i], arr[j]] = [arr[j], arr[i]];
      }
      return arr;
    },
    fmt,
  };
})();
