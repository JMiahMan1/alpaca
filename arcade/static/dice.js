/* The dice of the family games, for the TV and the phones (inlined into phone games by family.py).
   Each number has one strip of drawn pictures, a die tumbling to rest on it (scripts/render_dice.py),
   and only transforms move, so an old TV plays it as smoothly as a phone. ES5: TVs run it. */
(function () {
  "use strict";
  var FRAMES = 16, ready = {}, film = {};
  // A weak TV (html.lowfx) unpacks a strip anew for every throw, and the picture stands still meanwhile
  // (0.2 to 0.4 seconds on an LG). It gets the strips unpacked once, and draws each picture on a small canvas.
  function weak() { return /(^|\s)lowfx(\s|$)/.test(document.documentElement.className) && !!window.createImageBitmap; }
  function draw(cv, n, frame) {
    var b = film[n], w = b.width / FRAMES, g = cv.getContext("2d");
    if (cv.width !== Math.round(w)) { cv.width = Math.round(w); cv.height = b.height; } else g.clearRect(0, 0, cv.width, cv.height);
    g.drawImage(b, frame * w, 0, w, b.height, 0, 0, cv.width, cv.height);
  }
  function roll(cv, n, ms) {
    var t0 = null, at = -1;
    draw(cv, n, 0);
    window.requestAnimationFrame(function step(now) {
      if (t0 === null) t0 = now;
      var f = Math.min(FRAMES - 1, Math.floor((now - t0) / ms * FRAMES));
      if (f !== at) { at = f; draw(cv, n, f); }
      if (f < FRAMES - 1 && cv.parentNode) window.requestAnimationFrame(step);
    });
  }
  function src(n) { return "/static/dice/die-" + n + ".webp"; }
  function die(n) {
    var face = film[n] ? '<canvas class="fdFilm" role="img" aria-label="' + n + '"></canvas>' : '<img class="fdStrip" alt="' + n + '" src="' + src(n) + '">';
    return '<div class="fdDie"><div class="fdShadow"></div><div class="fdFly"><div class="fdWin">' + face + '</div></div></div>';
  }
  function style() {
    if (document.getElementById("fd-style")) return;
    var s = document.createElement("style");
    s.id = "fd-style";
    s.textContent = ".fdDice{display:flex;justify-content:center}.fdDie{position:relative;width:1em;height:1em}"
      + ".fdFly,.fdWin{position:absolute;left:0;top:0;width:100%;height:100%}.fdWin{overflow:hidden}"
      + ".fdStrip{position:absolute;left:0;top:0;width:" + FRAMES * 100 + "%;max-width:none;height:100%;transform:translateX(-" + 100 * (FRAMES - 1) / FRAMES + "%)}"
      + ".fdFilm{display:block;width:100%;height:100%}.fdFly{will-change:transform}"
      + ".fdShadow{position:absolute;left:12%;top:66%;width:80%;height:30%;border-radius:50%;background:radial-gradient(ellipse at 50% 50%,rgba(0,0,0,.55),rgba(0,0,0,0) 70%)}";
    document.head.appendChild(s);
  }
  window.FamilyDice = {
    MS: 1050,
    preload: function () {
      for (var n = 1; n <= 6; n++) if (!ready[n]) (function (n) {
        var im = ready[n] = new Image();
        if (weak()) im.onload = function () { window.createImageBitmap(im).then(function (b) { film[n] = b; }, function () {}); };
        im.src = src(n);
      })(n);
    },
    /* Two dice in ``host`` (their size is its font size). Thrown: they come in from the side, bounce and
       settle on the numbers; otherwise they lie there. */
    show: function (host, d1, d2, thrown) {
      style();
      host.innerHTML = '<div class="fdDice">' + die(d1) + die(d2) + "</div>";
      var films = host.querySelectorAll(".fdWin"), nums = [d1, d2];
      function filmOf(i) { return films[i].querySelector(".fdFilm"); }
      if (!thrown || !host.animate) { for (var j = 0; j < 2; j++) if (filmOf(j)) draw(filmOf(j), nums[j], FRAMES - 1); return; }
      var fly = host.querySelectorAll(".fdFly"), shade = host.querySelectorAll(".fdShadow");
      for (var i = 0; i < 2; i++) {
        var ms = 900 + i * 150, far = 250 + i * 60, k = 100 / FRAMES;
        fly[i].animate([
          { transform: "translate(" + far + "%,-130%)", easing: "cubic-bezier(.45,0,1,1)" },
          { transform: "translate(" + far * 0.5 + "%,0%)", offset: 0.34, easing: "cubic-bezier(0,0,.55,1)" },
          { transform: "translate(" + far * 0.25 + "%,-46%)", offset: 0.53, easing: "cubic-bezier(.45,0,1,1)" },
          { transform: "translate(" + far * 0.09 + "%,0%)", offset: 0.72, easing: "cubic-bezier(0,0,.55,1)" },
          { transform: "translate(" + far * 0.03 + "%,-10%)", offset: 0.85, easing: "cubic-bezier(.45,0,1,1)" },
          { transform: "translate(0%,0%)" }], { duration: ms, fill: "backwards" });
        shade[i].animate([
          { transform: "translate(" + far + "%,0) scale(.5)", opacity: 0.2 },
          { transform: "translate(" + far * 0.5 + "%,0) scale(1)", opacity: 1, offset: 0.34 },
          { transform: "translate(" + far * 0.25 + "%,0) scale(.7)", opacity: 0.45, offset: 0.53 },
          { transform: "translate(" + far * 0.09 + "%,0) scale(1)", opacity: 1, offset: 0.72 },
          { transform: "translate(0,0) scale(1)", opacity: 1 }], { duration: ms, fill: "backwards" });
        if (filmOf(i)) { roll(filmOf(i), nums[i], ms); continue; }
        films[i].firstChild.animate([{ transform: "translateX(0%)" }, { transform: "translateX(-" + 100 + "%)" }],
          { duration: ms, easing: "steps(" + FRAMES + ")", fill: "backwards" });
      }
    }
  };
})();
