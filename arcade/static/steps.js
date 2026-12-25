/* The sound of each piece walking, for the TV and the phones (inlined into phone games by family.py).
   Every piece has its own voice. A walk climbs a small tune and gets softer the longer it goes, and no
   two steps are quite the same, so a long evening of dice does not wear on anybody. ES5: TVs run it.
   out: { tone(freq, seconds, type, volume, delay, slideTo), noise(seconds, filter, freq, volume, delay) } */
(function () {
  "use strict";
  var TUNE = [0, 2, 4, 7, 9, 12, 9, 7, 4, 7, 9, 12];   // semitones: five notes that never clash
  var VOICES = {
    ark: function (o, p, v) { o.tone(150 * p, 0.16, "triangle", 0.42 * v, 0, 105 * p); o.noise(0.07, "lowpass", 420, 0.2 * v, 0); },          // a wooden hull
    dove: function (o, p, v) { o.noise(0.05, "bandpass", 2100, 0.13 * v, 0); o.noise(0.05, "bandpass", 1700, 0.12 * v, 0.06); o.tone(620 * p, 0.1, "sine", 0.1 * v, 0.03, 760 * p); },  // wings
    menorah: function (o, p, v) { o.tone(660 * p, 0.34, "sine", 0.17 * v, 0); o.tone(1650 * p, 0.2, "sine", 0.05 * v, 0); },                 // brass
    star: function (o, p, v) { o.tone(1047 * p, 0.2, "sine", 0.11 * v, 0); o.tone(1568 * p, 0.24, "sine", 0.06 * v, 0.05); },                // a twinkle
    scroll: function (o, p, v) { o.noise(0.11, "highpass", 2600 * p, 0.1 * v, 0); o.tone(330 * p, 0.07, "triangle", 0.16 * v, 0.03); },      // parchment
    fish: function (o, p, v) { o.tone(300 * p, 0.12, "sine", 0.26 * v, 0, 640 * p); o.tone(420 * p, 0.07, "sine", 0.1 * v, 0.07, 800 * p); }, // a bubble
    cup: function (o, p, v) { o.tone(880 * p, 0.16, "triangle", 0.12 * v, 0); o.tone(2210 * p, 0.09, "sine", 0.05 * v, 0); },                // a clink
    trumpet: function (o, p, v) { o.tone(392 * p, 0.1, "sawtooth", 0.07 * v, 0); o.tone(784 * p, 0.1, "triangle", 0.07 * v, 0); }            // a short toot
  };
  function wobble(by) { return 1 + (Math.random() * 2 - 1) * by; }
  window.FamilySteps = {
    voices: VOICES,
    /* Step ``n`` (from 0) of a walk; ``last`` lands. */
    step: function (piece, n, last, out) {
      var voice = VOICES[piece] || VOICES.ark;
      var pitch = Math.pow(2, TUNE[n % TUNE.length] / 12) * wobble(0.012);
      voice(out, pitch, Math.max(0.4, 1 - n * 0.07) * wobble(0.12));
      if (last) { out.tone(120, 0.18, "sine", 0.3, 0.05, 60); out.noise(0.06, "lowpass", 520, 0.12, 0.05); }
    },
    /* How loud a sound may be that was just heard: each repeat within half a minute is softer. */
    hush: (function () {
      var heard = {};
      return function (name) {
        var now = new Date().getTime(), h = heard[name] || (heard[name] = { at: 0, n: 0 });
        h.n = now - h.at > 30000 ? 0 : Math.min(6, h.n + 1);
        h.at = now;
        return Math.pow(0.86, h.n);
      };
    })()
  };
})();
