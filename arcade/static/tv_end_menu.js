"use strict";
// Shared TV end-game menu: opens with Back during a game, offers
// "Keep playing", "Back to the games" and (with a TV key) "End the game"
// with a confirmation. Exactly one card is visible at a time: while the
// confirmation is shown the main card is hidden. Arrow keys, OK and the
// pointer remote (click on an option) all drive the same act values.

(function () {
  var MAIN_OPTS = [
    { label: "Keep playing", act: "keep" },
    { label: "Back to the games", act: "leave" },
    { label: "End the game", act: "end" }
  ];
  var CONFIRM_OPTS = [
    { label: "No, keep playing", act: "no" },
    { label: "Yes, end it", act: "yes" }
  ];

  function init(cfg) {
    var S = cfg.stage;  // TVStage: $, esc, wake, leave, xhr
    var $ = S.$;
    var tvKey = "", open = false, sel = 0, confirmOn = false;
    (function readTvKey() {
      var m = /[?&]tv_key=([^&]*)/.exec(location.search);
      tvKey = m ? decodeURIComponent(m[1]) : "";
    })();
    function count() { return tvKey ? 3 : 2; }
    function endPath() { return typeof cfg.endPath === "function" ? cfg.endPath() : cfg.endPath; }
    function leave() {
      if (typeof cfg.onLeave === "function") { cfg.onLeave(); return; }
      if (S.leave) S.leave();
    }

    function render() {
      var menu = $("tv-end-menu"), main = $("tv-end-main"), confirmBox = $("tv-end-confirm");
      if (!menu) return;
      var list = main.querySelector(".tv-end-list"), html = "", i;
      for (i = 0; i < count(); i++) {
        html += '<div class="tv-end-opt' + (i === sel ? " selected" : "") + '" data-act="' + MAIN_OPTS[i].act + '">' + MAIN_OPTS[i].label + '</div>';
      }
      list.innerHTML = html;
      var confirmList = confirmBox.querySelector(".tv-end-list");
      var chtml = "";
      for (i = 0; i < 2; i++) {
        chtml += '<div class="tv-end-opt' + (i === sel ? " selected" : "") + '" data-act="' + CONFIRM_OPTS[i].act + '">' + CONFIRM_OPTS[i].label + '</div>';
      }
      confirmList.innerHTML = chtml;
      menu.hidden = !open;
      main.hidden = confirmOn;   // main card hidden while the confirmation shows
      confirmBox.hidden = !confirmOn || !open;
      wire();
    }

    function end() {
      S.xhr("POST", endPath(), { tv_key: tvKey }, function (d) {
        openClose(false);
        if (d && d.success) leave();
      });
      render();
    }

    function actOn(a) {
      if (a === "keep") openClose(false);
      else if (a === "leave") { openClose(false); leave(); }
      else if (a === "end") { confirmOn = true; sel = 0; render(); }
      else if (a === "no") { confirmOn = false; render(); }
      else if (a === "yes") end();
    }

    function wire() {
      var opts = document.querySelectorAll("#tv-end-menu .tv-end-opt");
      for (var i = 0; i < opts.length; i++) {
        opts[i].onclick = function () {
          var a = this.getAttribute("data-act");
          if (a) actOn(a);
        };
      }
    }

    function openClose(o) {
      open = o; sel = 0; confirmOn = false;
      if (o && S.wake) S.wake();
      render();
    }

    function handleKey(key) {
      if (!open) return false;
      if (confirmOn) {
        if (key === "back") { confirmOn = false; render(); return true; }
        if (key === "ok") {
          if (sel === 1) end();
          else confirmOn = false;
          render();
          return true;
        }
        if (key === "left" || key === "right") { sel = 1 - sel; render(); return true; }
        return true;
      }
      if (key === "back") { openClose(false); return true; }
      if (key === "ok") { actOn(MAIN_OPTS[sel].act); return true; }
      if (key === "up" || key === "down") { sel = (sel + 1) % count(); render(); return true; }
      return true;
    }

    return { handleKey: handleKey, open: function () { openClose(true); } };
  }

  window.TVEndMenu = { init: init };
})();
