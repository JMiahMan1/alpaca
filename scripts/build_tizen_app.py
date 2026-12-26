#!/usr/bin/env python3
"""Build script for Tizen WGT package.

Builds an installable .wgt file (ZIP with config.xml, index.html, icon) in plain Python,
without Tizen's tools. The app package:
  - config.xml: tv profile, package and application id, version, landscape, internet access
    and the address of the games server allowed to load and navigate, the privileges for
    internet, tv.inputdevice, and power/screensaver
  - index.html: opens /tv-home at the address given at build time
  - icon.png (80x80) and icon@2x.png (120x120), drawn by the script with Pillow
  - The .wgt is a ZIP archive (MIME type application/x-wgt)

Same bytes when built twice (deterministic mtimes). Refuse an address that is not http(s).
"""

import hashlib
import json
import os
import sys
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from app_icon import draw_icon

#: One source of truth for the app id.
APP_ID = "com.alpaca.familygames"
APP_TITLE = "Family Games"
APP_VERSION = "1.1.1"
APP_VENDOR = "Alpaca"

#: The date of every file inside, always the same so that building twice gives the same bytes.
#: Never 0: a TV refuses a package with files from 1970.
FILE_TIME = 1767225600


def main():
    # Resolve paths relative to the repo root
    repo_root = Path(__file__).resolve().parent.parent
    if len(sys.argv) < 2:
        print("Usage: build_tizen_app.py <https address> <folder>", file=sys.stderr)
        sys.exit(1)

    # Determine the server address: build-time arg, TIZEN_SERVER_ADDR, or the
    # deliberately documented WEBOS_SERVER_ADDR alias for existing build calls.
    # No hardcoded fallback: if no address is given, fail loudly.
    if len(sys.argv) >= 3:
        server_addr = sys.argv[1]
        source = "build-time argument"
        folder = sys.argv[2]
    else:
        folder = sys.argv[1]
        server_addr = os.getenv("TIZEN_SERVER_ADDR", "").strip()
        source = "TIZEN_SERVER_ADDR" if server_addr else ""
        if not server_addr:
            server_addr = os.getenv("WEBOS_SERVER_ADDR", "").strip()
            source = "WEBOS_SERVER_ADDR (deliberate alias for TIZEN_SERVER_ADDR)" if server_addr else ""
    if not server_addr:
        print("Error: no server address passed and neither TIZEN_SERVER_ADDR nor WEBOS_SERVER_ADDR set.", file=sys.stderr)
        sys.exit(1)
    print(f"Server address from {source}: {server_addr}")
    # The server's address; that of its TV page means the same.
    # Validate that it is http(s) before creating any output directory, so an
    # invalid address leaves nothing behind.
    if not server_addr.startswith(("http://", "https://")):
        print("Error: server address must be http(s).", file=sys.stderr)
        sys.exit(1)
    # Strip trailing slash
    server_addr = server_addr.rstrip("/")
    data_dir = Path(folder)
    data_dir.mkdir(parents=True, exist_ok=True)

    # Build artifacts go inside the worktree and are removed afterwards; never
    # write a scratch directory into the system /tmp.
    build_dir = repo_root / ".tmp" / "tizen-build"
    build_dir.mkdir(parents=True, exist_ok=True)
    try:
        # ---------- index.html ----------
        index_html = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>Family Games on TV</title>
  <style>
    html,body{width:100%;height:100%;margin:0;background:#101524;color:#fff;font-family:Arial,sans-serif;overflow:hidden}
    body{display:flex;align-items:center;justify-content:center;text-align:center}
    main{width:100%;height:100%;display:flex;flex-direction:column;align-items:center;justify-content:center;padding:0;box-sizing:border-box}
    h1{font-size:5rem;margin:0 0 1rem}
    p{font-size:2rem;line-height:1.4;margin:0.5rem 0}
    #message{font-size:1.5rem;color:#e2e8f0}
    .try-again{margin-top:2rem;padding:1rem;background:#1e293b;border:1px solid #475569;border-radius:.5rem}
    a{color:#fbbf24;text-decoration:none}
    a:hover{text-decoration:underline}
    #tvframe{position:fixed;left:0;top:0;width:100%;height:100%;border:none;background:#000}
    [hidden]{display:none!important}
  </style>
</head>
<body>
  <main>
    <h1>Family Games</h1>
    <p>Scan the code with your phone to get started.</p>
    <p id="message">Loading…</p>
    <div class="try-again" hidden>
      <p>Cannot reach server.</p>
      <a id="retry" href="#">Try again</a>
    </div>
    <iframe id="tvframe" title="Game on TV" hidden></iframe>
  </main>
  <script>
    (function() {
      "use strict";
      var SERVER = """ + json.dumps(server_addr) + """;
      var HOME = SERVER + "/tv-home";
      var CLIENT = """ + json.dumps(APP_ID) + """;
      var target = HOME;  // the page to show; a launch parameter may name a game's page
      var frame = document.getElementById("tvframe");
      var message = document.getElementById("message");
      var retryLink = document.getElementById("retry");
      var tryAgain = document.querySelector(".try-again");
      var opened = false;

      // A TV app page has no web origin: an XHR to the server is refused by
      // CORS. Probe with an <img> of a small picture the server serves; the
      // load/error events work across origins.
      function probe (url) {
        var img = new Image();
        img.onload = function () { onReachable(); };
        img.onerror = function () { onUnreachable(); };
        img.src = url;
      }

      function onReachable () {
        // Open the wanted page in the frame as soon as the server answers.
        if (!opened) {
          opened = true;
          frame.src = target;
        }
        frame.hidden = false;
        frame.focus();  // the remote's keys go to the page
        message.hidden = true;
        tryAgain.hidden = true;
      }

      function onUnreachable () {
        frame.hidden = true;
        message.hidden = false;
        message.textContent = "Cannot reach server.";
        tryAgain.hidden = false;
        setTimeout(probeServer, 15000);  // keep trying by itself
      }

      function probeServer () {
        // A small picture the arcade serves (the join QR SVG): an img load
        // event works across origins where XHR would be refused by CORS.
        probe(SERVER + "/api/tv-home/join.svg");
      }

      retryLink.addEventListener("click", function (e) {
        e.preventDefault();
        probeServer();
      });

      // Launch parameters: webOSSystem.launchParams (JSON text) at the start,
      // event.detail at webOSRelaunch. Only URLs of the configured server are
      // ever opened.
      function applyLaunchParams (raw) {
        if (!raw) return;
        var params = raw;
        if (typeof raw === "string") {
          try { params = JSON.parse(raw); } catch (e) { return; }
        }
        var url = params && (params.contentTarget || params.url || params.target);
        if (!url || typeof url !== "string") return;
        var page;
        try { page = new URL(url); } catch (e) { return; }
        // Scheme, host and port must all be the server's own.
        if (page.origin !== new URL(SERVER).origin) return;
        target = page.href;
        opened = false;
      }

      frame.addEventListener("load", function () { frame.focus(); });
      window.addEventListener("focus", function () { if (!frame.hidden) frame.focus(); });
      // A key that lands here was meant for the page in the frame.
      document.addEventListener("keydown", function () { if (!frame.hidden) frame.focus(); });
      window.addEventListener("visibilitychange", function () { if (!document.hidden && !frame.hidden) frame.focus(); });
      function exitApp () {
        try {
          if (window.tizen && window.tizen.application && window.tizen.application.getCurrentApplication) {
            window.tizen.application.getCurrentApplication().exit();
            return;
          }
        } catch (e) {}
        try { window.close(); } catch (e) {}
      }

      // Back on the page's first screen: the page itself cannot close the app.
      window.addEventListener("message", function (event) {
        if (event.origin !== new URL(SERVER).origin || !event.data) return;
        if (event.data.familyGames === "exit") { exitApp(); return; }
        if (event.data.familyGames === "back") {
          // Return to the TV home page instead of closing the app; only
          // familyGames:exit closes it.
          target = HOME;
          opened = false;
          probeServer();
          return;
        }
        if (event.data.familyGames === "playing") playedAt = Date.now();
      });

      // The screensaver came up in the middle of a game: nobody presses the remote while a room plays on
      // phones. The TV asks before it starts one; while a game says it is being played (every half
      // minute) the answer is no. The menu alone still lets the screen rest.
      // Under a new name each start: the TV keeps the name of a page that is gone, refuses it to the next
      // one ("already registered") and then asks nobody.
      var playedAt = 0, screenSaver = null, saverName = CLIENT + "." + Date.now();
      function ask (method, params, answer) {
        var Bridge = window.WebOSServiceBridge || window.PalmServiceBridge;
        if (!Bridge) return null;
        var call = new Bridge();
        call.onservicecallback = function (text) {
          var reply = {};
          try { reply = JSON.parse(text); } catch (e) {}
          if (answer) answer(reply);
        };
        call.call("luna://com.webos.service.tvpower/power/" + method, JSON.stringify(params));
        return call;
      }
      try {
        screenSaver = ask("registerScreenSaverRequest", { subscribe: true, clientName: saverName }, function (reply) {
          window.__screenSaver = reply;
          if (reply.timestamp === undefined) return;
          ask("responseScreenSaverRequest", { clientName: saverName, ack: Date.now() - playedAt > 120000, timestamp: reply.timestamp });
        });
      } catch (e) {}

      window.addEventListener("webOSRelaunch", function (event) {
        applyLaunchParams(event.detail);
        probeServer();
      });

      try {
        if (typeof webOSSystem !== "undefined" && webOSSystem.launchParams) {
          applyLaunchParams(webOSSystem.launchParams);
        }
      } catch (e) {}

      // Back key: 461 on webOS, 10009 on Samsung Tizen, and GoBack/BrowserBack
      // on other TVs; the webOS back API is used when present.
      function handleBack () {
        if (opened && target !== HOME) {
          // From a game back to the TV home page.
          target = HOME;
          opened = false;
          probeServer();
        } else {
          exitApp();
        }
      }

      document.addEventListener("keydown", function (e) {
        if (e.keyCode === 461 || e.keyCode === 10009 || e.key === "GoBack" || e.key === "BrowserBack") {
          e.preventDefault();
          handleBack();
        }
      });

      if (typeof webOSSystem !== "undefined" && webOSSystem.platformBack) {
        webOSSystem.platformBack = handleBack;
      }

      probeServer();
    })();
  </script>
</body>
</html>"""

        index_path = build_dir / "index.html"
        index_path.write_text(index_html, encoding="utf-8")

        # ---------- config.xml ----------
        # Tizen WGT config.xml: tv profile, package and application id, version, landscape,
        # internet access and the address of the games server allowed to load and navigate,
        # the privileges for internet, tv.inputdevice, and power/screensaver.
        config_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<widget xmlns="http://www.w3.org/ns/widgets"
        xmlns:tizen="http://tizen.org/ns/widgets"
        id="http://alpaca.local/familygames"
        version="{APP_VERSION}"
        viewmodes="maximized">
  <tizen:application id="{APP_ID}.FamilyGames" package="{APP_ID}" required_version="2.3"/>
  <content src="index.html"/>
  <icon src="icon.png"/>
  <name>{APP_TITLE}</name>
  <tizen:profile name="tv-samsung"/>
  <tizen:setting screen-orientation="landscape" context-menu="enable" background-support="disable" encryption="disable" install-location="auto" hwkey-event="enable"/>
  <tizen:privilege name="http://tizen.org/privilege/internet"/>
  <tizen:privilege name="http://tizen.org/privilege/tv.inputdevice"/>
  <tizen:privilege name="http://tizen.org/privilege/power"/>
  <access origin="{server_addr}" subdomains="true"/>
</widget>"""

        config_path = build_dir / "config.xml"
        config_path.write_text(config_xml, encoding="utf-8")

        # ---------- icons (PNG, drawn by the script) ----------
        draw_icon(80).save(build_dir / "icon.png", format="PNG")
        draw_icon(120).save(build_dir / "icon@2x.png", format="PNG")

        # ---------- the .wgt: ZIP archive ----------
        # config.xml expects content at root (src="index.html") and icon at root (src="icon.png").
        # Use fixed timestamps/attrs so building twice gives the same bytes.
        fixed_dt = time.gmtime(FILE_TIME)[:6]
        wgt_path = data_dir / "family-games.wgt"
        with zipfile.ZipFile(wgt_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
            for name, path in [
                ("config.xml", config_path),
                ("index.html", index_path),
                ("icon.png", build_dir / "icon.png"),
                ("icon@2x.png", build_dir / "icon@2x.png"),
            ]:
                info = zipfile.ZipInfo(name, date_time=fixed_dt)
                info.compress_type = zipfile.ZIP_DEFLATED
                info.create_system = 3  # Unix
                info.external_attr = 0o644 << 16
                zf.writestr(info, Path(path).read_bytes())

        # Calculate checksums
        with open(wgt_path, "rb") as f:
            content_md5 = hashlib.md5(f.read()).hexdigest()

        print(f"Built {wgt_path}")
        print(f"WGT MD5: {content_md5}")
        print()
        print("To install on Samsung TV Tizen (see docs/family_games.md):")
        print("  1. Enable Developer Mode on the TV (Smart Hub > Apps > App Settings > 12345)")
        print("  2. Create a Samsung certificate in Tizen Studio with the TV's own DUID")
        print("  3. Sign: tizen package -t wgt -s <profile> -- " + str(wgt_path))
        print("  4. Connect with sdb and install: tizen install -n " + str(wgt_path) + " -t <TV-device>")
        print()
        print("This unsigned WGT has not been tried on a real Samsung TV yet. It must be")
        print("signed with the TV's certificate before the TV will install it.")

    finally:
        import shutil
        shutil.rmtree(build_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
