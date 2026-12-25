#!/usr/bin/env python3
"""Build script for webOS ipk package.

Builds an installable .ipk file (ar archive with debian-binary, control.tar.gz,
data.tar.gz) in plain Python, without LG's tools.

The app package:
  - usr/palm/applications/<app id>/appinfo.json: type web, 1920x1080,
    handlesRelaunch, disableBackHistoryAPI, version, vendor, icon, largeIcon
  - usr/palm/applications/<app id>/index.html: opens /tv-home at the address
    given at build time, or the address in its launch parameters
    (webOSSystem.launchParams at start, event.detail at webOSRelaunch)
  - usr/palm/applications/<app id>/icon.png (80x80) and largeIcon.png (130x130),
    drawn by the script with Pillow
  - usr/palm/packages/<app id>/packageinfo.json
  - control: Architecture: all, version 1.0.0 (same as appinfo.json)
"""

import gzip
import hashlib
import io
import json
import os
import sys
import tarfile
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

#: One source of truth for the app id.
APP_ID = "com.alpaca.familygames"
APP_TITLE = "Family Games"
APP_VERSION = "1.1.1"
APP_VENDOR = "Alpaca"


#: The date of every file inside, always the same so that building twice gives the same bytes.
#: Never 0: a TV refuses a package with files from 1970 ("ipk verified failed", seen on webOS 5.6).
FILE_TIME = 1767225600


def _make_ar_member(name, data):
    """Build a 60-byte ar member header plus the data, padded to even length."""
    name_field = name[:16].ljust(16)
    # ar header: name(16) mtime(12) uid(6) gid(6) mode(8) size(10) magic(2)
    header = (
        name_field.encode("ascii")
        + b"0".ljust(12, b" ")
        + b"0".ljust(6, b" ")
        + b"0".ljust(6, b" ")
        + b"100644".ljust(8, b" ")  # with the file type: a TV refuses a bare 644
        + str(len(data)).encode("ascii").ljust(10, b" ")
        + b"\x60\x0a"
    )
    # Pad data to even length
    padded = data + (b"\n" if len(data) % 2 else b"")
    return header + padded


def _add_fixed(tar, src_path, arcname):
    """Add a file to the tar with fixed metadata, for deterministic output."""
    info = tar.gettarinfo(src_path, arcname=arcname)
    info.mtime = FILE_TIME
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    with open(src_path, "rb") as fh:
        tar.addfile(info, fh)


def _draw_icon(size):
    """A drawn icon (not blank): a gold TV on a violet rounded card."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    inset = size // 10
    # Violet card
    d.rounded_rectangle([inset, inset, size - inset, size - inset],
                        radius=size // 8, fill=(59, 13, 122, 255))
    # TV body (gold)
    tx0, ty0 = int(size * 0.22), int(size * 0.26)
    tx1, ty1 = int(size * 0.78), int(size * 0.62)
    d.rounded_rectangle([tx0, ty0, tx1, ty1], radius=max(2, size // 20), fill=(251, 191, 36, 255))
    # Screen (dark)
    m = max(2, size // 22)
    d.rounded_rectangle([tx0 + m, ty0 + m, tx1 - m, ty1 - m],
                        radius=max(1, size // 40), fill=(16, 21, 36, 255))
    # Play triangle on the screen
    cx, cy = (tx0 + tx1) // 2, (ty0 + ty1) // 2
    r = size // 10
    d.polygon([(cx - r // 2, cy - r), (cx - r // 2, cy + r), (cx + r, cy)], fill=(255, 255, 255, 255))
    # Stand (gold)
    leg = max(2, size // 20)
    d.rectangle([int(size * 0.44), ty1 + 1, int(size * 0.44) + leg, int(size * 0.78)], fill=(251, 191, 36, 255))
    d.rectangle([int(size * 0.34), int(size * 0.78), int(size * 0.66), int(size * 0.78) + leg],
                fill=(251, 191, 36, 255))
    return img


def main():
    # Resolve paths relative to the repo root
    repo_root = Path(__file__).resolve().parent.parent
    data_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else repo_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    # Determine the server address: use build-time arg or environment.
    # No hardcoded fallback: if no address is given, fail loudly.
    server_addr = os.getenv("WEBOS_SERVER_ADDR", "")
    if len(sys.argv) > 1:
        server_addr = sys.argv[1]
    if not server_addr:
        print("Error: WEBOS_SERVER_ADDR not set and no build-time address given.", file=sys.stderr)
        sys.exit(1)
    # The server's address; that of its TV page means the same. A build with the page's address asked
    # for /tv-home/api/... and could never reach the server.
    server_addr = server_addr.rstrip("/").removesuffix("/tv-home").rstrip("/")

    # Use a temp directory for all build artifacts so nothing touches the
    # arcade source tree.
    build_dir = Path(tempfile.mkdtemp(prefix="webos-build-"))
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
      document.addEventListener("visibilitychange", function () { if (!document.hidden && !frame.hidden) frame.focus(); });
      // Back on the page's first screen: the page itself cannot close the app.
      window.addEventListener("message", function (event) {
        if (event.origin !== new URL(SERVER).origin || !event.data) return;
        if (event.data.familyGames === "back") window.close();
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

      // Back key: keydown code 461, webOS back API if present
      function handleBack () {
        if (opened && target !== HOME) {
          // From a game back to the TV home page.
          target = HOME;
          opened = false;
          probeServer();
        } else {
          try { window.close(); } catch (e) {}
        }
      }

      document.addEventListener("keydown", function (e) {
        if (e.keyCode === 461) {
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

        # ---------- appinfo.json ----------
        appinfo = {
            "id": APP_ID,
            "version": APP_VERSION,
            "vendor": APP_VENDOR,
            "type": "web",
            "main": "index.html",
            "title": APP_TITLE,
            "icon": "icon.png",
            "largeIcon": "largeIcon.png",
            "handlesRelaunch": True,
            "disableBackHistoryAPI": True,
            "resolution": "1920x1080",
        }
        appinfo_path = build_dir / "appinfo.json"
        appinfo_path.write_text(json.dumps(appinfo, indent=2), encoding="utf-8")

        # ---------- icons (PNG, drawn by the script) ----------
        _draw_icon(80).save(build_dir / "icon.png", format="PNG")
        _draw_icon(130).save(build_dir / "largeIcon.png", format="PNG")

        # ---------- packageinfo.json ----------
        packageinfo = {
            "app": APP_ID,
            "id": APP_ID,
            "loc_name": APP_TITLE,
            "package_type": "app",
            "vendor": APP_VENDOR,
            "version": APP_VERSION,
        }
        packageinfo_path = build_dir / "packageinfo.json"
        packageinfo_path.write_text(json.dumps(packageinfo, indent=2), encoding="utf-8")

        # ---------- debian-binary ----------
        debian_binary = "2.0\n"
        debian_path = build_dir / "debian-binary"
        debian_path.write_text(debian_binary, encoding="utf-8")

        # ---------- control ----------
        control_path = build_dir / "control"
        control_content = (
            "Package: " + APP_ID + "\n"
            "Version: " + APP_VERSION + "\n"
            "Section: games/published\n"
            "Priority: optional\n"
            "Architecture: all\n"
            "Maintainer: " + APP_VENDOR + " <alpaca@example.com>\n"
            "Description: Family Games TV - Parable Party and Jubilee!\n"
        )
        control_path.write_text(control_content, encoding="utf-8")

        # ---------- control.tar.gz (deterministic) ----------
        control_tar_buf = io.BytesIO()
        with tarfile.open(fileobj=control_tar_buf, mode="w") as tar:
            _add_fixed(tar, control_path, "control")
        control_tar_buf.seek(0)
        control_tar_bytes = gzip.compress(control_tar_buf.read(), mtime=0)
        control_tar_buf.close()

        # ---------- data.tar.gz (deterministic, usr/palm layout) ----------
        tar_buf = io.BytesIO()
        with tarfile.open(fileobj=tar_buf, mode="w") as tar:
            _add_fixed(tar, index_path, "usr/palm/applications/" + APP_ID + "/index.html")
            _add_fixed(tar, appinfo_path, "usr/palm/applications/" + APP_ID + "/appinfo.json")
            _add_fixed(tar, build_dir / "icon.png", "usr/palm/applications/" + APP_ID + "/icon.png")
            _add_fixed(tar, build_dir / "largeIcon.png", "usr/palm/applications/" + APP_ID + "/largeIcon.png")
            _add_fixed(tar, packageinfo_path, "usr/palm/packages/" + APP_ID + "/packageinfo.json")
        tar_buf.seek(0)
        data_tar_bytes = gzip.compress(tar_buf.read(), mtime=0)
        tar_buf.close()

        # ---------- the .ipk: ar archive ----------
        ipk_path = data_dir / "family-games.ipk"
        with open(ipk_path, "wb") as ipk_file:
            ipk_file.write(b"!<arch>\n")
            debian_data = debian_path.read_bytes()
            ipk_file.write(_make_ar_member("debian-binary", debian_data))
            ipk_file.write(_make_ar_member("control.tar.gz", control_tar_bytes))
            ipk_file.write(_make_ar_member("data.tar.gz", data_tar_bytes))

        # Calculate checksums
        with open(ipk_path, "rb") as f:
            content_md5 = hashlib.md5(f.read()).hexdigest()

        print(f"Built {ipk_path}")
        print(f"IPK MD5: {content_md5}")
        print()
        print("To install on webOS Developer Mode (port 9922):")
        print("  ares-install --device <device> family-games.ipk")
        print("Developer Mode time must be extended or LG removes the app.")
    finally:
        import shutil
        shutil.rmtree(build_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
