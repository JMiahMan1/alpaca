#!/usr/bin/env python3
"""Build script for webOS ipk package.

Builds an installable .ipk file (ar archive with debian-binary, control.tar.gz,
data.tar.gz) in plain Python, without LG's tools.

The app package:
  - appinfo.json: type web, 1920x1080, handlesRelaunch, disableBackHistoryAPI
  - icons: made by the script
  - index.html: opens /tv-home at the address given at build time, or the address
    in its launch parameters (webOSLaunch and webOSRelaunch events)
  - Shows a clear message with "Try again" while the server cannot be reached
  - Leaves the app with the back key (code 461)
  - Only addresses of the configured server are opened.
"""

import hashlib
import gzip
import io
import json
import os
import sys
import tarfile
import tempfile
from pathlib import Path


def _make_ar_member(name, data):
    """Build a 60-byte ar member header plus the data, padded to even length."""
    name_field = name[:16].ljust(16)
    # ar header: name(16) mtime(12) uid(6) gid(6) mode(8) size(10) magic(2)
    header = (
        name_field.encode("ascii")
        + b"0".ljust(12, b" ")
        + b"0".ljust(6, b" ")
        + b"0".ljust(6, b" ")
        + b"644".ljust(8, b" ")
        + str(len(data)).encode("ascii").ljust(10, b" ")
        + b"\x60\x0a"
    )
    # Pad data to even length
    padded = data + (b"\n" if len(data) % 2 else b"")
    return header + padded


def main():
    # Resolve paths relative to the repo root
    repo_root = Path(__file__).resolve().parent.parent
    data_dir = repo_root / "data"
    data_dir.mkdir(exist_ok=True)

    # Determine the server address: use build-time arg or environment.
    # No hardcoded fallback: if no address is given, fail loudly.
    server_addr = os.getenv("WEBOS_SERVER_ADDR", "")
    if len(sys.argv) > 1:
        server_addr = sys.argv[1]
    if not server_addr:
        print("Error: WEBOS_SERVER_ADDR not set and no build-time address given.", file=sys.stderr)
        sys.exit(1)

    # Use a temp directory for all build artifacts so nothing touches the
    # arcade source tree.
    build_dir = Path(tempfile.mkdtemp(prefix="webos-build-"))
    try:
        tv_home_url = server_addr.rstrip("/") + "/tv-home"

        # Build index.html that opens /tv-home at the build-time address,
        # falls back to launch parameters (webOSLaunch/webOSRelaunch),
        # retries while unreachable, and quits on the back key (code 461).
        # Only URLs of the configured server are opened.
        index_html = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>Family Games on TV</title>
  <style>
    html,body{width:100%;height:100%;margin:0;background:#101524;color:#fff;font-family:Arial,sans-serif;overflow:hidden}
    body{display:flex;align-items:center;justify-content:center;text-align:center;position:relative}
    main{width:100%;height:100%;display:flex;flex-direction:column;align-items:center;justify-content:center;padding:0;box-sizing:border-box}
    h1{font-size:5rem;margin:0 0 1rem}
    p{font-size:2rem;line-height:1.4;margin:0.5rem 0}
    #message{font-size:1.5rem;color:#e2e8f0}
    .try-again{margin-top:2rem;padding:1rem;background:#1e293b;border:1px solid #475569;border-radius:.5rem}
    a{color:#fbbf24;text-decoration:none}
    a:hover{text-decoration:underline}
    #tvframe{width:100%;height:100%;border:none;background:#000;display:none}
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
    <iframe id="tvframe" title="Game on TV"></iframe>
  </main>
  <script>
    (function() {
      "use strict";
      var SERVER = """ + json.dumps(tv_home_url) + """;
      var CONFIGURED_HOST = """ + json.dumps(server_addr.split("://")[-1].split("/")[0]) + """;
      var frame = document.getElementById("tvframe");
      var message = document.getElementById("message");
      var retryLink = document.getElementById("retry");
      var tryAgain = document.getElementsByClassName("try-again")[0];
      var currentUrl = "";
      var probeTimer = null;

      function hostOf (url) {
        try { return new URL(url).host; } catch (e) { return ""; }
      }

      function isConfigured (url) {
        return hostOf(url) === CONFIGURED_HOST;
      }

      function showFrame (url) {
        if (!isConfigured(url)) return;
        currentUrl = url;
        frame.src = url;
        frame.style.display = "";
        message.style.display = "none";
        tryAgain.style.display = "none";
      }

      function showWaiting () {
        currentUrl = "";
        frame.src = "";
        frame.style.display = "none";
        message.style.display = "";
        message.textContent = "Loading\u2026";
        tryAgain.style.display = "none";
      }

      function showCannotReach () {
        currentUrl = "";
        frame.src = "";
        frame.style.display = "none";
        message.style.display = "";
        message.textContent = "Cannot reach server.";
        tryAgain.style.display = "";
      }

      function checkServer () {
        if (probeTimer) clearTimeout(probeTimer);
        var xhr = new XMLHttpRequest();
        xhr.open("GET", SERVER + "?probe=" + Date.now(), true);
        xhr.timeout = 5000;
        xhr.onload = function () {
          if (xhr.status >= 200 && xhr.status < 300) {
            if (currentUrl) {
              showFrame(currentUrl);
            } else {
              showWaiting();
            }
          } else {
            showCannotReach();
          }
        };
        xhr.onerror = xhr.ontimeout = function () {
          showCannotReach();
          probeTimer = setTimeout(checkServer, 15000);
        };
        xhr.send(null);
      }

      retryLink.addEventListener("click", function (e) {
        e.preventDefault();
        checkServer();
      });

      function onLaunch (event) {
        var detail = event.detail || {};
        var url = detail.url || detail.target || "";
        if (url && isConfigured(url)) {
          showFrame(url);
        }
      }

      window.addEventListener("webOSLaunch", onLaunch);
      window.addEventListener("webOSRelaunch", onLaunch);

      // Back key: keydown code 461, webOS back API if present
      function handleBack () {
        if (!currentUrl) {
          // Not in a game: close the app
          try { window.close(); } catch (e) {}
        } else {
          // Return to waiting screen instead of closing
          showWaiting();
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

      checkServer();
    })();
  </script>
</body>
</html>"""

        index_path = build_dir / "index.html"
        index_path.write_text(index_html, encoding="utf-8")

        # Create appinfo.json
        appinfo = {
            "id": "com.alpaca.familygames",
            "type": "web",
            "main": "index.html",
            "title": "Family Games",
            "icon": "icon.xpm",
            "handleRelaunch": True,
            "disableBackHistoryAPI": True,
            "resolution": "1920x1080",
        }
        appinfo_path = build_dir / "appinfo.json"
        appinfo_path.write_text(json.dumps(appinfo, indent=2), encoding="utf-8")

        # Create icon
        icon_dir = build_dir / "icons"
        icon_dir.mkdir(exist_ok=True)
        icon_path = icon_dir / "icon.xpm"
        xpm_data = """/* XPM */
static char * icon_xpm[] = {
"32 32 2 1",
"  c #000000",
". c #FFFFFF",
"                                ",
"                                ",
"                                ",
"                                ",
"                                ",
"                                ",
"                                ",
"                                ",
"                                ",
"                                ",
"                                ",
"                                ",
"                                ",
"                                ",
"                                ",
"                                ",
"                                ",
"                                ",
"                                ",
"                                ",
"                                ",
"                                ",
"                                ",
"                                ",
"                                ",
"                                ",
"                                ",
"                                ",
"                                ",
"                                ",
"                                ",
"                                ",
"                                ",
"                                ",
"                                ",
"                                ",
"                                "
};"""
        icon_path.write_text(xpm_data, encoding="utf-8")

        # debian-binary
        debian_binary = "2.0\n"
        debian_path = build_dir / "debian-binary"
        debian_path.write_text(debian_binary, encoding="utf-8")

        # control.tar.gz
        control_path = build_dir / "control"
        control_content = """Package: com.alpaca.familygames
Version: 1.0
Section: games/published
Priority: optional
Architecture: mips64el
Maintainer: Alpaca <alpaca@example.com>
Description: Family Games TV - Parable Party and Jubilee!
"""
        control_path.write_text(control_content, encoding="utf-8")

        control_tar_gz_path = build_dir / "control.tar.gz"
        # control.tar.gz - deterministic gzip with fixed tar metadata
        control_tar_gz_path = build_dir / "control.tar.gz"
        control_tar_buf = io.BytesIO()
        fixed_mtime = 0
        with tarfile.open(fileobj=control_tar_buf, mode="w") as tar:
            info = tar.gettarinfo(control_path, arcname="control")
            info.mtime = fixed_mtime
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            with open(control_path, "rb") as fh:
                tar.addfile(info, fh)
        control_tar_buf.seek(0)
        control_tar_bytes = gzip.compress(control_tar_buf.read(), mtime=0)
        control_tar_buf.close()

        # data.tar.gz - deterministic gzip with fixed tar metadata
        data_tar_gz_path = build_dir / "data.tar.gz"
        tar_buf = io.BytesIO()
        with tarfile.open(fileobj=tar_buf, mode="w") as tar:
            def _add_fixed(src_path, arcname):
                info = tar.gettarinfo(src_path, arcname=arcname)
                info.mtime = fixed_mtime
                info.uid = 0
                info.gid = 0
                info.uname = ""
                info.gname = ""
                with open(src_path, "rb") as fh:
                    tar.addfile(info, fh)
            _add_fixed(debian_path, "debian-binary")
            _add_fixed(index_path, "opt/alt/web/family-games/index.html")
            _add_fixed(appinfo_path, "opt/alt/web/family-games/appinfo.json")
            _add_fixed(icon_path, "opt/alt/web/family-games/icons/icon.xpm")
        tar_buf.seek(0)
        data_tar_bytes = gzip.compress(tar_buf.read(), mtime=0)
        tar_buf.close()
        data_tar_gz_path.write_bytes(data_tar_bytes)

        # Build the .ipk: ar archive (use in-memory bytes, not files)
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
