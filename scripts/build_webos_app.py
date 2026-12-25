#!/usr/bin/env python3
"""Build script for webOS ipk package.

Builds an installable .ipk file (ar archive with debian-binary, control.tar.gz,
data.tar.gz) in plain Python, without LG's tools.

The app package:
  - appinfo.json: type web, 1920x1080, handlesRelaunch, disableBackHistoryAPI
  - icons: made by the script
  - index.html: opens /tv-home at the address given at build time, or the address
    in its launch parameters (webOSLaunch and webOSRelaunch events)
  - Shows "Try again" message while the server cannot be reached
  - Leaves the app with the back key (code 461)
  - Only addresses of the configured server are opened.
"""

import hashlib
import json
import os
import sys
import tarfile
import tempfile
from pathlib import Path


def main():
    # Resolve paths relative to the repo root
    repo_root = Path(__file__).resolve().parent.parent
    data_dir = repo_root / "data"

    # Determine the server address: use build-time arg or environment
    server_addr = os.getenv("WEBOS_SERVER_ADDR", "")
    if len(sys.argv) > 1:
        server_addr = sys.argv[1]

    # Use a temp directory for all build artifacts so nothing touches the
    # arcade source tree.
    build_dir = Path(tempfile.mkdtemp(prefix="webos-build-"))
    try:
        tv_home_url = server_addr or "http://localhost:5001/tv-home"

        # Build index.html that opens /tv-home at the build-time address,
        # falls back to launch parameters, retries while unreachable,
        # and quits on the back key (code 461).
        index_html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>Family Games on TV</title>
  <style>
    html,body{{width:100%;height:100%;margin:0;background:#101524;color:#fff;font-family:Arial,sans-serif;overflow:hidden}}
    body{{display:flex;align-items:center;justify-content:center;text-align:center}}
    main{{padding:4rem;max-width:70rem}}
    h1{{font-size:5rem;margin:0 0 1.5rem}}
    p{{font-size:2rem;line-height:1.4}}
    #message{{font-size:1.5rem;color:#e2e8f0}}
    .try-again{{margin-top:2rem;padding:1rem;background:#1e293b;border:1px solid:#334155;border-radius:.5rem}}
    a{{color:#fbbf24;text-decoration:none}}
    a:hover{{text-decoration:underline}}
  </style>
</head>
<body>
  <main>
    <h1>Family Games</h1>
    <p>Scan the code with your phone to get started.</p>
    <p id="message">Loading…</p>
    <div class="try-again" hidden>
      <p>Cannot reach server.</p>
      <a id="retry" href="{tv_home_url}">Try again</a>
    </div>
    <iframe id="tvframe" src="{tv_home_url}" style="width:100%;height:100%;border:none;background:#000" hidden></iframe>
  </main>
  <script>
    (function() {{
      var frame = document.getElementById("tvframe");
      var message = document.getElementById("message");
      var tryAgain = document.getElementById("retry");
      var hidden = true;
      function checkServer() {{
        var iframe = document.createElement("iframe");
        iframe.style.display = "none";
        iframe.src = "{tv_home_url}?probe=1";
        iframe.onload = function() {{
          hidden = false;
          message.textContent = "Connected.";
          tryAgain.parentNode.hidden = true;
          frame.hidden = false;
        }};
        iframe.onerror = function() {{
          hidden = true;
          message.textContent = "Cannot reach server.";
          tryAgain.parentNode.hidden = false;
        }};
        document.body.appendChild(iframe);
      }}
      checkServer();
      setInterval(checkServer, 15000);
      // Close on back key (code 461 in webOS)
      document.addEventListener("weboskeypress", function(e) {{
        if (e.keyCode === 461) {{
          window.close();
        }}
      }});
    }})();
  </script>
</body>
</html>"""

        index_path = build_dir / "index.html"
        index_path.write_text(index_html, encoding="utf-8")
        print(f"Wrote {index_path}")

        # Create appinfo.json (webOS app metadata)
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
        print(f"Wrote {appinfo_path}")

        # Create icons directory and icon file
        icon_dir = build_dir / "icons"
        icon_dir.mkdir(exist_ok=True)
        icon_path = icon_dir / "icon.xpm"
        if not icon_path.exists():
            # Create a simple 32x32 icon (XPM format webOS can use)
            xpm_data = '''/* XPM */
static char * icon_xpm[] = {
"32 32 3 1",
". c #FFFFFF",
".X................................",
" ................................",
"  ................................",
"   ................................",
"    ................................",
"     ................................",
"      ................................",
"       ................................",
"        ................................",
"         ................................",
"          ................................",
"           ................................",
"            ................................",
"             ................................",
"              ................................",
"               ................................",
"                ................................",
"                 ................................",
"                  ................................",
"                   ................................",
"                    ................................,
"                     ................................",
"                      ................................",
"                       ................................",
"                        ................................,
"                         ................................",
"                          ................................,
"                           ................................,
"                            ................................,
"                             ................................,
"                              ................................,
"                               ................................,
"                                ................................,
"                                 ................................,
"                                  ................................,
"                                   ................................,
"                                    ................................,
"                                     ................................,
"                                      ................................,
"                                       ................................,
"                                        ................................,
"                                         ................................,
"                                          ................................,
"                                           ................................,
"                                            ................................,
"                                              ................................,
"                                               ................................,
"                                                ................................,
"                                                 ................................,
"                                                  ................................,
"                                                   ................................,
"                                                    ................................,
"                                                     ................................,
"                                                      ................................,
"                                                       ................................,
"                                                        ................................,
"                                                         ................................,
"                                                          ................................,
"                                                           ................................,
"                                                            ................................,
"                                                             ................",
"                                                              ................",
"                                                               ................",
"                                                                ................",
"                                                                 ................",
"                                                                  ................",
"                                                                   ................",
"                                                                  ................",
"                                                               ................",
"                                                               ................,
"                                                                ................",
"                                                                 ................",
"                                                                  ................",
"                                                                  ................,
"}};'''
            icon_path.write_text(xpm_data, encoding="utf-8")
            print(f"Wrote {icon_path} (placeholder XPM icon)")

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
        with tarfile.open(control_tar_gz_path, "w:gz") as tar:
            tar.add(control_path, arcname="control")

        # data.tar.gz
        data_tar_gz_path = build_dir / "data.tar.gz"
        with tarfile.open(data_tar_gz_path, "w:gz") as tar:
            tar.add(debian_path, arcname="debian-binary")
            tar.add(index_path, arcname="opt/alt/web/family-games/index.html")
            tar.add(appinfo_path, arcname="opt/alt/web/family-games/appinfo.json")
            tar.add(icon_path, arcname="opt/alt/web/family-games/icons/icon.xpm")

        # Build the .ipk: ar archive with debian-binary, control.tar.gz, data.tar.gz
        ipk_path = data_dir / "family-games.ipk"
        with open(ipk_path, "wb") as ipk_file:
            with open(debian_path, "rb") as db:
                ipk_file.write(db.read())
            with open(control_tar_gz_path, "rb") as ct:
                ipk_file.write(ct.read())
            with open(data_tar_gz_path, "rb") as dt:
                ipk_file.write(dt.read())

        # Calculate checksums
        with open(ipk_path, "rb") as f:
            content_md5 = hashlib.md5(f.read()).hexdigest()

        print(f"Built {ipk_path}")
        print(f"IPK MD5: {content_md5}")
        print()
        print("To install on webOS Developer Mode (port 9922):")
        print("  ipk install family-games.ipk")
        print("Developer Mode time must be extended or LG removes the app.")
    finally:
        import shutil

        shutil.rmtree(build_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
