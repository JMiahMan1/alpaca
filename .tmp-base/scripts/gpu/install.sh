#!/bin/bash
# Install the driver repair, its check every minute, and the setting that keeps the NVIDIA cards free of a display.
set -euo pipefail
[ "$(id -u)" = 0 ] || { echo "run this with sudo" >&2; exit 1; }
D=$(cd "$(dirname "$0")" && pwd)
install -m 755 "$D/gpu-recover" "$D/gpu-watch" /usr/local/sbin/
install -m 755 "$D/two-card-check" /usr/local/bin/
install -m 644 "$D/gpu-watch.service" "$D/gpu-watch.timer" /etc/systemd/system/
install -m 644 "$D/nvdriver-no-display.conf" /etc/modprobe.d/
systemctl daemon-reload
systemctl enable --now gpu-watch.timer
echo "installed; the display setting counts from the next driver load"
