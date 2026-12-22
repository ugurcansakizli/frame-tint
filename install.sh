#!/bin/bash
# Frame Tint v2 one-command installer.
# Run ON THE STEAM FRAME (Desktop Mode terminal or SSH):
#   bash install.sh                 # build & install (no root required)
#   bash install.sh --restart       # also restart SteamVR at the end so the camera driver loads immediately
#   bash install.sh --pc ADDRESS    # get colors from pc/colorize_server.py on this PC (several addresses: a,b,c)
# Override install path with FT_HOME=/some/folder.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

AUTO_RESTART=0
PC=""
while [ $# -gt 0 ]; do
  case "$1" in
    --restart) AUTO_RESTART=1 ;;
    --pc) PC="${2:-}"; shift ;;
    *) echo "PROBLEM: unknown option $1" >&2; exit 1 ;;
  esac
  shift || true
done
if [ -n "$PC" ] && ! [[ "$PC" =~ ^[A-Za-z0-9._-]+(:[0-9]+)?(,[A-Za-z0-9._-]+(:[0-9]+)?)*$ ]]; then
  echo "PROBLEM: --pc needs an address like 192.168.1.20:8765" >&2; exit 1
fi

ROOT="${FT_HOME:-$HOME/.local/share/frametint}"
BIN="$HOME/.local/bin"
APPS="$HOME/.local/share/applications"
CFG="$HOME/.config/frametint"
VRPATHREG=/opt/steamvr/bin/linuxarm64/vrpathreg
VRSETTINGS="$HOME/.config/openvr/config/steamvr.vrsettings"

die() { echo "PROBLEM: $*" >&2; exit 1; }

[ "$(uname -m)" = aarch64 ] && [ -x "$VRPATHREG" ] || die "this installer is for the Valve Steam Frame (SteamOS aarch64 with SteamVR in /opt/steamvr)"
for t in g++ gcc python3 curl; do
  command -v "$t" >/dev/null || die "'$t' is missing; install it first"
done
[ -e /persist/xrservice.json ] || echo "note: /persist/xrservice.json (lens calibration) not found; Frame Tint needs it to run"

echo "== [1/5] Building native binaries (driver, ftgrab, ftoverlay + Vulkan shader)"
bash scripts/build.sh

echo "== [2/5] Installing into $ROOT"
mkdir -p "$ROOT"/{bin,lib,models,share,driver/frametint/bin/linuxarm64} "$BIN" "$APPS" "$CFG"
install -m 755 build/ftgrab build/ftoverlay "$ROOT/bin/"
install -m 755 build/driver_frametint.so "$ROOT/driver/frametint/bin/linuxarm64/"
cat > "$ROOT/driver/frametint/driver.vrdrivermanifest" <<'EOF'
{
	"alwaysActivate": true,
	"name": "frametint",
	"directory": "",
	"resourceOnly": false,
	"hmd_presence": []
}
EOF
rm -rf "$ROOT/lib/frametint"
cp -rf src/frametint "$ROOT/lib/"
cp -f src/server/*.py "$ROOT/lib/"
cp -rf share/. "$ROOT/share/"
[ -f "$CFG/frametint.conf" ] || cp config/frametint.conf "$CFG/frametint.conf"
if [ -n "$PC" ]; then
  sed -i -e '/^[[:space:]]*FT_REMOTE=/d' -e '$a\' "$CFG/frametint.conf"  # $a\ ends the last line if it was not
  printf 'FT_REMOTE=%s\n' "$PC" >> "$CFG/frametint.conf"
  echo "colors will come from the PC at $PC"
fi
install -m 755 launcher/frametint-start launcher/frametint-stop "$BIN/"
sed "s#@BIN@#$BIN#; s#@ROOT@#$ROOT#" launcher/frametint.desktop.in > "$APPS/frametint.desktop"
command -v update-desktop-database >/dev/null && update-desktop-database "$APPS" 2>/dev/null || true

echo "== [3/5] Setting up Python environment (requires internet)"
[ -x "$ROOT/venv/bin/python" ] || python3 -m venv "$ROOT/venv"
"$ROOT/venv/bin/pip" install --quiet --upgrade pip
"$ROOT/venv/bin/pip" install --quiet -r requirements.txt

echo "== [4/5] Registering & enabling camera driver in SteamVR"
STUB="$(mktemp -d)"
printf '#!/bin/sh\nexit 0\n' > "$STUB/xdg-open"
chmod 755 "$STUB/xdg-open"
PATH="$STUB:$PATH" "$VRPATHREG" adddriver "$ROOT/driver/frametint" >/dev/null 2>&1 || { rm -rf "$STUB"; die "vrpathreg adddriver failed"; }
rm -rf "$STUB"

# Ensure driver_frametint is not disabled in steamvr.vrsettings
if [ -f "$VRSETTINGS" ]; then
  python3 - "$VRSETTINGS" <<'PY'
import json, sys
p = sys.argv[1]
try:
    d = json.load(open(p, "r", encoding="utf-8"))
    if d.get("driver_frametint", {}).get("enable") is False:
        d["driver_frametint"]["enable"] = True
        json.dump(d, open(p, "w", encoding="utf-8"), indent=3)
        print("Re-enabled driver_frametint in steamvr.vrsettings")
except Exception as e:
    print(f"note: could not inspect {p}: {e}")
PY
fi

echo "== [5/5] Installing models"
for m in models/*.onnx models/*.mnn; do [ -f "$m" ] && cp -f "$m" "$ROOT/models/"; done
FT_HOME="$ROOT" bash scripts/get-models.sh || echo "note: some extra models could not be downloaded; see models/README.md"

if [ "$AUTO_RESTART" -eq 1 ]; then
  echo "== Restarting SteamVR so the camera driver loads..."
  XDG_RUNTIME_DIR="/run/user/$(id -u)" DBUS_SESSION_BUS_ADDRESS="unix:path=/run/user/$(id -u)/bus" \
    systemctl --user restart steamvr.service
  echo "DONE! Put the headset on and launch 'Frame Tint'. Its SteamVR dashboard panel shows the web address for tweaking settings."
else
  cat <<EOF

DONE! Next steps:
  1. Restart SteamVR once so it loads the camera driver (reloads your VR session):
       XDG_RUNTIME_DIR=/run/user/\$(id -u) DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/\$(id -u)/bus systemctl --user restart steamvr.service
     (Or re-run with: bash install.sh --restart)
  2. Put the headset on and launch "Frame Tint" from SteamVR's Launch Program list.
  3. To tweak colors, models, and presets from a PC or phone, open the web address (with its key) that the Frame Tint
     panel in the SteamVR dashboard shows. It is also in the log.

Settings: $CFG/frametint.conf     Log: ~/.local/state/frametint/frametint.log     Models: $ROOT/models
EOF
fi
