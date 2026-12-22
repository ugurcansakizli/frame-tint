#!/bin/bash
# Builds the three native programs into build/ (run on the Steam Frame; needs g++ and gcc).
#   bash scripts/build.sh          build everything
#   bash scripts/build.sh clean
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
CXX="${CXX:-g++}"
CC="${CC:-gcc}"
STEAMVR="${STEAMVR:-/opt/steamvr/bin/linuxarm64}"
[ "${1:-}" = clean ] && { rm -rf build; echo cleaned; exit 0; }
mkdir -p build

echo "driver_frametint.so (loaded into vrserver: lends tracking camera buffers)"
"$CXX" -std=c++17 -O2 -Wall -fPIC -shared -fvisibility=hidden -Isrc/common -Ithird_party/openvr \
  src/driver/driver_frametint.cpp -o build/driver_frametint.so -lpthread

echo "ftgrab (camera grabber)"
"$CC" -O2 -Wall -Isrc/common src/ftgrab/ftgrab.c -o build/ftgrab

# src/overlay/compose_spv.hpp (the compiled shader) is checked in, so no shader compiler is needed on the headset.
# With one installed it is refreshed from compose.comp. Commit both files together.
SPV=""
if command -v glslangValidator >/dev/null 2>&1; then
  glslangValidator -V src/overlay/compose.comp -o build/compose.spv >/dev/null && SPV=build/compose.spv
elif command -v glslc >/dev/null 2>&1; then
  glslc -O src/overlay/compose.comp -o build/compose.spv && SPV=build/compose.spv
fi
if [ -n "$SPV" ]; then
  echo "compose.comp -> src/overlay/compose_spv.hpp"
  python3 - "$SPV" src/overlay/compose_spv.hpp <<'PY'
import struct, sys
data = open(sys.argv[1], "rb").read()
words = struct.unpack("<%dI" % (len(data) // 4), data)
with open(sys.argv[2], "w") as f:
    f.write("// Generated from compose.comp by scripts/build.sh. Do not edit.\n#pragma once\n#include <cstdint>\n")
    f.write("static const uint32_t kComposeSpv[] = {\n")
    for i in range(0, len(words), 8):
        f.write("  " + ", ".join("0x%08xu" % w for w in words[i:i + 8]) + ",\n")
    f.write("};\n")
PY
fi

echo "ftoverlay (in-headset panel, dashboard panel, controller toggle)"
"$CXX" -O2 -std=c++17 -Wall -pthread \
  -Isrc/overlay -Ithird_party/openvr -Ithird_party/vulkan -Ithird_party \
  src/overlay/ftoverlay.cpp src/overlay/canvas.cpp -o build/ftoverlay \
  -L"$STEAMVR" -lopenvr_api -l:libvulkan.so.1 -Wl,-rpath,"$STEAMVR"

echo "built into build/"
