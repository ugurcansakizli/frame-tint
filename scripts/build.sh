#!/bin/bash
# Builds the three native programs into build/ (run on the Steam Frame; needs g++ and gcc).
# If glslc or glslangValidator is available, also compiles compose.comp for Vulkan GPU Lab->RGB composition.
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

SHADER_FLAGS=()
if command -v glslc >/dev/null 2>&1; then
  echo "compose.comp -> build/compose_spv.hpp (via glslc)"
  glslc -O src/overlay/compose.comp -o build/compose.spv
elif command -v glslangValidator >/dev/null 2>&1; then
  echo "compose.comp -> build/compose_spv.hpp (via glslangValidator)"
  glslangValidator -V src/overlay/compose.comp -o build/compose.spv
fi

if [ -f build/compose.spv ]; then
  python3 -c '
import struct, sys
data = open("build/compose.spv", "rb").read()
words = struct.unpack("<%dI" % (len(data) // 4), data)
with open("build/compose_spv.hpp", "w") as f:
    f.write("#pragma once\n#include <cstdint>\nstatic const uint32_t kComposeSpv[] = {\n")
    for i in range(0, len(words), 8):
        f.write("  " + ", ".join("0x%08xu" % w for w in words[i:i+8]) + ",\n")
    f.write("};\n")
'
  SHADER_FLAGS=(-DFT_HAS_VULKAN_COMPOSE -Ibuild)
else
  echo "note: neither glslc nor glslangValidator found; ftoverlay will use CPU Lab->RGB + Vulkan upload"
fi

echo "ftoverlay (in-headset panel, dashboard panel, controller toggle)"
"$CXX" -O2 -std=c++17 -Wall -pthread "${SHADER_FLAGS[@]}" \
  -Isrc/overlay -Ithird_party/openvr -Ithird_party/vulkan -Ithird_party \
  src/overlay/ftoverlay.cpp src/overlay/canvas.cpp -o build/ftoverlay \
  -L"$STEAMVR" -lopenvr_api -l:libvulkan.so.1 -Wl,-rpath,"$STEAMVR"

echo "built into build/"
