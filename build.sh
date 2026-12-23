#!/bin/bash
# Build the Ramped custom engine: C++ -> WebAssembly (Emscripten), WebGL2.
set -e
cd "$(dirname "$0")"
source ~/workspace/tools/emsdk/emsdk_env.sh > /dev/null 2>&1
mkdir -p build web
emcc src/main.cpp -o web/engine.js \
  -std=c++17 -O2 \
  -sMIN_WEBGL_VERSION=2 -sMAX_WEBGL_VERSION=2 \
  -sEXPORTED_FUNCTIONS='["_main","_re_start","_re_set_input","_re_get_dist","_re_get_x","_re_get_speed","_re_get_running","_re_get_clip_max","_re_get_y","_re_get_max_x_low","_re_get_outside_depth","_re_end_run","_re_debug_set_vel","_re_get_lat","_re_get_heading","_re_get_boosts","_re_reset_car"]' \
  -sEXPORTED_RUNTIME_METHODS='["ccall"]' \
  -sALLOW_MEMORY_GROWTH=1 \
  -sENVIRONMENT=web \
  --closure 0
# Ship the wasm as base64 text so every deployed file is plain text
# (the GitHub connector push route rejects binary files).
python3 - <<'EOF'
import base64
data = open('web/engine.wasm','rb').read()
b64 = base64.b64encode(data).decode()
with open('web/wasm_b64.js','w') as f:
    f.write('window.__WASM_B64 = "')
    for i in range(0, len(b64), 8192):
        f.write(b64[i:i+8192])
        if i + 8192 < len(b64): f.write('" +\n"')
    f.write('";\n')
print('wasm bytes:', len(data), ' base64 chars:', len(b64))
EOF
ls -la web/
