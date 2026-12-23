#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
#
# Builds Lux3DTripoSR.xcframework: the TripoSR-only static library for iOS
# devices and the iOS Simulator (Apple silicon), with its C header and the
# licenses it must ship with (Lux3D's, and ggml's for the WGSL shaders).
#
# Usage: crates/lux3d-triposr-ffi/build-xcframework.sh [output-dir]
# Default output: target/xcframework/Lux3DTripoSR.xcframework.
set -eu

here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
out=${1:-"$root/target/xcframework"}

for target in aarch64-apple-ios aarch64-apple-ios-sim; do
  cargo build --manifest-path "$root/Cargo.toml" -p lux3d-triposr-ffi --features wgpu --release --target "$target"
done

headers="$out/headers"
rm -rf "$out/Lux3DTripoSR.xcframework" "$headers"
mkdir -p "$headers"
cp "$here/include/lux3d_triposr.h" "$headers/"
cat > "$headers/module.modulemap" <<'EOF'
module Lux3DTripoSR {
  header "lux3d_triposr.h"
  export *
}
EOF

xcodebuild -create-xcframework \
  -library "$root/target/aarch64-apple-ios/release/liblux3d_triposr_ffi.a" -headers "$headers" \
  -library "$root/target/aarch64-apple-ios-sim/release/liblux3d_triposr_ffi.a" -headers "$headers" \
  -output "$out/Lux3DTripoSR.xcframework"
# Licenses that ship with the library: Lux3D's own, and ggml's MIT notice for
# the Candle fork's WGSL shaders (derived from llama.cpp's WebGPU backend).
kernels_manifest=$(cargo metadata --format-version 1 --manifest-path "$root/Cargo.toml" \
  --features lux3d-triposr-ffi/wgpu \
  --filter-platform aarch64-apple-ios |
  grep -o '"manifest_path":"[^"]*/candle-wgpu-kernels/Cargo.toml"' | head -n 1 |
  sed 's/^"manifest_path":"//; s/"$//')
ggml_license="$(dirname "$kernels_manifest")/src/shaders/LICENSE"
if [ -z "$kernels_manifest" ] || [ ! -f "$ggml_license" ]; then
  echo "error: can't find candle-wgpu-kernels' shader LICENSE (looked at '$ggml_license')" >&2
  exit 1
fi
cp "$root/LICENSE" "$out/Lux3DTripoSR.xcframework/LICENSE"
cp "$ggml_license" "$out/Lux3DTripoSR.xcframework/LICENSE-ggml-shaders"
echo "$out/Lux3DTripoSR.xcframework"
