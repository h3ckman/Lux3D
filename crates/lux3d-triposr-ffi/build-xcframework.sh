#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
#
# Builds Lux3DTripoSR.xcframework: the TripoSR-only static library for iOS
# devices and the iOS Simulator (Apple silicon), with its C header.
#
# Usage: crates/lux3d-triposr-ffi/build-xcframework.sh [output-dir]
# Default output: target/xcframework/Lux3DTripoSR.xcframework.
set -eu

here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
out=${1:-"$root/target/xcframework"}

for target in aarch64-apple-ios aarch64-apple-ios-sim; do
  cargo build --manifest-path "$root/Cargo.toml" -p lux3d-triposr-ffi --release --target "$target"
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
echo "$out/Lux3DTripoSR.xcframework"
