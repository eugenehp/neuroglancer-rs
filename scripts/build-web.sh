#!/usr/bin/env bash
# Builds ng-web into crates/ng-web/www/pkg. Serve crates/ng-web/www/ afterwards,
# e.g. `python3 -m http.server -d crates/ng-web/www 8080`.
#
# Requires: rustup target add wasm32-unknown-unknown, and a wasm-bindgen CLI
# whose version equals the `wasm-bindgen` crate in Cargo.lock (kept on threers'
# version). PROFILE=release-wasm for a small build, smaller with binaryen's
# wasm-opt.
set -euo pipefail
cd "$(dirname "$0")/.."

profile="${PROFILE:-dev}"
cargo build -p ng-web --target wasm32-unknown-unknown --profile "$profile"

dir="$profile"
[ "$profile" = dev ] && dir=debug
want=$(awk '/^name = "wasm-bindgen"$/{getline; gsub(/version = |"/, ""); print}' Cargo.lock)
have=$(wasm-bindgen --version | awk '{print $2}')
if [ "$want" != "$have" ]; then
  echo "wasm-bindgen CLI is $have but Cargo.lock has $want:" >&2
  echo "  cargo install wasm-bindgen-cli --version $want" >&2
  exit 1
fi
wasm-bindgen --target web --no-typescript \
  --out-dir crates/ng-web/www/pkg \
  "${CARGO_TARGET_DIR:-target}/wasm32-unknown-unknown/$dir/ng_web.wasm"
# A fifth off the download, and half off what the browser compiles. The
# features are the module's own: more would let it use what browsers lack.
if [ "$profile" != dev ]; then
  if command -v wasm-opt > /dev/null; then
    wasm-opt crates/ng-web/www/pkg/ng_web_bg.wasm -O2 \
      --enable-simd --enable-bulk-memory --enable-sign-ext --enable-mutable-globals \
      --enable-nontrapping-float-to-int --enable-reference-types --enable-multivalue \
      -o crates/ng-web/www/pkg/ng_web_bg.wasm
  else
    echo "no wasm-opt (binaryen): the module stays a fifth larger" >&2
  fi
fi
echo "built crates/ng-web/www/pkg ($profile)"
