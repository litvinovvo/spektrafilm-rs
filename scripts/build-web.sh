#!/usr/bin/env bash
# Build the browser package: scripts/build-web.sh <out-dir>
set -euo pipefail
cd "$(dirname "$0")/.."
OUT_DIR="${1:-target/web}"
export RUSTFLAGS='--cfg getrandom_backend="wasm_js"'
cargo build --release --locked --target wasm32-unknown-unknown -p spektrafilm-web
wasm-bindgen --target web --out-dir "$OUT_DIR" --out-name spektrafilm_web \
  target/wasm32-unknown-unknown/release/spektrafilm_web.wasm
