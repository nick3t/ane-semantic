#!/usr/bin/env bash
# Reproducible 30-second terminal demo for `ane-semantic`:
#   Beat 1: clang++ fails on removed `llama_kv_cache_seq_rm`
#   Beat 2: `rg llama_kv_cache_seq_rm` returns 0 matches
#   Beat 3: `ane-semantic context` recovers `llama_memory_seq_rm` + `llama_get_memory(ctx)` caller in <150ms (CPU_AND_NE)
#   Beat 4: Naive rename still fails clang++; caller-guided fix passes `ane-semantic verify -- clang++` in 1 line!
set -euo pipefail

LLAMA_DIR="${1:-$HOME/dev/llama.cpp}"
DEMO_DIR="$(cd "$(dirname "$0")" && pwd)"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

if [[ ! -f "$LLAMA_DIR/include/llama.h" ]]; then
  echo "Usage: $0 /path/to/llama.cpp" >&2
  exit 1
fi

cp "$DEMO_DIR/stale_api_wrapper.cpp" "$TMP_DIR/wrapper.cpp"
CXX="${CXX:-$(command -v clang++ || command -v g++ || command -v c++ || true)}"
if [[ -z "$CXX" ]]; then
  echo "No C++ compiler found (install clang++ or g++)." >&2
  exit 1
fi
CXX_FLAGS=(-std=c++17 -fsyntax-only "-I$LLAMA_DIR/include" "-I$LLAMA_DIR/ggml/include")

echo "=== 1) Compiler error on removed llama.cpp API ==="
"$CXX" "${CXX_FLAGS[@]}" "$TMP_DIR/wrapper.cpp" || true

echo ""
echo '=== 2) Standard grep (`rg llama_kv_cache_seq_rm`) -> 0 matches ==='
(cd "$LLAMA_DIR" && rg -n 'llama_kv_cache_seq_rm' include/ src/ tools/ examples/ || echo "(0 matches, exit 1)")

echo ""
echo '=== 3) One `ane-semantic context` call (Apple Neural Engine / Linux CPU) ==='
(cd "$LLAMA_DIR" && ane-semantic context "llama_kv_cache_seq_rm callers" -b 3600)

echo ""
echo '=== 4) Naive rename (`llama_memory_seq_rm(ctx, ...)`) STILL fails type-check ==='
sed 's/llama_kv_cache_seq_rm/llama_memory_seq_rm/' "$DEMO_DIR/stale_api_wrapper.cpp" > "$TMP_DIR/naive.cpp"
"$CXX" "${CXX_FLAGS[@]}" "$TMP_DIR/naive.cpp" || true

echo ""
echo '=== 5) Caller-guided fix (`llama_get_memory(ctx)`) verified via `ane-semantic verify` ==='
sed 's/llama_kv_cache_seq_rm(ctx,/llama_memory_seq_rm(llama_get_memory(ctx),/' "$DEMO_DIR/stale_api_wrapper.cpp" > "$TMP_DIR/fixed.cpp"
ane-semantic verify -- "$CXX" "${CXX_FLAGS[@]}" "$TMP_DIR/fixed.cpp"
