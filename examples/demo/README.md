# Reproducible Launch Demo Kit (`ane-semantic v0.6.4`)

Two zero-fluff, reproducible demos you can run locally on macOS or Linux:

## 1. Zero-Weight 10-Second Demo (`verify` + `impact` — no model download needed)

Works immediately after `pip install -e .` (or `pipx install .`) across Python, TypeScript/JS/Bun, Rust, Go, and C/C++:

```bash
ane-semantic verify -- pytest -q
ane-semantic impact compute_total --no-def
```

- On **exit 0**, `verify` emits **1 line** (`PASS [0.62s | 78 passed]`).
- On **failure**, `verify` strips passing noise, resolves callees across Python `__init__.py`, TS `index.ts` barrels, Rust inline `mod tests`, Go sibling packages, and C/C++ headers, and splices **complete enclosing functions** directly into Turn 1.

## 2. Removed-API Recovery Demo on `ggml-org/llama.cpp` (`context` + `verify`)

Requires a local `llama.cpp` checkout (tested at tag `b8981`) and either macOS Core ML setup (`ane-semantic export --prebuilt`) or Linux PyTorch setup (`pip install -e '.[linux]'`), followed by `ane-semantic add ~/dev/llama.cpp && ane-semantic daemon start`:

```bash
bash examples/demo/run_stale_api_demo.sh ~/dev/llama.cpp
```

What you'll see in real time:
1. `clang++` fails with `use of undeclared identifier 'llama_kv_cache_seq_rm'`.
2. `rg llama_kv_cache_seq_rm` returns **0 matches**.
3. `ane-semantic context "llama_kv_cache_seq_rm callers" -b 3600` returns the replacement declaration (`llama_memory_seq_rm` in `include/llama.h:704`) **and** real callers showing the new `llama_get_memory(ctx)` first argument in **`<150 ms`** with text encoding isolated on Core ML `CPU_AND_NE` (`metal_gpu_touched: false`; attributed transparently as `rg-stem:*_seq_rm+ane`).
4. A naive rename (`llama_memory_seq_rm(ctx, ...)`) still fails `clang++` with an incompatible `llama_memory_t` type error.
5. Applying the caller-guided fix passes `ane-semantic verify -- clang++ ...` cleanly in 1 line (`PASS`).
