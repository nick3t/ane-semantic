# Changelog

All notable changes to `ane-semantic` are documented in this file.

## [0.6.4] - 2026-12-22

### Added
- **Zero-LLM Whole-Repo Context Packets (`ane-semantic packet` / `semantic_packet` / daemon `op="packet"`)** *(inspired by RepoPrompt's Context Builder)*:
  - Assembles a focused ASCII repo tree (`[PRIMARY]` / `[DEP]` / `[TEST]`), AST-complete primary source spans, **reference-prioritized 1-hop dependency codemaps** (signatures, structs, classes, traits, interfaces, types only — zero function bodies), and covering tests + runnable `ane-semantic verify -- <cmd>` in **`~82–150 ms` warm** (`0` LLM tokens, `0%` GPU).
  - Pure-stdlib codemap & 1-hop import/header/caller graph across **Python, TypeScript/JS, Rust (including Cargo workspace crates & inline `#[cfg(test)]`), Go (`go.mod` + package siblings), and C/C++/Obj-C/Metal** (with `namespace` and `extern "C"` unwrapping).
  - Supports `--format text|xml` (`<context_packet>` / `<file_map>` / `<file_contents>` / `<codemaps>` / `<covering_tests>`) and `--copy` (`pbcopy` / `wl-copy` / `xclip` / `xsel`) for 1-shot pasting into web/oracle chats, plus graceful `Unknown op: packet` and Seatbelt read-only lexical fallbacks.

### Fixed
- **Python `src/` Layout Callee Splicing (`coding_loop.py`)**: `_module_to_rel_path` now checks `src/` in addition to the repo root so `ane-semantic verify` auto-splices called implementation functions in `src/`-layout packages.

## [0.6.3] - 2026-12-22

### Added
- **Linux Zero-GPU `torch_cpu` Sidecar**: Isolated PyTorch CPU EG2 text worker with hardware-BF16 `/proc/cpuinfo` gating (`avx512_bf16`, `amx_bf16`, `bf16`, `asimdbf16`), dynamic batch padding, thread limits, and core affinity. `--backend auto` selects `coreml_ane` on Apple Silicon and `torch_cpu` elsewhere.
- **Opt-In Linux CUDA/ROCm GPU Acceleration**:
  - Explicit `--backend torch_gpu` isolated worker/daemon (`bf16`/`fp16`/`fp32` + SDPA, `ANE_SEMANTIC_GPU_DEVICE`, isolated `ane-gpu-<digest>.sock` socket).
  - Lazy `--turbo` bulk indexing (`torch_gpu_turbo`, evicting VRAM back to `0 MiB` on completion/cancellation).
  - Exact `cuda_int8` 256D cosine gallery (`torch._int_mm` INT8 Tensor Core IMMA with exact chunked FP32 fallback, `0.0` max abs diff vs CPU INT8).
  - Shared vector space across `coreml_ane`, `torch_cpu`, and `torch_gpu` so switching backends reuses existing indexes without rebuilds.
- **Linux Native Live Watcher, Scheduler & Compiler Support**: Recursive `inotify` watcher with automatic `ENOSPC`/`IN_Q_OVERFLOW` polling fallback, `systemd --user` timers, `/sys/class/power_supply` AC checks, and `clang`/`gcc`/`cc`/`ANE_SEMANTIC_CC` fallback for C99 BM25.
- **Opt-In O(1) Append-Only JSONL/NDJSON Tail Indexing (`--include-logs`)**: Persists SQLite byte offsets/inodes/head-hashes to seek directly to appended records with zero base rewrites and zero tombstones; detects rotation/rewrite automatically.
- **Bend (`.bend`), HVM (`.hvm`), and Kind (`.kind`)** code indexing and diagnostic location support.

### Fixed
- **macOS Headless/Sandbox MLX `SIGABRT` Crash**: Gated `vision_available()` and `_mlx_metal_ready()` behind cached `metal_available()` and `importlib.util.find_spec` so failed Metal initialization never re-enters `mlx.core` and `semantic_health` stays import-light.
- **Security & Exclusion Hardening**: Fixed multi-segment `BLOCKED_CREDENTIAL_DIRS` matching (`.local/share/keyrings`), added `.kdbx` and Linux `--home` exclusions (`snap`, `Videos`, `Templates`), and skipped `*.egg-info` across indexer, watcher, MCP `rg` grep, and `coding_loop`.
- **`impact --diff` Git Config Resilience**: Pinned `-c core.quotepath=false`, `--no-ext-diff`, `--no-color`, `--src-prefix=a/`, and `--dst-prefix=b/`.
- **JSONL Delayed-Newline Line Counting**: Avoided double-counting a terminating newline flushed after a valid JSON record.

## [0.6.2] - 2026-12-17

### Added
- **Multi-Language `verify` & `impact` Parity (Pure Stdlib, Zero New Dependencies)**:
  - **Comment/String-Aware Outward Brace-Block Walker** (`coding_loop.py`): Walks outward from any failing line to its exact enclosing function/method/test header across C, C++, Rust, Go, TypeScript, JavaScript, Swift, Java, and Metal shaders while ignoring braces inside comments and string literals — and extracts exact symbol names for `impact --diff`.
  - **TypeScript / JavaScript / Bun / Vitest / `tsc` Support**: Parses `tsc` `(line,col)` error frames, Bun/Vitest pass summaries, ES `import` / CommonJS `require` / `@/` aliases, and 1-hop `index.ts` barrel re-exports (`export { sym } from './impl'`).
  - **Rust, Go & C/C++ Turn-1 Callee Auto-Splicing**: Resolves Rust inline `#[cfg(test)] mod tests` same-file functions + `use crate::`/`super::` imports, Go sibling package `*.go` functions/methods from `_test.go`, and C/C++ local `#include "..."` header/impl pairs.
  - **Native Targeted Test Commands in `ane-semantic impact`**: Auto-detects toolchain and emits `pytest`, `bun test`, `npx vitest run`, `npx jest`, `cargo test`, `go test ./pkg -run ...`, or `ctest -R`.
- **Zero-Login Anonymous `google/embeddinggemma-2` Auto-Download (`coreml_eg2.py`, `vision.py`, `cli.py`)**:
  - `google/embeddinggemma-2` is public Apache-2.0 (`gated: false`); `ane-semantic export` and vision loading now auto-fetch it anonymously on demand when absent (with `--no-download` and `HF_HUB_OFFLINE=1` overrides plus optional `--prebuilt <hf-repo>` support).
  - Fixed `pyproject.toml` `[all]`/`[export]` extras to include `huggingface-hub` and `torch`, and fixed unescaped `%` in `ane-semantic maintain --help`.

## [0.6.1] - 2026-12-17

### Improved
- **Adaptive Failing-Test Windowing in `ane-semantic verify`**:
  - When 3+ failures occur simultaneously, windows long test functions tightly around the failing assertion (`>>>`) while keeping implementation callees AST-complete (up to 95 lines), so all 4/4 failing tests + 4/4 called implementation functions fit cleanly in one `16 KiB` pass without truncation.

## [0.6.0] - 2026-12-17

### Added
- **`ane-semantic verify -- <cmd...>` (Failure-to-Source AST Splicer)**:
  - Pure-stdlib zero-`numpy` wrapper for test, lint, and build commands (`pytest`, `cargo test`, `tsc`, `ruff`, `mypy`, `gcc`/`clang`, `go`).
  - Emits a single compact `PASS [<elapsed>s | <summary>]` line on exit 0 (99% token reduction).
  - On non-zero exit, strips passing noise, extracts in-repo `file:line` frames (prioritizing implementation over tests), splices complete enclosing AST functions/classes with `>>>` markers on exact failing lines, and prints a ready-to-run pytest re-run command—collapsing multi-turn debug loops into one turn.
- **`ane-semantic impact <symbols...>` / `--diff` (Pre-Edit Blast-Radius & Targeted Test Mapper)**:
  - Sub-100ms pure-stdlib + `rg` + AST analyzer returning definition(s), every in-repo implementation caller grouped by file, exact covering test files/functions, and a targeted `pytest` command (supporting `--diff` to inspect modified symbols straight from `git diff`).
- **Expanded Full-Loop Agent Skill (`skills/ane-semantic/SKILL.md`)**:
  - Updated concise skill covering `context` → `impact` → `verify` for zero-MCP-overhead local agentic coding.

## [0.5.3] - 2026-12-17

### Added
- **AST-Complete Function/Class Slicing (`mcp_server.py`)**:
  - Replaced rigid 28-line span truncation with AST-complete enclosing function/class expansion (Python `ast` + balanced-brace snapping for C/C++/Rust/TS/JS/Go/Obj-C up to 115 lines), tagging unbroken blocks with `complete` and explicit omitted line ranges (`[truncated; lines X-Y omitted]`) so coding agents stop double-reading files.
- **File-Diversified Top-3 Retrieval & Definition-First Ranking (`engine.py`, `mcp_server.py`)**:
  - Expanded per-query candidate pool (`k=10`), diversified up to 3 distinct files per query (with up to 2 merged spans in the primary file), deferred explicit `-p` `RG` sections after primary `Q1..Qn` answers, and added a gentle `0.90×` tie-breaker on thin route/view wrappers when queries aren't asking for HTTP routes.
- **Zero-Retry Read-Only Sandbox Fallback (`engine.py`, `mcp_server.py`, `cli.py`)**:
  - Added `HybridSemanticEngine(..., lexical_only=True)` + `search_lexical()`. When a strict read-only sandbox (such as macOS Seatbelt `codex -s read-only`) returns `PermissionError` on `AF_UNIX` daemon connect, `ane-semantic context` seamlessly falls back on Call #1 to pure read-only BM25 + `rg` + AST-complete slicing (`mode=readonly-lexical`, exit code 0) with zero retries and zero writes.
- **Tighter Skill Guidance (`skills/ane-semantic/SKILL.md`)**:
  - Guides agents to avoid over-budgeting (`-b 18000` default for 3+ queries), skip guessed `-p` regexes, and avoid re-reading `complete` spans.

## [0.5.2] - 2026-12-17

### Added
- **Daemon-Hosted `context` RPC + Pure-Stdlib Zero-NumPy Fast-Path CLI**:
  - The shared Unix-socket ANE daemon now caches loaded root indexes in RAM (with automatic `manifest.json` mtime/size hot-reload) and serves `op: "context"` directly in-process over the user-private `0600` Unix socket.
  - `ane-semantic context` uses a pure-stdlib fast path (`socket` + `json` only, zero `numpy` import) and PEP 562 lazy package exports, slashing warm multi-query CLI latency from `~1.3–1.7 s` down to `~100–320 ms` (5×–10× faster).
- **CWD Auto-Scoping (`--scope auto`)**:
  - `ane-semantic context` defaults to `--scope auto`, automatically scoping to the deepest registered root containing the caller's working directory (falling back to `all` outside registered roots).
- **Agent Skill (`skills/ane-semantic/SKILL.md`)**:
  - Ships a compact Skill + CLI workflow guide teaching coding agents to batch all task queries into one `ane-semantic context` call (zero MCP schema overhead for local agents; `ane-semantic mcp` retained for remote/networked agents).

### Fixed
- **Read-Only Sandbox Socket Safety (`ane_worker.py`)**:
  - Guarded `run_dir.mkdir` and added a fast-path reconnect retry + clean read-only error message before touching `.lock` files, eliminating spurious `PermissionError` failures inside strict read-only agent sandboxes when the shared daemon is already running.

## [0.5.1] - 2026-12-17

### Added
- **`ane-semantic context` CLI Subcommand**:
  - Exposes the exact same 1-call compound context engine (`queries`, `--pattern`, `--symbol`, `--read path:start-end`, `--budget`, `--callers`) directly as a zero-schema shell command hitting the warm shared Unix-socket ANE daemon—ideal for Codex shell pipelines, minimal CLI agents, and terminal workflows with zero MCP schema tokens.

## [0.5.0] - 2026-12-17

### Added
- **1-Call Compound Context Engine (`semantic_context`)**:
  - Collapses multi-turn agent MCP chatter into ONE local Apple Silicon call accepting batched `queries`, explicit `patterns` (ripgrep), `symbols`, and batched `reads` under a strict `budget_chars` token cap.
  - Automatically extracts code identifiers (`snake_case`, `ALL_CAPS`, `CamelCase`) from natural-language questions, runs native `rg` in parallel with a single batched Core ML ANE query encode, automatically falls back to suffix-stem `rg` patterns when a refactored/stale identifier returns 0 exact hits, merges overlapping spans, and slices exact numbered source lines directly from disk into zero-JSON-bloat plain text.
- **General Path-Token Affinity Boost (`engine.py`)**:
  - Precomputes lowercase path tokens per chunk so source files whose path matches technical query terms cleanly outrank unrelated backend prose.
- **Lean MCP Tool Schemas & Compact JSON Wire Format**:
  - Trimmed verbose MCP tool descriptions and switched JSON tool outputs to compact serialization (`separators=(",", ":")`) to reduce per-turn token overhead.

## [0.4.0] - 2026-12-17

### Added
- **Shared Persistent User-Local Unix-Socket ANE Daemon (`ane-semantic daemon status|start|stop`)**:
  - Core ML clients automatically share ONE user-private (`0600`) Unix domain socket daemon across Claude Code, Codex, Antigravity, and the local control panel—cutting cross-client RAM to 1× and giving new sessions `0 ms` worker cold start (with configurable idle auto-shutdown TTL).
- **Symbol-Aware AST Chunking & Richer Multi-Line Previews**:
  - Python files chunk cleanly along `ast` function, class, and method boundaries (`Class.method`) without mixing adjacent function teardowns; non-Python code and Markdown docs snap to symbol/heading boundaries with readable multi-line previews (up to 12 lines / 480 chars).
- **`semantic_symbols` MCP Tool (Tool #7)**:
  - Instant symbol definition lookup + optional word-boundary caller/reference discovery (`name=..., include_references=True`) and full single-file symbol outlines (`path=...`).
- **Lossless PNG Inline MCP Reads & `HttpOnly` Cookie Image Auth**:
  - `semantic_read` preserves crisp lossless `image/png` for PNG screenshots (`<= 600 KiB`) instead of re-encoding them as JPEG.
  - Local control panel sets a `HttpOnly; SameSite=Strict` session cookie on `GET /` so browser `<img>` previews no longer put the session token in the URL query string.

### Fixed
- **Zero-Chunk `semantic_sync` `noop` Bug**:
  - Tracked scanned 0-chunk files (`chunk_ids: []`) in `manifest["file_state"]` across `build_index`, `sync_index_incremental`, and `compact_index`, so clean consecutive syncs reliably hit `mode: "noop"` in milliseconds instead of re-reporting `added_files`.

## [0.3.1] - 2026-12-17

### Added
- **Non-Blocking Background ANE Prewarm & Explicit Cold-Start Timings**:
  - `ane-semantic mcp` now prewarms the isolated Core ML ANE worker and existing root indexes asynchronously in a background daemon thread right on server launch, eliminating cold-start latency on the first query while keeping `initialize` and `semantic_health` instant.
  - `semantic_search` now breaks out `worker_boot_ms` and `index_load_ms` explicitly inside `timings_ms` so every millisecond is accounted for.
- **Implementation-First Ranking Prior (`exclude_tests` + Smart Test Downweighting)**:
  - Mildly downweights `tests/` and `test_*` files (`0.72×`) unless the query explicitly asks for tests, so production implementation and docs rank first. Added optional `exclude_tests: true` parameter on `semantic_search`.
- **Native MCP Multimodal Image Inspection (`semantic_read`)**:
  - Calling `semantic_read` on an indexed `.png`/`.jpg`/`.webp` now returns structured image metadata alongside a native MCP `image` content block (compact base64 JPEG preview capped at `1024 px`), enabling coding agents to inspect diagrams and screenshots directly inline.
  - Single-root `semantic_read` now also cleanly strips optional `<root>/` path prefixes.

## [0.3.0] - 2026-12-17

### Added
- **Polite / Elastic Compute Policies (`ane_first`, `balanced`, `ane_strict`)**:
  - Default `ane_first` keeps text queries on Core ML `CPU_AND_NE` while allowing bounded GPU bursts (`Metal char4` + lazy `EG2` vision capped via `mlx.core.set_cache_limit` at `256 MiB` and evicted immediately on idle).
  - `balanced` unlocks cooperative Core ML `ComputeUnit.ALL` (ANE + CPU + GPU) with the same configurable GPU cache cap.
  - `ane_strict` enforces zero-GPU lock (`CPU_AND_NE` + `CPU INT8` gallery + CPU-stream vision).
  - Live policy switching in `ane-semantic ui` and `--compute-policy` / `--gpu-cache-mb` flags on `mcp` and `ui`.
- **Native Multimodal Image Search (`namespace="image"`)**:
  - Lazy pure-MLX `EmbeddingGemma-2` vision encoder (`vision.py`) indexing `.png`, `.jpg`, `.jpeg`, `.webp` (`>= 64 px`, `>= 2 KiB`) into the shared `256D INT8` / `768D FP16` vector space with immediate eviction after indexing.
  - Hardened, root-jailed `GET /api/image` endpoint + inline image preview & metadata cards in the Control Panel Inspector.
- **Control Panel `Home` Overview (`#/home`)**:
  - New default landing screen with top-level health/corpus/latency KPIs, 1-click compute-policy switcher, instant matches feed, and a live telemetry-driven `<canvas>` Apple Silicon Signal Flow visualizer.
- **Documentation & CI**:
  - Added `docs/USE_CASES.md`, 5 architecture blueprints, live control-panel screenshots, `SECURITY.md`, `CONTRIBUTING.md`, and GitHub Actions CI workflow.

## [0.2.0] - 2026-12-17

### Added
- Universal zero-flag multi-root MCP server (`ane-semantic mcp`) with root registry (`add`, `add --home`, `roots`, `remove`).
- Incremental `mtime` + size diff syncing, tombstone masking, zero-re-embed mean-recentered compaction (`maintain`), and macOS `launchd` overnight scheduling (`schedule install|uninstall|status`).
- Hardened zero-dependency local web control panel (`ane-semantic ui`) with split-pane keyboard search, inline Code Inspector, proportional chip latency waterfalls, and live benchmarks.

## [0.1.0] - 2026-12-16

### Added
- Initial public release: isolated Core ML `CPU_AND_NE` EmbeddingGemma-2 exporter/worker, 8-lane SIMD-cooperative Metal `char4` INT8 exact cosine gallery, C99 BM25/SimHash fastpath, and CLI.
