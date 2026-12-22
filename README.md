# `ane-semantic`

**EmbeddingGemma 2 on the Apple Neural Engine or a Linux CPU, leaving the GPU free for your model.**

- **Model:** `google/embeddinggemma-2` (**Apache 2.0, public/ungated — no Hugging Face login required**; unified 768-D space for code, docs, and images, distinct from `EmbeddingGemma for Biomedicine`). Fetched automatically on first `ane-semantic export`; **zero weights are stored in this repository**.
- **Placement (Apple M5 Max):** Core ML `ComputeUnit.CPU_AND_NE` runs text encodes in **`4.38 ms` p50** (`4.73 ms` with IPC) with **`metal_gpu_touched: false`**, so `llama-server` or `MLX` keeps the GPU. *(This is `CPU_AND_NE` placement for a coding-agent sidecar, not a "100% ANE" or "first on ANE" claim; the optional `0.805 ms` exact INT8 gallery score uses Metal `char4` under `ane_first` or pure CPU under `ane_strict`.)*
- **Two fast installs:** **`~10 seconds`** (no model download) for local AST + `rg` **`verify`** and **`impact`** across Python, TypeScript/JS/Bun, Rust, Go, and C/C++; **`~15 seconds`** via prebuilt Apache-2.0 Core ML bundle (`ane-semantic export --prebuilt`, zero PyTorch, zero HF login) — or `~5 minutes` to compile locally from upstream `google/embeddinggemma-2` safetensors.

---

## Step 1 — 10-Second Start (No Model Download)

`verify` and `impact` use local AST/brace-block analysis + `rg` across **Python, TypeScript/JS/Bun, Rust, Go, and C/C++** — no model weights required:

```bash
# Install directly from GitHub (10s, zero model download):
pipx install git+https://github.com/nick3t/ane-semantic.git
# Or clone and install into a virtual environment:
# git clone https://github.com/nick3t/ane-semantic.git && cd ane-semantic && pip install -e .

# 1) Wrap pytest / bun test / vitest / tsc / cargo test / go test / clang++ / ruff:
#    - Exit 0 -> 1 compact line: PASS [0.62s | 78 passed]
#    - Fail   -> strips noise & auto-splices failing tests + called impl functions
#                (follows Python __init__.py, TS index.ts barrels, Rust mod tests, Go pkgs, C/C++ headers)
ane-semantic verify -- pytest -q

# 2) Pre-edit blast radius (~10 ms): definition, in-repo callers (up to 250 matches/symbol), and native targeted test command
ane-semantic impact compute_total --no-def
ane-semantic impact --diff --no-def
```

## Linux support

On Linux, `--backend auto` defaults to `torch_cpu` (zero GPU contention: the shared worker hides NVIDIA and AMD devices so your GPU stays 100% free for local LLMs or training). For CPU-only installs, install the CPU PyTorch wheel first; to also unlock opt-in Linux GPU acceleration (`--backend torch_gpu`, `--turbo` bulk indexing, and the `cuda_int8` exact gallery), install a CUDA or ROCm PyTorch wheel instead.

```bash
# Inside a virtual environment (CPU-only zero-GPU install)
pip install 'torch>=2.3' --index-url https://download.pytorch.org/whl/cpu
# Or for NVIDIA CUDA / AMD ROCm GPU support (`--backend torch_gpu` and `--turbo`):
# pip install 'torch>=2.3'  # or the matching cu128/cu130/rocm index-url
pip install 'ane-semantic[linux] @ git+https://github.com/nick3t/ane-semantic.git'
# Or from a local clone: pip install -e '.[linux]'
ane-semantic probe
ane-semantic add .
ane-semantic maintain
ane-semantic context "where are files indexed?"
```

The first embedding request can download the public `google/embeddinggemma-2` snapshot. For offline use, set `EG2_SNAPSHOT_DIR` to a directory containing `model.safetensors`, `config.json`, and `tokenizer.json`, and set `ANE_SEMANTIC_OFFLINE=1`. Linux needs no Core ML export.

- **Zero-GPU default + opt-in Linux GPU**: `--backend auto` keeps steady-state search on `torch_cpu` + `cpu_int8`. Pass `--turbo` to `index`/`maintain` to lazily load EG2 onto CUDA/ROCm (`torch_gpu_turbo`), blast through bulk indexing, and evict VRAM back to 0 MiB when finished. Or pass `--backend torch_gpu` to run the isolated worker and `cuda_int8` INT8 Tensor Core gallery directly on GPU (select GPU with `ANE_SEMANTIC_GPU_DEVICE=cuda:0`; add `--no-gpu` to keep the gallery on CPU). All EG2 backends (`coreml_ane`, `torch_cpu`, `torch_gpu`) share the exact same 768-D vector space and reuse existing indexes without rebuilds.
- Text, code, and docs support `verify`, `packet`, `impact`, and `context`. Search uses CPU or CUDA INT8 vectors, SQLite with FTS5 where available, and C99 BM25 with a Python fallback. Set `ANE_SEMANTIC_CC` to choose a compiler.
- `ane-semantic watch` uses recursive inotify and falls back to mtime polling if kernel limits are reached. SQLite indexes apply O(1) deltas per edited file without rewriting the base vectors. Polling still walks the eligible tree to discover edits.
- `ane-semantic schedule install --hour 3 --minute 0` installs a persistent `systemd --user` timer. Check `ane-semantic schedule status` for `loaded` if the user manager is unavailable. Maintenance skips battery power by default.
- Image indexing remains Apple Silicon-only. The Apple performance figures below apply to the hardware measured.

Set `ANE_SEMANTIC_CPU_THREADS=4` to limit Torch threads and `ANE_SEMANTIC_CPU_CORES=0,2,4-5` to pin the CPU worker to specific cores (restart the daemon after changes). On CPU, `ANE_SEMANTIC_TORCH_DTYPE=auto` enables `bfloat16` only when `/proc/cpuinfo` advertises native hardware BF16 (`avx512_bf16`, `amx_bf16`, `bf16`, or `asimdbf16`) and uses `float32` otherwise to avoid slow software BF16 emulation. On GPU (`torch_gpu` / `--turbo`), `auto` selects `bf16` when supported, else `fp16` or `fp32`. Use `bf16`, `fp16` (GPU), or `fp32` to choose explicitly.

## Step 2 — `EmbeddingGemma 2` on the Apple Neural Engine (~15s Prebuilt, Zero PyTorch)

`google/embeddinggemma-2` is public **Apache 2.0** (`gated: false`). Grab the pre-exported Core ML `ComputeUnit.CPU_AND_NE` bundle directly from [`misterbusy/embeddinggemma-2-ane-coreml`](https://huggingface.co/misterbusy/embeddinggemma-2-ane-coreml) (~15 seconds, zero PyTorch, zero HF login, SHA-256 verified) — or rebuild it yourself from upstream `google/embeddinggemma-2` safetensors:

```bash
# Fast path (~15s, no PyTorch): Core ML ANE + Metal INT8 (add `vision` for image indexing, i.e. `[ane,metal,vision]`)
pip install 'ane-semantic[ane,metal] @ git+https://github.com/nick3t/ane-semantic.git'
# Or from a local clone: pip install -e ".[ane,metal]"
ane-semantic export --prebuilt
ane-semantic probe

# Or rebuild from upstream google/embeddinggemma-2 safetensors yourself (~5 min, auto-downloads anonymously):
# pip install 'ane-semantic[all] @ git+https://github.com/nick3t/ane-semantic.git'
# ane-semantic export --out-dir ~/.cache/ane-semantic/artifacts --seq-len 128

# 2) Register repos (or `--home` for safe whole-Mac indexing; `--include-logs` for append-only .jsonl/.ndjson chat/event logs) & start one shared 0600 Unix-socket daemon (~770 MiB)
ane-semantic add ~/dev/llama.cpp ~/dev/my-app
ane-semantic add ~/.my-chat-logs --name chat-logs --include-logs
ane-semantic daemon start --backend coreml_ane

# 3) 1-call AST-complete semantic + rg context for Q&A & lookups (77-149 ms warm on M5 Max)
ane-semantic context \
  "how account lockouts and failed login windows work" \
  "where FlashAttention head dimensions are gated on Metal" \
  -b 18000

# 4) Zero-LLM whole-repo context packet (~80-150 ms warm; inspired by RepoPrompt's discovery/codemap flow):
#    focused repo tree + AST-complete primary spans + reference-prioritized 1-hop codemaps + covering tests
ane-semantic packet "reject malformed trailing headers at the end of a chunked HTTP response" -b 24000
#    Or copy RepoPrompt-style XML straight to your clipboard for Claude / ChatGPT / Gemini planning:
ane-semantic packet "how llama-server shifts and reuses cached prompt tokens" --format xml --copy
```

## Choosing the Right Verb (Agent vs. Human)

- **`ane-semantic verify -- <cmd>`** — First command when a test, build, or lint fails (1-line `PASS` or compact errors + AST frames).
- **`ane-semantic packet "<1 cohesive task>"`** — Best for **multi-file feature/refactor planning** (when you need primary code + imported types/headers + covering tests in 1 shot) and for **humans pasting XML packets (`--format xml --copy`) into web/oracle chats**.
- **`ane-semantic context "q1" "q2" ...`** — Best for **multi-part Q&A (2–5 questions) and targeted lookups** (100% of the budget goes to answers; avoid packing unrelated questions into `packet`).
- **`ane-semantic impact <sym> --no-def`** — Best before **changing a shared signature or contract** (exhaustive call sites in `<100 ms`).

## Live indexing on Linux and macOS

Code indexing includes Bend (`.bend`), HVM (`.hvm`), and Kind (`.kind`) by default. JSONL and NDJSON logs are opt-in per root, including for `--home`. Credential filters and platform exclusions still apply. On Linux, home scans skip top-level `snap`, `Videos`, and `Templates` directories.

```bash
ane-semantic add ./logs --name events --include-logs
ane-semantic maintain
ane-semantic watch --scope events
```

For a standalone index, use `ane-semantic index --source ./logs --out ./events-index --include-logs`. For MCP, set `include_logs` to `true` when adding a root with `semantic_roots`.

The watcher uses inotify on Linux, FSEvents on macOS, or polling as a fallback. After the initial build, SQLite stores a byte offset for each `.jsonl` or `.ndjson` file. An append seeks to that offset in O(1) time and embeds only new complete records, leaving base embeddings untouched and creating zero tombstones. Detected rotations or rewrites trigger reindexing of the affected file.

## Agent integrations

- **Agent Skill (`skills/ane-semantic/SKILL.md`):** Drop [skills/ane-semantic/SKILL.md](skills/ane-semantic/SKILL.md) into Antigravity, Claude Code (`~/.claude/skills/`), Codex (`~/.codex/skills/`), or your agent harness so local agents use `verify` / `packet` / `context` / `impact` directly without MCP tool-schema overhead.
- **Strict Read-Only Sandbox Safety:** Inside macOS Seatbelt read-only sandboxes (such as `codex exec -s read-only`) where connecting to the Unix-socket daemon is blocked, `ane-semantic context` and `ane-semantic packet` degrade automatically on try #1 to read-only BM25 + `rg` + AST (`mode=readonly-lexical`, exit 0, zero retries).
- **Reproducible `llama.cpp` Demo (`b8981`):** `bash examples/demo/run_stale_api_demo.sh ~/dev/llama.cpp` ([examples/demo/README.md](examples/demo/README.md)).

---

## Controlled A/B Benchmarks (Exact Scopes & Honest Ties)

All measurements below are from controlled paired runs on an Apple M5 Max (`128 GB`, macOS). We do **not** claim universal speedups over `rg` when a single-repo exact string already exists.

### 1. Cold-Repo Discovery (Anonymized 821-File Python Repo, 5 Multi-Part Questions, All Arms `5/5`)

| Harness | Arm | Wall Time | Turns / Calls | Context / Cost | Delta vs Stock |
|---|---|---:|---:|---:|---|
| **Antigravity (`Gemini 4 Neon High`)** | Stock (`grep`/`read`/`run_command`) | 110.02 s | 11 turns · 30 tools | 88.7k in · 494.8k cache (583.5k prompt) | — |
| **Antigravity (`Gemini 4 Neon High`)** | **`v0.6.1` Skill + CLI** | **108.07 s** | **6 turns · 16 tools** | **66.9k in · 211.8k cache (278.7k prompt)** | **`-45.5%` turns · `-46.7%` tools · `-52.2%` prompt tok** |
| **Antigravity (`Gemini 4 Neon Medium`)** | Stock (`grep`/`read`/`run_command`) | 84.32 s | 7 turns · 15 tools | 55.9k in · 214.0k cache (269.9k prompt) | — |
| **Antigravity (`Gemini 4 Neon Medium`)** | `v0.6.1` Skill + CLI | **83.19 s** | 7 turns · **11 tools** | 58.9k in · 218.2k cache (277.0k prompt) | **Parity** (`-1.3%` wall · `-26.7%` tools · `+2.6%` prompt tok) |
| **Antigravity (`Gemini 4 Neon Medium`)** | `v0.6.1` Lazy MCP (`call_mcp_tool`) | 85.62 s | 10 turns · 17 tools | 80.6k in · 334.3k cache (414.9k prompt) | **`+53.7%` prompt tok** vs Stock (`+49.8%` vs CLI) |
| **Claude Code (`Opus`)** | Stock (`Glob`/`Grep`/`Read`/`Bash`) | 38.10 s | 20 turns | 277k cache rd · `$0.50` | — |
| **Claude Code (`Opus`)** | **`v0.5.3` Skill + CLI** | **26.02 s** | **5 turns** | **128k cache rd · `$0.33`** | **`-31.7%` wall · `-75%` turns · `-53.7%` cache · `-33%` cost** |
| **Codex (`gpt-6.3-astra`, `-s read-only` low)** | Stock Shell (`rg`/`sed`) | 29.49 s | 4 calls | 17.2k tok | — |
| **Codex (`gpt-6.3-astra`, `-s read-only` low)** | `v0.5.3` Skill + CLI (`readonly-lexical`) | 29.54 s | 4 calls | 19.1k tok | **`+0.05 s` parity** (zero Seatbelt retries) |
| **Codex (`gpt-6.3-astra`, `-s read-only` high)** | Stock Shell (`rg`/`sed`) | 32.20 s | 6 calls | 25.1k tok | — |
| **Codex (`gpt-6.3-astra`, `-s read-only` high)** | **`v0.5.3` Skill + CLI (`readonly-lexical`)** | 33.95 s | **3 calls** | **24.6k tok** | **`-50%` calls · `-2.1%` tokens** |

### 2. End-to-End 4-Bug Coding Sweep (Orphan Clones, No Git History, 78 Offline Tests, 0 Test Files Touched — 5–0 Sweep)

| Harness | Arm | Wall Time | Calls / Turns | Tokens / Cost | Result |
|---|---|---:|---:|---:|---|
| **Antigravity (`Gemini 4 Neon Medium`)** | Stock vs **`v0.6.1` Skill + CLI** | 103.00 s → **68.10 s** (`-33.9%`) | 17 → **10 turns** (`-41.2%`) | 617.6k → **358.7k prompt** (`-41.9%`) | **PASS (4 files)** |
| **Antigravity (`Gemini 4 Neon High`)** | Stock vs **`v0.6.1` Skill + CLI** | 75.42 s → **71.16 s** (`-5.6%`) | 11 → **8 turns** (`-27.3%`) | 601.5k → **300.2k prompt** (`-50.1%`) | **PASS (4 files)** |
| **Codex `low` (`workspace-write`)** | Stock vs **`v0.6.0` Skill + CLI** | 43.85 s → **39.84 s** (`-9.1%`) | 11 → **7 calls** (`-36%`) | 16.3k → 21.3k tok | **PASS (4 files)** |
| **Codex `high` (`workspace-write`)** | Stock vs **`v0.6.0` Skill + CLI** | 42.84 s → **36.67 s** (`-14.4%`) | 8 → **6 calls** (`-25%`) | 19.7k → **18.0k tok** (`-8.7%`) | **PASS (4 files)** |
| **Claude Code (`acceptEdits`)** | Stock vs **`v0.6.0` Skill + CLI** | 38.25 s → **33.49 s** (`-12.4%`) | 19 → **15 turns** (`-21%`) | `$0.50` → **`$0.45`** (`-9.9%`) | **PASS (4 files)** |

### 3. Same Engine, Two Fronts: Granular MCP vs Skill + CLI

- **Codex (`llama.cpp`, 1,607 files):** Granular MCP tools (`v0.4.0`) took `44` MCP calls / `99.5 s`; warm 1-call `ane-semantic context` CLI (`v0.6.1`) runs in `77–149 ms` with AST-complete function bodies and zero MCP schema tokens.
- **Antigravity (`Gemini 4 Neon Medium`, 821-file cold repo):** Even with Antigravity's lazy-loaded MCP tools, `v0.6.1` MCP took `10` turns / `414.9k` total prompt tokens vs `7` turns / `277.0k` for 1-call Skill + CLI (**`-33.2%` fewer prompt tokens**).

---

## Local Web Control Panel (`ane-semantic ui`)

Inspect indexed workspaces, freshness, tombstones, watcher status, and nightly `launchd` or `systemd --user` schedules. On Apple Silicon, the panel also shows live signal flow, compute policies (`ane_first`, `balanced`, `ane_strict`), image previews, and benchmarks. The loopback server uses `Host` validation, an `HttpOnly; SameSite=Strict` cookie, and a per-launch `X-ANE-Token`.

```bash
ane-semantic ui --backend auto --open
```

![ane-semantic Control Plane — Home Overview & Live Apple Silicon Signal Flow](docs/screenshots/home_signal_flow.png)

![ane-semantic Search — Live ANE Text-to-Image Search & Inline Image Inspector](docs/screenshots/search_image_preview.png)

---

## Hardware & Compute Policy Details

- **Shared Persistent ANE Daemon (`ane-semantic daemon status|start|stop`):** One user-private (`0600`) Unix-socket daemon (`~770 MiB` RSS, auto-shutdown after 30 min idle) serves Antigravity, Claude Code, Codex, terminal CLI, and `ane-semantic ui` simultaneously with `0 ms` cross-client cold start and automatic `manifest.json` mtime hot-reload.
- **Polite Compute Policies:**
  - `ane_first` *(default)*: Text queries run on Core ML `CPU_AND_NE` (`metal_gpu_touched: false`); allows brief bounded Metal GPU bursts (`char4` INT8 scoring + lazy MLX vision indexing capped at `256 MiB` and evicted on idle).
  - `balanced`: Cooperative Core ML `ComputeUnit.ALL` with bounded GPU cache cap and idle eviction.
  - `ane_strict`: Hard-locks Core ML `CPU_AND_NE`, CPU INT8 galleries, and CPU vision (`mx.stream(mx.cpu)`).
- **Microbenchmarks (`ane-semantic bench` on Apple M5 Max, 128 GB):**
  - Core ML `CPU_AND_NE` `EmbeddingGemma 2` (`seq_len=128`): **4.38 ms** p50 encode (**4.73 ms** incl. IPC, `metal_gpu_touched: false`)
  - Metal `char4` INT8 Exact Cosine (`1,000,000 × 256D`): **0.805 ms** p50 score (**1.432 ms** Top-16, **322.8 GB/s**, **`0.0`** max abs diff vs CPU INT8 on a 4,096-row parity slice)
  - Metal `char4` INT8 Exact Cosine (`100,000 × 256D`): **0.362 ms** p50 score (**0.819 ms** Top-16)
  - Multimodal ANE Text → Image Search (`namespace="image"`): **17.23 ms** total (`11.14 ms` ANE + `4.81 ms` Metal, `cos 0.7321`)
- **Microbenchmarks (`ane-semantic bench` on Linux — Ryzen 7 9800X3D + RTX 5090, `torch 2.15+cu132`):**
  - `torch_cpu` (`--backend auto`, `bf16` via `avx512_bf16`, 8 threads): **15.16 ms** p50 encode (**15.70 ms** incl. IPC, `cuda_gpu_touched: false`, `0 MiB` VRAM)
  - `torch_gpu` (`--backend torch_gpu`, `bf16`): **14.81 ms** p50 encode (**15.20 ms** incl. IPC, `517 MiB` VRAM allocated; **`1.0000`** `fp32` and **`0.99995+`** `bf16` cosine parity vs CPU `fp32`)
  - `cuda_int8` INT8 Tensor Core Exact Cosine (`1,000,000 × 256D`): **2.746 ms** p50 score (**94.68 GB/s**, **`0.0`** max abs diff vs CPU INT8)
  - `torch_gpu_turbo` (`--turbo`, `batch_size=32`): **1,698.5 chunks/s** warm (`664 MiB` reserved peak, **`0.0 MiB`** allocated/cached after unload)

---

## Optional: Remote / No-Shell MCP Server (`ane-semantic mcp`)

For agents without shell access (Claude Desktop, remote clients, or MCP-only IDEs), the exact same engine runs as a stdlib stdio MCP server exposing `semantic_packet`, `semantic_context`, `semantic_search`, `semantic_grep`, `semantic_read` (including lossless PNG inline images), `semantic_symbols`, `semantic_sync`, `semantic_roots`, and `semantic_health`:

```json
{
  "mcpServers": {
    "ane-semantic": {
      "command": "/path/to/ane-semantic",
      "args": ["mcp", "--backend", "auto"]
    }
  }
}
```

---

## Quiet overnight maintenance (`launchd` or `systemd --user`)

Maintenance syncs and compacts registered workspaces using each root's log setting. It runs on AC power by default.

```bash
ane-semantic maintain --backend auto
ane-semantic schedule install --hour 3 --minute 0
ane-semantic schedule status
```

## Architecture Blueprints & Security

- Architecture blueprints: **[docs/USE_CASES.md](docs/USE_CASES.md)** ([Zero-Contention Sidecar](docs/assets/ane_sidecar_architecture.jpg) · [Multi-Repo Hybrid](docs/assets/monorepo_hybrid_search.jpg) · [Air-Gapped Privacy](docs/assets/air_gapped_local_privacy.jpg) · [16 GB M4 Mini Budget](docs/assets/m4_mac_mini_16gb_budget.jpg) · [Universal MCP Hub](docs/assets/universal_mcp_hub.jpg))
- Security boundary & secret-file exclusions: **[SECURITY.md](SECURITY.md)** (strictly blocks `.ssh`, `.aws`, `.env`, `*.pem`, `*.key`, `../` traversal, and offloaded iCloud `SF_DATALESS` stubs)
- Changelog: **[CHANGELOG.md](CHANGELOG.md)** · Contributing: **[CONTRIBUTING.md](CONTRIBUTING.md)** · License: **[MIT](LICENSE)**
