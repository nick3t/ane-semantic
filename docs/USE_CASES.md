# `ane-semantic` Architecture & Use Cases

Five real-world ways developers run `ane-semantic` locally on Apple Silicon (and Linux via zero-GPU `torch_cpu` or opt-in CUDA/ROCm `torch_gpu`) without cloud vector databases or GPU contention.

---

## 1. Zero-Contention Local LLM Sidecar
Keep your local LLM / coding model running at full Metal GPU speed while `ane-semantic` isolates text embedding onto the 16-core Apple Neural Engine (`CPU_AND_NE`) and bounds Metal bursts politely.

![Zero-Contention Local LLM Sidecar](assets/ane_sidecar_architecture.jpg)

---

## 2. Sub-Millisecond Multi-Repo Hybrid Search
Combine exact mean-centered `256D INT8` Metal `char4` cosine scoring (`0.0` max abs diff vs. CPU) with a pure-C99 BM25 lexical fastpath and exact `768D FP16` RRF reranking across dozens of repositories with a single ANE query encode.

![Multi-Repo Hybrid Semantic Search](assets/monorepo_hybrid_search.jpg)

---

## 3. 100% Local Air-Gapped Knowledge & Privacy Vault
Zero telemetry, zero runtime external API calls, zero cloud vector storage (once model artifacts are cached via `ane-semantic export`, run fully air-gapped with `ANE_SEMANTIC_OFFLINE=1` / `HF_HUB_OFFLINE=1`). Local code, markdown vaults, PDFs/notes, and diagrams stay strictly on-device behind hard-blocked secret rules (`.ssh`, `.aws`, `.env`, `*.pem`, `*.key`) and macOS `SF_DATALESS` iCloud exclusions.

![Air-Gapped Local Privacy Vault](assets/air_gapped_local_privacy.jpg)

---

## 4. Base 16 GB M4 Mac Mini Always-On Memory Engine
At `260 bytes` per indexed vector (`256D INT8` + `FP32` scale), 100,000 chunks occupy ~`26 MiB` in RAM, while `768D FP16` rerank vectors stay memory-mapped on SSD—leaving `14+ GiB` free on an entry-level 16 GB Mac Mini.

![16 GB M4 Mac Mini Memory Budget](assets/m4_mac_mini_16gb_budget.jpg)

---

## 5. Universal Zero-Flag Multi-Client MCP Hub
Register workspaces once (`ane-semantic add ...` or `ane-semantic add --home`) and share the exact same live index across **Claude Code, Claude Desktop, Cursor, Antigravity, Codex, and Windsurf** with a 2-line stdio MCP config.

![Universal Multi-Client MCP Hub](assets/universal_mcp_hub.jpg)
