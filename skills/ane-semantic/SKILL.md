---
name: ane-semantic
description: "Fast local semantic coding-loop CLI for Apple Silicon and Linux (`verify`, `packet`, `context`, `impact`). Pick ONE entry point: `verify` for failing tests/builds (even Turn 0), `packet` on Turn 0 of a new chat for a feature/refactor/bug without a traceback, `context` for mid-chat follow-ups or multi-part Q&A, `impact` before changing a shared signature."
---

# `ane-semantic` — Coding-Loop CLI (Pick ONE Entry Point)

| Situation | Command | Do NOT Use |
|---|---|---|
| **Failing test / build / lint** *(even Turn 0)* | `ane-semantic verify -- <cmd>` | Skip `packet`/`context` (`verify` splices failing tests + called impl functions) |
| **Turn 0 of a new chat** *(feature, plan, or bug without traceback)* | `ane-semantic packet "<task>" -b 24000` | Don't also call `context`; don't re-run `packet` mid-chat once oriented; don't pack 3–5 unrelated Qs |
| **Mid-chat follow-up, multi-part Q&A (2–5 Qs), or fast lookup** | `ane-semantic context "q1" "q2" -b 18000` | Skip `packet` (tree/codemap overhead starves Q&A and wastes tokens mid-chat) and `rg` loops |
| **Right before changing a shared signature / contract** | `ane-semantic impact <sym> --no-def` | Skip `packet` (caps deps at 12; `impact` returns exhaustive call sites) |

## 1. `ane-semantic verify -- <cmd...>` (Debug & Final Check)
- Wraps `pytest`, `cargo test`, `go test`, `bun test`, `vitest`, `tsc`, `ruff`, etc.: emits **1 line `PASS [...]`** on exit 0, and on failure splices **complete enclosing AST functions** for BOTH failing tests (`>>>`) and called implementation functions (`callee-impl`).
- Do **NOT** re-read files already shown `complete`; edit directly, then re-run `ane-semantic verify -- <cmd>`.

## 2. `ane-semantic packet "<task>" [-b 24000]` (Turn-0 Cold-Start Packet)
- Zero-LLM whole-repo context packet (~80–150 ms warm): focused ASCII repo tree, AST-complete primary spans, **reference-prioritized 1-hop dependency codemaps** (signatures/structs/types only — zero bodies), and covering tests + `verify` command.
- Best on **Turn 0 of a new chat** for one cohesive task. Once oriented, switch to `context`/`impact`/`verify`. For human/oracle web chats, add `--format xml --copy`.

## 3. `ane-semantic context "q1" "q2" ... [-b 18000]` (Mid-Chat & Multi-Part Q&A)
- Dedicates 100% of the budget to answering batched questions (`--scope auto` matches CWD; `--scope all` for cross-repo; `-n code|doc|image`).
- Keep queries natural (skip guessed `-p` regexes). **NEVER pipe to `head`/`tail`** and **DO NOT re-read `complete` spans**.

## 4. `ane-semantic impact <sym...> [--diff] [--no-def]` (Exhaustive Blast Radius)
- Call right before editing a shared function signature, return shape, or public invariant: returns all in-repo call sites + targeted test command in `<100 ms`.

## Maintenance & Remote MCP
- Daemon: `ane-semantic daemon status` | `ane-semantic daemon start`
- Roots/sync: `ane-semantic add /path --name alias` | `ane-semantic maintain`
- Remote/no-shell fallback: `ane-semantic mcp`
