"""Zero-dependency universal Model Context Protocol (MCP) stdio server for ane-semantic.

Works with zero required flags (`ane-semantic mcp`) across all registered workspaces
(`~/.config/ane-semantic/roots.json`, `--repo`/`--root` overrides, or active CWD fallback).
Shares ONE isolated Core ML ANE worker across all loaded roots so 10-20 repositories run
comfortably in ~1 GiB total RAM on Apple Silicon.

Exposed tools (strictly jailed to registered roots; credential files hard-blocked):
  1. semantic_search  - Single-encode cross-root or scoped hybrid RRF search
  2. semantic_grep    - Fast regex/literal search across one or all roots
  3. semantic_read    - Exact line-range file reader (path-traversal & secret-file hardened)
  4. semantic_sync    - Fast incremental mtime sync + optional mean-recentered vacuum compaction
  5. semantic_roots   - List, add (including --home), or remove indexed workspace roots
  6. semantic_health  - Inspect ANE/Metal backends, worker RSS, roots, and nightly maintenance status
"""

from __future__ import annotations

import ast
import base64
import io
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

from . import __version__
from .ane_worker import AneEmbedderClient
from .bm25 import using_c99_fastpath
from .coreml_eg2 import probe_ane_environment, resolve_backend
from .engine import (
    CODE_EXTS,
    DEF_RE,
    HybridSemanticEngine,
    _is_test_path,
    _query_path_tokens,
    _query_wants_tests,
    default_index_dir,
    extract_file_symbols,
    maintain_index,
    sync_index_incremental,
)
from .metal_gallery import cuda_available, metal_available
from .packet import (
    assemble_packet,
    discover_1hop_dependencies,
    extract_file_codemap,
    extract_referenced_identifiers,
)
from .roots import (
    HOME_SKIP_TOP_DIRS,
    SKIP_DIR_SUFFIXES,
    SKIP_DIRS,
    RootEntry,
    add_home_root,
    add_root,
    is_blocked_path,
    is_skipped_dir,
    list_roots,
    remove_root,
)
from .scheduler import load_last_maintenance_report
from .torch_eg2 import torch_gpu_memory_stats
from .turbo_embed import turbo_probe
from .vision import IMAGE_EXTS, mlx_memory_stats, vision_available

SERVER_NAME = "ane-semantic"
SERVER_VERSION = __version__
DEFAULT_PROTOCOL_VERSION = "2024-11-05"
COMPUTE_POLICIES = ("ane_first", "balanced", "ane_strict")

_IDENT_SNAKE_RE = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b")
_IDENT_UPPER_RE = re.compile(r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b")
_IDENT_CAMEL_RE = re.compile(r"\b[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]+\b")
_IDENT_FILE_RE = re.compile(r"\b[A-Za-z0-9_.-]+\.(?:py|c|h|cc|cpp|hpp|m|mm|metal|rs|ts|tsx|js|go|swift|md|toml)\b")
_CALLER_INTENT_RE = re.compile(r"\b(call\s*sites?|callers?|references?|invoked|usages?)\b", re.I)
_C_DEF_RE = re.compile(
    r"^\s*(?:static\s+|inline\s+|extern\s+|const\s+|virtual\s+|LLAMA_API\s+|GGML_API\s+)*"
    r"(?:struct|enum|class|typedef|union|[A-Za-z_][A-Za-z0-9_:*&\s]{1,40}\s+)[A-Za-z_][A-Za-z0-9_:]*\s*(?:\(|\{)"
)


def _extract_code_identifiers(query: str) -> list[str]:
    found: list[str] = []
    for rx in (_IDENT_UPPER_RE, _IDENT_SNAKE_RE, _IDENT_CAMEL_RE, _IDENT_FILE_RE):
        for m in rx.finditer(query):
            tok = m.group(0)
            if tok not in found and len(tok) >= 4:
                found.append(tok)
    return found[:4]


def _camel_to_snake(name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


TOOLS: list[dict[str, Any]] = [
    {
        "name": "semantic_packet",
        "description": (
            "Zero-LLM Turn-0 whole-repo context packet for a new chat starting ONE cohesive multi-file feature, "
            "refactor, or bug without a traceback: focused ASCII repo tree, AST-complete primary spans, "
            "reference-prioritized 1-hop dependency codemaps (signatures/structs/types only — zero bodies), "
            "and covering tests + verify command. Prefer `semantic_context` for mid-chat follow-ups or 2-5 Q&A questions."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Primary task description or architectural question."},
                "queries": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Batch multiple task sub-questions into one packet.",
                },
                "patterns": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional explicit regex/literal rg patterns to include.",
                },
                "symbols": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional exact symbol definitions to anchor the packet.",
                },
                "reads": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "root": {"type": "string"},
                            "start_line": {"type": "integer", "minimum": 1},
                            "end_line": {"type": "integer", "minimum": 1},
                        },
                        "required": ["path"],
                    },
                    "description": "Optional exact file line-range anchors to include in full.",
                },
                "scope": {"type": "string", "default": "auto"},
                "namespace": {"type": "string", "enum": ["all", "code", "doc", "image"], "default": "all"},
                "format": {"type": "string", "enum": ["text", "xml"], "default": "text"},
                "budget_chars": {"type": "integer", "minimum": 4000, "maximum": 96000, "default": 28000},
                "max_primary": {"type": "integer", "minimum": 1, "maximum": 16, "default": 6},
                "max_deps": {"type": "integer", "minimum": 0, "maximum": 24, "default": 12},
                "include_tree": {"type": "boolean", "default": True},
                "include_codemaps": {"type": "boolean", "default": True},
                "include_tests": {"type": "boolean", "default": True},
            },
        },
    },
    {
        "name": "semantic_context",
        "description": (
            "1-call compound context gatherer for mid-chat follow-ups, fast lookups, and multi-part Q&A (2-5 batched queries). "
            "Dedicates 100% of its char budget to numbered AST-complete answer spans fusing ripgrep + symbols + ANE vectors. "
            "Prefer `semantic_packet` on Turn 0 of a new chat when starting a cohesive multi-file edit needing 1-hop codemaps + tests."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Single question or search task."},
                "queries": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Batch multiple questions in ONE call (shared ANE batch + parallel rg).",
                },
                "patterns": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional explicit regex/literal rg patterns to fuse.",
                },
                "symbols": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional symbol names for exact definition + caller lookup.",
                },
                "reads": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "root": {"type": "string"},
                            "start_line": {"type": "integer", "minimum": 1},
                            "end_line": {"type": "integer", "minimum": 1},
                        },
                        "required": ["path"],
                    },
                    "description": "Optional batch of exact file line-range reads in the same call.",
                },
                "scope": {"type": "string", "default": "all"},
                "namespace": {"type": "string", "enum": ["all", "code", "doc", "image"], "default": "all"},
                "budget_chars": {"type": "integer", "minimum": 1500, "maximum": 48000, "default": 12000},
                "include_callers": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "semantic_search",
        "description": "Hybrid ANE + Metal char4 INT8 + C99 BM25 search across code, docs, or images.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "k": {"type": "integer", "minimum": 1, "maximum": 50, "default": 8},
                "scope": {"type": "string", "default": "all"},
                "namespace": {"type": "string", "enum": ["all", "code", "doc", "image"], "default": "all"},
                "exclude_tests": {"type": "boolean", "default": False},
            },
            "required": ["query"],
        },
    },
    {
        "name": "semantic_grep",
        "description": "Fast regex/literal ripgrep search jailed inside registered roots.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string"},
                "scope": {"type": "string", "default": "all"},
                "glob": {"type": "string"},
                "max_results": {"type": "integer", "minimum": 1, "maximum": 200, "default": 40},
                "case_sensitive": {"type": "boolean", "default": False},
            },
            "required": ["pattern"],
        },
    },
    {
        "name": "semantic_read",
        "description": "Read exact numbered lines from a file, or inspect an indexed image inline (PNG/JPEG).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "root": {"type": "string"},
                "start_line": {"type": "integer", "minimum": 1, "default": 1},
                "end_line": {"type": "integer", "minimum": 1, "default": 120},
            },
            "required": ["path"],
        },
    },
    {
        "name": "semantic_symbols",
        "description": "Locate exact symbol definitions + callers (`name`), or list a file's symbol outline (`path`).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "path": {"type": "string"},
                "root": {"type": "string"},
                "scope": {"type": "string", "default": "all"},
                "include_references": {"type": "boolean", "default": False},
                "max_results": {"type": "integer", "minimum": 1, "maximum": 100, "default": 30},
            },
        },
    },
    {
        "name": "semantic_sync",
        "description": "Incremental mtime sync + optional zero-re-embed tombstone compaction (optional Full-Silicon turbo bulk indexing).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scope": {"type": "string", "default": "all"},
                "compact": {"type": "boolean", "default": False},
                "turbo": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "semantic_roots",
        "description": "List, add (or `home: true`), or remove indexed workspace roots.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["list", "add", "remove"], "default": "list"},
                "path": {"type": "string"},
                "name": {"type": "string"},
                "home": {"type": "boolean", "default": False},
                "include_logs": {
                    "type": "boolean",
                    "default": False,
                    "description": "Opt in to append-only .jsonl and .ndjson indexing for this root.",
                },
            },
        },
    },
    {
        "name": "semantic_health",
        "description": "Inspect ANE/Metal/Vision backends, shared daemon status, policy, and indexed roots.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


class SemanticMCPServer:
    """Universal multi-root MCP request handler sharing one zero-GPU Core ML ANE worker."""

    def __init__(
        self,
        repo_root: str | Path | None = None,
        *,
        repo_roots: list[str | Path] | None = None,
        index_dir: str | Path | None = None,
        backend: str = "auto",
        artifacts_dir: str | Path | None = None,
        use_metal: bool = True,
        compute_policy: str = "ane_first",
        gpu_cache_limit_mb: int = 256,
        max_loaded_roots: int = 16,
        embedder: Any | None = None,
    ) -> None:
        self.backend = backend
        self.artifacts_dir = str(Path(artifacts_dir).expanduser()) if artifacts_dir else None
        self._base_use_metal = bool(use_metal)
        self.compute_policy = compute_policy if compute_policy in COMPUTE_POLICIES else "ane_first"
        self.gpu_cache_limit_mb = max(32, min(2048, int(gpu_cache_limit_mb)))
        self.use_metal = False if self.compute_policy == "ane_strict" else self._base_use_metal
        self.max_loaded_roots = max(1, int(max_loaded_roots))
        self._explicit_index_dir = Path(index_dir).expanduser().resolve() if index_dir else None

        self._pinned_roots: list[RootEntry] = []
        raw_roots: list[str | Path] = []
        if repo_root is not None:
            raw_roots.append(repo_root)
        if repo_roots:
            raw_roots.extend(repo_roots)
        home_resolved = Path.home().resolve()
        log_roots = {e.resolved_path() for e in list_roots() if e.include_logs} if raw_roots else set()
        used_names: set[str] = set()
        for r in raw_roots:
            resolved = Path(r).expanduser().resolve()
            if not resolved.is_dir():
                raise FileNotFoundError(f"Repository root does not exist: {resolved}")
            is_home = resolved == home_resolved
            base = "home" if is_home else (re.sub(r"[^A-Za-z0-9._-]+", "-", resolved.name).strip("-") or "workspace")
            alias = base
            n = 2
            while alias in used_names:
                alias = f"{base}-{n}"
                n += 1
            used_names.add(alias)
            self._pinned_roots.append(
                RootEntry(name=alias, path=str(resolved), is_home=is_home, include_logs=resolved in log_roots)
            )

        self._state_lock = threading.RLock()
        self._embedder: Any | None = embedder
        self._owns_embedder: bool = embedder is None
        self._engines: OrderedDict[str, HybridSemanticEngine] = OrderedDict()
        self._engine_mtimes: dict[str, tuple[int, int]] = {}
        self._manifest_summary_cache: dict[str, tuple[tuple[int, int], dict[str, Any] | None]] = {}
        self._probe_cache: tuple[float, dict[str, Any]] | None = None
        self._lexical_engines: dict[str, HybridSemanticEngine] = {}
        self._prewarm_state = "idle"
        self._prewarm_thread: threading.Thread | None = None

    def start_background_prewarm(self) -> None:
        """Warm the Core ML ANE worker and existing root indexes asynchronously without blocking MCP handshake."""
        with self._state_lock:
            if self._prewarm_state in ("warming", "ready"):
                return
            self._prewarm_state = "warming"

        def _warm() -> None:
            try:
                embedder = self._ensure_embedder()
                embedder.status()
                roots = self._active_roots()[: min(4, self.max_loaded_roots)]
                for entry in roots:
                    idx_dir = self._index_dir_for(entry)
                    if (idx_dir / "manifest.json").is_file() and (idx_dir / "meta.jsonl.gz").is_file():
                        self._ensure_engine(entry)
                with self._state_lock:
                    self._prewarm_state = "ready"
            except Exception:
                with self._state_lock:
                    self._prewarm_state = "error"

        t = threading.Thread(target=_warm, name="ane-semantic-prewarm", daemon=True)
        self._prewarm_thread = t
        t.start()

    def _active_roots(self) -> list[RootEntry]:
        """Return pinned roots + persisted global roots (falling back to CWD when none configured)."""
        if self._pinned_roots:
            return list(self._pinned_roots)
        persisted = [e for e in list_roots() if e.resolved_path().is_dir()]
        if persisted:
            return persisted
        cwd = Path.cwd().resolve()
        return [RootEntry(name=cwd.name or "workspace", path=str(cwd), is_home=(cwd == Path.home().resolve()))]

    def _index_dir_for(self, entry: RootEntry) -> Path:
        if self._explicit_index_dir is not None and len(self._active_roots()) == 1:
            return self._explicit_index_dir
        return default_index_dir(entry.resolved_path())

    def _worker_compute_units(self) -> str:
        return "ALL" if self.compute_policy == "balanced" else "CPU_AND_NE"

    def set_compute_policy(self, policy: str, gpu_cache_limit_mb: int | None = None) -> None:
        """Apply a new polite/elastic/strict compute policy live (restarts worker & galleries if needed)."""
        if policy not in COMPUTE_POLICIES:
            raise ValueError(f"compute_policy must be one of {COMPUTE_POLICIES}")
        with self._state_lock:
            prev_cu = self._worker_compute_units()
            prev_metal = self.use_metal
            self.compute_policy = policy
            if gpu_cache_limit_mb is not None:
                self.gpu_cache_limit_mb = max(32, min(2048, int(gpu_cache_limit_mb)))
            self.use_metal = False if self.compute_policy == "ane_strict" else self._base_use_metal

            if self._worker_compute_units() != prev_cu or self.use_metal != prev_metal:
                for eng in self._engines.values():
                    eng.close()
                self._engines.clear()
                self._engine_mtimes.clear()
                if self._embedder is not None and self._owns_embedder:
                    self._embedder.close()
                    self._embedder = None
                self._prewarm_state = "idle"

    def _ensure_embedder(self) -> AneEmbedderClient:
        with self._state_lock:
            if self._embedder is None:
                self._embedder = AneEmbedderClient(
                    backend=self.backend,
                    artifacts_dir=self.artifacts_dir,
                    compute_units=self._worker_compute_units(),
                )
            return self._embedder

    def loaded_roots(self) -> list[str]:
        with self._state_lock:
            return list(self._engines.keys())

    def _select_roots(self, scope: str, cwd: str | Path | None = None) -> list[RootEntry]:
        roots = self._active_roots()
        if not scope or scope == "all":
            return roots
        if scope == "auto":
            if self._pinned_roots:
                return roots
            probe_dir = Path(cwd).expanduser().resolve() if cwd else Path.cwd().resolve()
            matches: list[tuple[int, RootEntry]] = []
            for entry in roots:
                rpath = entry.resolved_path()
                if probe_dir == rpath or probe_dir.is_relative_to(rpath):
                    matches.append((len(rpath.parts), entry))
            if matches:
                matches.sort(key=lambda pair: -pair[0])
                return [matches[0][1]]
            return roots
        for entry in roots:
            if entry.name == scope or entry.path == scope:
                return [entry]
        avail = ", ".join(e.name for e in roots)
        raise ValueError(f"Unknown scope '{scope}'. Active roots: {avail}")

    def _manifest_sig(self, idx_dir: Path) -> tuple[int, int] | None:
        manifest = idx_dir / "manifest.json"
        try:
            st = manifest.stat()
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return None

    def _ensure_engine(self, entry: RootEntry) -> HybridSemanticEngine:
        key = entry.name
        idx_dir = self._index_dir_for(entry)
        disk_sig = self._manifest_sig(idx_dir)
        with self._state_lock:
            if key in self._engines:
                if disk_sig is None or self._engine_mtimes.get(key) == disk_sig:
                    self._engines.move_to_end(key)
                    return self._engines[key]
                existing_eng = self._engines[key]
                if existing_eng.refresh_delta():
                    self._engine_mtimes[key] = disk_sig
                    self._engines.move_to_end(key)
                    return existing_eng
                old = self._engines.pop(key)
                self._engine_mtimes.pop(key, None)
                old.close()

        embedder = self._ensure_embedder()
        if not ((idx_dir / "manifest.json").is_file() and (idx_dir / "meta.jsonl.gz").is_file()):
            sync_index_incremental(
                entry.resolved_path(),
                idx_dir,
                backend=self.backend,
                artifacts_dir=self.artifacts_dir,
                is_home=entry.is_home,
                include_logs=bool(entry.include_logs),
                gpu_cache_limit_mb=self.gpu_cache_limit_mb,
                vision_cpu_only=(self.compute_policy == "ane_strict"),
                embedder=embedder,
            )

        sig_after = self._manifest_sig(idx_dir)
        engine = HybridSemanticEngine(
            idx_dir,
            backend=self.backend,
            artifacts_dir=self.artifacts_dir,
            use_metal=self.use_metal,
            embedder=embedder,
            root_name=entry.name,
        )
        with self._state_lock:
            if key in self._engines and self._engine_mtimes.get(key) == sig_after:
                engine.close()
                self._engines.move_to_end(key)
                return self._engines[key]
            old = self._engines.pop(key, None)
            if old is not None:
                old.close()
            self._engines[key] = engine
            if sig_after is not None:
                self._engine_mtimes[key] = sig_after
            while len(self._engines) > self.max_loaded_roots:
                evicted_key, evicted = self._engines.popitem(last=False)
                self._engine_mtimes.pop(evicted_key, None)
                evicted.close()
            return engine

    def _ensure_lexical_engine(self, entry: RootEntry) -> HybridSemanticEngine | None:
        """Pure read-only BM25 engine loader for strict read-only sandboxes where AF_UNIX daemon IPC is blocked."""
        key = entry.name
        idx_dir = self._index_dir_for(entry)
        if not (idx_dir / "meta.jsonl.gz").is_file():
            return None
        with self._state_lock:
            if key in self._engines:
                return self._engines[key]
            if key in self._lexical_engines:
                return self._lexical_engines[key]
        eng = HybridSemanticEngine(
            idx_dir,
            backend=self.backend,
            artifacts_dir=self.artifacts_dir,
            use_metal=False,
            root_name=entry.name,
            lexical_only=True,
        )
        with self._state_lock:
            self._lexical_engines[key] = eng
            return eng

    def _safe_resolve_in_root(self, entry: RootEntry, rel_path: str) -> tuple[Path, str]:
        if not rel_path or "\x00" in rel_path:
            raise ValueError("Invalid file path")
        root_dir = entry.resolved_path()
        raw = Path(rel_path)
        candidate = (root_dir / raw).resolve() if not raw.is_absolute() else raw.resolve()
        if not candidate.is_relative_to(root_dir):
            raise PermissionError(f"Path escapes registered root '{entry.name}'")
        rel = str(candidate.relative_to(root_dir))
        if is_blocked_path(rel):
            raise PermissionError("Access to credential, secret, or lock files is blocked")
        return candidate, rel

    def tool_search(self, args: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        query = str(args.get("query", "")).strip()
        if not query:
            raise ValueError("query must be non-empty")
        k = max(1, min(50, int(args.get("k", 8))))
        scope = str(args.get("scope", "all"))
        ns = str(args.get("namespace", "all"))
        if ns not in ("all", "code", "doc", "image"):
            raise ValueError("namespace must be one of 'all', 'code', 'doc', 'image'")
        exclude_tests = bool(args.get("exclude_tests", False))

        targets = self._select_roots(scope)
        embedder = self._ensure_embedder()
        t_enc = time.perf_counter()
        q_vecs, enc_meta = embedder.encode([query], dim=768, task_prefix="task: search result | query: ")
        enc_wall_ms = (time.perf_counter() - t_enc) * 1000.0
        pure_encode_ms = float(enc_meta.get("encode_ms", 0.0))
        spawned_now = bool(enc_meta.get("client_spawned_worker", False))
        worker_boot_ms = max(0.0, enc_wall_ms - pure_encode_ms) if spawned_now else 0.0
        q768 = q_vecs[0]

        merged: list[dict[str, Any]] = []
        index_load_ms = 0.0
        gallery_ms = 0.0
        bm25_ms = 0.0
        rerank_ms = 0.0
        use_cuda_gal = bool(self.use_metal and resolve_backend(self.backend) == "torch_gpu" and cuda_available())
        gallery_backend = (
            "metal_char4"
            if (self.use_metal and metal_available())
            else ("cuda_int8" if use_cuda_gal else "cpu_int8")
        )
        searched_roots: list[str] = []

        skip_unbuilt_roots = {str(r) for r in (args.get("skip_unbuilt_roots") or ()) if str(r)}
        skipped_unbuilt_roots: list[str] = []

        for entry in targets:
            idx_dir = self._index_dir_for(entry)
            if entry.name in skip_unbuilt_roots and not (
                (idx_dir / "manifest.json").is_file() and (idx_dir / "meta.jsonl.gz").is_file()
            ):
                skipped_unbuilt_roots.append(entry.name)
                continue
            with self._state_lock:
                already_loaded = entry.name in self._engines
            t_load = time.perf_counter()
            try:
                engine = self._ensure_engine(entry)
            except RuntimeError:
                continue
            if not already_loaded:
                index_load_ms += (time.perf_counter() - t_load) * 1000.0
            searched_roots.append(entry.name)
            sub = engine.search_with_vector(query, q768, k=k, namespace=ns, exclude_tests=exclude_tests)
            gallery_ms += float(sub["gallery_ms"])
            bm25_ms += float(sub["bm25_ms"])
            rerank_ms += float(sub["rerank_ms"])
            merged.extend(sub["results"])

        merged.sort(key=lambda r: (-float(r["rrf_score"]), -float(r["cos_768"]), r["root"], r["path"]))
        res_payload: dict[str, Any] = {
            "query": query,
            "scope": scope,
            "roots_searched": searched_roots,
            "backend": enc_meta.get("backend"),
            "gallery_backend": gallery_backend,
            "timings_ms": {
                "worker_boot_ms": round(worker_boot_ms, 3),
                "index_load_ms": round(index_load_ms, 3),
                "encode_ms": pure_encode_ms,
                "gallery_ms": round(gallery_ms, 4),
                "bm25_ms": round(bm25_ms, 4),
                "rerank_ms": round(rerank_ms, 4),
                "total_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            },
            "results": merged[:k],
        }
        if skipped_unbuilt_roots:
            res_payload["skipped_indexing_roots"] = skipped_unbuilt_roots
        return res_payload

    def tool_grep(self, args: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        pattern = str(args.get("pattern", ""))
        if not pattern:
            raise ValueError("pattern must be non-empty")
        scope = str(args.get("scope", "all"))
        max_results = max(1, min(200, int(args.get("max_results", 40))))
        case_sensitive = bool(args.get("case_sensitive", False))
        glob = args.get("glob")

        targets = self._select_roots(scope)
        rg = shutil.which("rg")
        matches: list[dict[str, Any]] = []
        engine_used = "rg" if rg else "python"

        for entry in targets:
            if len(matches) >= max_results:
                break
            root_dir = entry.resolved_path()
            if rg:
                cmd = [rg, "--json", "--line-number", "--no-heading", "--max-count", "20"]
                if not case_sensitive:
                    cmd.append("--ignore-case")
                if glob:
                    cmd.extend(["--glob", str(glob)])
                for skip in sorted(SKIP_DIRS):
                    cmd.extend(["--glob", f"!{skip}/**", "--glob", f"!**/{skip}/**"])
                for suffix in SKIP_DIR_SUFFIXES:
                    cmd.extend(["--glob", f"!*{suffix}/**", "--glob", f"!**/*{suffix}/**"])
                if entry.is_home:
                    for top in sorted(HOME_SKIP_TOP_DIRS):
                        cmd.extend(["--glob", f"!/{top}/**"])
                cmd.extend(["--", pattern, "."])
                proc = subprocess.run(cmd, cwd=str(root_dir), capture_output=True, text=True, timeout=15)
                for line in proc.stdout.splitlines():
                    if len(matches) >= max_results:
                        break
                    try:
                        ev = json.loads(line)
                    except ValueError:
                        continue
                    if ev.get("type") != "match":
                        continue
                    data = ev["data"]
                    p = (root_dir / data["path"]["text"]).resolve()
                    if not p.is_relative_to(root_dir):
                        continue
                    rel = str(p.relative_to(root_dir))
                    if is_blocked_path(rel) or any(is_skipped_dir(part) for part in Path(rel).parts[:-1]):
                        continue
                    matches.append(
                        {
                            "root": entry.name,
                            "path": rel,
                            "line": int(data["line_number"]),
                            "text": data["lines"]["text"].rstrip("\r\n")[:300],
                        }
                    )
            else:
                flags = 0 if case_sensitive else re.IGNORECASE
                regex = re.compile(pattern, flags)
                for dirpath, dirnames, filenames in os.walk(root_dir):
                    cur = Path(dirpath)
                    dirnames[:] = sorted(
                        d
                        for d in dirnames
                        if not is_skipped_dir(d)
                        and not (entry.is_home and cur == root_dir and d in HOME_SKIP_TOP_DIRS)
                    )
                    for fn in sorted(filenames):
                        if glob and not Path(fn).match(str(glob)):
                            continue
                        fp = cur / fn
                        if fp.is_symlink():
                            continue
                        rel = str(fp.relative_to(root_dir))
                        if is_blocked_path(rel):
                            continue
                        try:
                            if fp.stat().st_size > 256_000:
                                continue
                            lines = fp.read_text(encoding="utf-8", errors="ignore").splitlines()
                        except OSError:
                            continue
                        for idx, text in enumerate(lines, 1):
                            if regex.search(text):
                                matches.append({"root": entry.name, "path": rel, "line": idx, "text": text[:300]})
                                if len(matches) >= max_results:
                                    break
                        if len(matches) >= max_results:
                            break
                    if len(matches) >= max_results:
                        break

        return {
            "engine": engine_used,
            "pattern": pattern,
            "scope": scope,
            "count": len(matches),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "matches": matches,
        }

    def tool_read(self, args: dict[str, Any]) -> dict[str, Any]:
        raw_path = str(args.get("path", ""))
        root_hint = args.get("root")
        roots = self._active_roots()

        entry: RootEntry | None = None
        rel_input = raw_path
        if root_hint:
            entry = self._select_roots(str(root_hint))[0]
        elif len(roots) == 1:
            entry = roots[0]
            prefix = f"{entry.name}/"
            if raw_path.startswith(prefix) and not (entry.resolved_path() / raw_path).exists():
                rel_input = raw_path[len(prefix) :]
        else:
            # Support "<root>/<rel_path>" prefix or absolute path inside a registered root.
            if "/" in raw_path:
                prefix, rest = raw_path.split("/", 1)
                for candidate in roots:
                    if candidate.name == prefix:
                        entry = candidate
                        rel_input = rest
                        break
            if entry is None:
                p = Path(raw_path)
                if p.is_absolute():
                    resolved = p.resolve()
                    for candidate in roots:
                        if resolved.is_relative_to(candidate.resolved_path()):
                            entry = candidate
                            rel_input = str(resolved.relative_to(candidate.resolved_path()))
                            break
            if entry is None:
                found: list[RootEntry] = []
                for candidate in roots:
                    try:
                        target, _ = self._safe_resolve_in_root(candidate, raw_path)
                        if target.is_file():
                            found.append(candidate)
                    except (PermissionError, ValueError):
                        continue
                if len(found) == 1:
                    entry = found[0]
                elif len(found) > 1:
                    names = ", ".join(e.name for e in found)
                    raise ValueError(f"Ambiguous path across multiple roots ({names}); pass the 'root' parameter")
                else:
                    # Run check against first root so traversal/secret errors report PermissionError cleanly
                    self._safe_resolve_in_root(roots[0], raw_path)
                    raise FileNotFoundError(f"File not found in active roots: {raw_path}")

        target, rel = self._safe_resolve_in_root(entry, rel_input)
        if not target.is_file():
            raise FileNotFoundError(f"File not found: {entry.name}/{rel}")
        if target.suffix.lower() in IMAGE_EXTS:
            return self._read_image_payload(entry.name, rel, target)
        start_line = max(1, int(args.get("start_line", 1)))
        end_line = max(start_line, int(args.get("end_line", start_line + 119)))
        if end_line - start_line >= 400:
            end_line = start_line + 399
        lines = target.read_text(encoding="utf-8", errors="ignore").splitlines()
        total = len(lines)
        clipped_end = min(total, end_line)
        body = "\n".join(f"{ln}: {lines[ln - 1]}" for ln in range(start_line, clipped_end + 1))
        return {
            "root": entry.name,
            "path": rel,
            "start_line": start_line,
            "end_line": clipped_end,
            "total_lines": total,
            "content": body,
        }

    def _read_image_payload(self, root_name: str, rel: str, target: Path) -> dict[str, Any]:
        """Encode a crisp inline MCP preview (lossless PNG for PNGs <=600 KiB, JPEG otherwise, max 1024px)."""
        size_bytes = target.stat().st_size
        orig_w: int | None = None
        orig_h: int | None = None
        prev_w: int | None = None
        prev_h: int | None = None
        ext = target.suffix.lower()
        fmt = ext.lstrip(".").upper()
        mime = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}.get(
            ext, "image/jpeg"
        )
        img_bytes: bytes | None = None
        try:
            from PIL import Image

            with Image.open(target) as im:
                orig_w, orig_h = im.size
                fmt = (im.format or fmt).upper()
                if ext == ".png":
                    preview = im.copy()
                    preview.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
                    prev_w, prev_h = preview.size
                    buf = io.BytesIO()
                    preview.save(buf, format="PNG", optimize=True)
                    if buf.tell() <= 600_000:
                        img_bytes = buf.getvalue()
                        mime = "image/png"
                    else:
                        buf = io.BytesIO()
                        preview.convert("RGB").save(buf, format="JPEG", quality=88, optimize=True)
                        img_bytes = buf.getvalue()
                        mime = "image/jpeg"
                else:
                    preview = im.convert("RGB")
                    preview.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
                    prev_w, prev_h = preview.size
                    buf = io.BytesIO()
                    preview.save(buf, format="JPEG", quality=84, optimize=True)
                    img_bytes = buf.getvalue()
                    mime = "image/jpeg"
        except Exception:
            if size_bytes <= 2_000_000:
                img_bytes = target.read_bytes()

        payload: dict[str, Any] = {
            "kind": "image",
            "root": root_name,
            "path": rel,
            "width": orig_w,
            "height": orig_h,
            "preview_width": prev_w or orig_w,
            "preview_height": prev_h or orig_h,
            "format": fmt,
            "preview_mime_type": mime,
            "size_bytes": size_bytes,
            "mime_type": mime,
        }
        if img_bytes is not None:
            payload["_mcp_image"] = {
                "type": "image",
                "data": base64.b64encode(img_bytes).decode("ascii"),
                "mimeType": mime,
            }
        return payload

    def _resolve_read_target(self, raw_path: str, root_hint: Any = None) -> tuple[RootEntry, Path, str]:
        roots = self._active_roots()
        entry: RootEntry | None = None
        rel_input = raw_path
        if root_hint:
            entry = self._select_roots(str(root_hint))[0]
        elif len(roots) == 1:
            entry = roots[0]
            prefix = f"{entry.name}/"
            if raw_path.startswith(prefix) and not (entry.resolved_path() / raw_path).exists():
                rel_input = raw_path[len(prefix) :]
        else:
            if "/" in raw_path:
                prefix, rest = raw_path.split("/", 1)
                for candidate in roots:
                    if candidate.name == prefix:
                        entry = candidate
                        rel_input = rest
                        break
            if entry is None:
                p = Path(raw_path)
                if p.is_absolute():
                    resolved = p.resolve()
                    for candidate in roots:
                        if resolved.is_relative_to(candidate.resolved_path()):
                            entry = candidate
                            rel_input = str(resolved.relative_to(candidate.resolved_path()))
                            break
            if entry is None:
                found: list[RootEntry] = []
                for candidate in roots:
                    try:
                        t_cand, _ = self._safe_resolve_in_root(candidate, raw_path)
                        if t_cand.is_file():
                            found.append(candidate)
                    except (PermissionError, ValueError):
                        continue
                if len(found) == 1:
                    entry = found[0]
                elif len(found) > 1:
                    names = ", ".join(e.name for e in found)
                    raise ValueError(f"Ambiguous path across multiple roots ({names}); pass the 'root' parameter")
                else:
                    self._safe_resolve_in_root(roots[0], raw_path)
                    raise FileNotFoundError(f"File not found in active roots: {raw_path}")
        target, rel = self._safe_resolve_in_root(entry, rel_input)
        if not target.is_file():
            raise FileNotFoundError(f"File not found: {entry.name}/{rel}")
        return entry, target, rel

    def tool_symbols(self, args: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        name = str(args.get("name") or "").strip()
        raw_path = str(args.get("path") or "").strip()
        scope = str(args.get("scope", "all"))
        include_refs = bool(args.get("include_references", False))
        max_results = max(1, min(100, int(args.get("max_results", 30))))

        if not name and not raw_path:
            raise ValueError("Provide either 'name' (to locate definitions/callers) or 'path' (for a file symbol outline)")

        if raw_path and not name:
            entry, target, rel = self._resolve_read_target(raw_path, args.get("root"))
            syms = extract_file_symbols(target)
            return {
                "mode": "outline",
                "root": entry.name,
                "path": rel,
                "count": len(syms),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "symbols": syms[:max_results],
            }

        needle = name.lower()
        defs: list[dict[str, Any]] = []
        targets = self._select_roots(scope)
        for entry in targets:
            root_dir = entry.resolved_path()
            for dirpath, dirnames, filenames in os.walk(root_dir):
                cur = Path(dirpath)
                dirnames[:] = [
                    d
                    for d in sorted(dirnames)
                    if not is_skipped_dir(d)
                    and not (entry.is_home and cur == root_dir and d in HOME_SKIP_TOP_DIRS)
                ]
                for fn in sorted(filenames):
                    fp = cur / fn
                    if fp.is_symlink() or fp.suffix.lower() not in CODE_EXTS:
                        continue
                    rel = str(fp.relative_to(root_dir))
                    if is_blocked_path(rel):
                        continue
                    try:
                        if fp.stat().st_size > 256_000:
                            continue
                        raw_text = fp.read_text(encoding="utf-8", errors="ignore")
                    except OSError:
                        continue
                    if needle not in raw_text.lower():
                        continue
                    for sym in extract_file_symbols(fp, raw_text.splitlines()):
                        sname = str(sym["name"])
                        short = sname.rsplit(".", 1)[-1]
                        if needle in sname.lower() or needle in short.lower():
                            exact = sname.lower() == needle or short.lower() == needle
                            defs.append({"root": entry.name, "path": rel, "exact": exact, **sym})
        defs.sort(key=lambda d: (not d["exact"], d["path"].startswith("tests/"), d["root"], d["path"], d["start_line"]))
        trimmed_defs = [{k: v for k, v in d.items() if k != "exact"} for d in defs[:max_results]]

        out: dict[str, Any] = {
            "mode": "lookup",
            "name": name,
            "scope": scope,
            "definition_count": len(trimmed_defs),
            "definitions": trimmed_defs,
        }
        if include_refs:
            def_lines = {(d["root"], d["path"], int(d["start_line"])) for d in trimmed_defs}
            short_sym = name.rsplit(".", 1)[-1]
            grep_res = self.tool_grep(
                {"pattern": rf"\b{re.escape(short_sym)}\b", "scope": scope, "max_results": min(60, max_results * 2), "case_sensitive": True}
            )
            refs = [
                m
                for m in grep_res.get("matches", [])
                if (m["root"], m["path"], int(m["line"])) not in def_lines
            ][:max_results]
            out["reference_count"] = len(refs)
            out["references"] = refs
        out["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return out

    def _expand_span_ast_complete(
        self,
        root_name: str,
        rel_path: str,
        start_line: int,
        end_line: int,
        *,
        max_lines: int = 115,
        file_cache: dict[tuple[str, str], tuple[list[str], list[tuple[int, int, str, bool]] | None]],
    ) -> tuple[int, int, str, bool]:
        """Snap a chunk span to its enclosing AST function/class (Python) or balanced-brace block so agents never re-read chopped functions."""
        cache_key = (root_name, rel_path)
        cached = file_cache.get(cache_key)
        if cached is None:
            entry = self._select_roots(root_name)[0]
            try:
                target, _ = self._safe_resolve_in_root(entry, rel_path)
            except Exception:
                return start_line, end_line, "", False
            if not target.is_file() or target.suffix.lower() in IMAGE_EXTS:
                return start_line, end_line, "", False
            try:
                raw_text = target.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                return start_line, end_line, "", False
            lines = raw_text.splitlines()
            py_nodes: list[tuple[int, int, str, bool]] | None = None
            if target.suffix.lower() == ".py":
                py_nodes = []
                try:
                    tree = ast.parse(raw_text)
                    for node in ast.walk(tree):
                        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                            s_n = int(node.lineno)
                            if getattr(node, "decorator_list", None):
                                s_n = min(s_n, *(int(d.lineno) for d in node.decorator_list))
                            e_n = int(getattr(node, "end_lineno", s_n) or s_n)
                            py_nodes.append((s_n, e_n, node.name, isinstance(node, ast.ClassDef)))
                except SyntaxError:
                    py_nodes = []
            cached = (lines, py_nodes)
            file_cache[cache_key] = cached

        lines, py_nodes = cached
        n_lines = len(lines)
        if n_lines == 0:
            return start_line, end_line, "", False

        s = max(1, min(n_lines, int(start_line)))
        e = max(s, min(n_lines, int(end_line)))

        # Python AST-complete snapping (expand outward to full function/class; never shrink a larger chunk to a 2-line stub!)
        if py_nodes is not None:
            overlapping = [
                (sn, en, nm, is_cls)
                for (sn, en, nm, is_cls) in py_nodes
                if sn <= e and en >= s and (en - sn + 1) <= max_lines
            ]
            # Prefer enclosing FunctionDef/AsyncFunctionDef first, then substantial ClassDef (>=5 lines)
            funcs = [x for x in overlapping if not x[3] and (x[1] - x[0] + 1) >= 4]
            if funcs:
                best = max(funcs, key=lambda x: (min(x[1], e) - max(x[0], s), x[1] - x[0]))
                ns, ne = min(s, best[0]), max(e, best[1])
                if ne - ns + 1 <= max_lines:
                    return ns, ne, best[2], True
                return best[0], best[1], best[2], True
            classes = [x for x in overlapping if x[3] and (x[1] - x[0] + 1) >= 6]
            if classes:
                best = max(classes, key=lambda x: (min(x[1], e) - max(x[0], s), x[1] - x[0]))
                ns, ne = min(s, best[0]), max(e, best[1])
                if ne - ns + 1 <= max_lines:
                    return ns, ne, best[2], True
                return best[0], best[1], best[2], True
            # Top-of-file constants/SQL/imports preamble (e.g. lines 1..110): expand to cover contiguous constants
            if s <= 45 and e - s + 1 < 65:
                limit = min(n_lines, s + 75)
                next_defs = sorted(sn for sn, _, _, _ in py_nodes if sn > e)
                if next_defs and next_defs[0] <= limit:
                    ne = max(e, next_defs[0] - 1)
                else:
                    ne = min(limit, max(e, 65))
                return s, ne, "", False
            return s, min(n_lines, min(e, s + max_lines - 1)), "", False

        # Brace-delimited language block snapping (.c/.h/.cpp/.rs/.ts/.js/.go/.m/.swift/.java)
        ext = Path(rel_path).suffix.lower()
        if ext in {".c", ".h", ".cc", ".cpp", ".hpp", ".m", ".mm", ".metal", ".rs", ".ts", ".tsx", ".js", ".jsx", ".go", ".swift", ".java"}:
            # Find opening '{' near s (walking up to 12 lines back or 10 lines forward)
            open_ln = None
            for cand in range(max(1, s - 12), min(n_lines, s + 12) + 1):
                if "{" in lines[cand - 1]:
                    open_ln = cand
                    break
            if open_ln is not None:
                # Step back up to 5 lines for function signature above '{'
                sig_start = open_ln
                for back in range(1, 6):
                    if open_ln - back < 1:
                        break
                    prev_t = lines[open_ln - back - 1].strip()
                    if not prev_t or prev_t.endswith((";", "}", "{")):
                        break
                    sig_start = open_ln - back
                depth = 0
                found_end = None
                for cur in range(open_ln, min(n_lines, sig_start + max_lines) + 1):
                    ln_txt = lines[cur - 1]
                    depth += ln_txt.count("{") - ln_txt.count("}")
                    if depth <= 0 and "}" in ln_txt:
                        found_end = cur
                        break
                if found_end is not None and found_end >= s:
                    return min(s, sig_start), max(e, found_end), "", True

        return s, min(n_lines, min(e, s + max_lines - 1)), "", False

    def _slice_disk_lines(self, root_name: str, rel_path: str, start_line: int, end_line: int) -> tuple[int, int, str]:
        entry = self._select_roots(root_name)[0]
        target, _ = self._safe_resolve_in_root(entry, rel_path)
        if not target.is_file() or target.suffix.lower() in IMAGE_EXTS:
            return start_line, start_line, ""
        try:
            lines = target.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            return start_line, start_line, ""
        if not lines:
            return 1, 1, ""
        s = max(1, int(start_line))
        e = min(len(lines), max(s, int(end_line)))
        body = "\n".join(f"{ln}: {lines[ln - 1]}" for ln in range(s, e + 1))
        return s, e, body

    def _rg_probe_for_query(
        self,
        query: str,
        scope: str,
        wants_tests: bool,
        q_path_toks: frozenset[str],
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """Extract exact code identifiers from query, run ripgrep (+ refactored suffix stemmer), and rank matches."""
        idents = _extract_code_identifiers(query)
        ranked_spans: list[dict[str, Any]] = []
        caller_lines: list[str] = []
        want_callers = bool(_CALLER_INTENT_RE.search(query))

        for ident in idents:
            if "." in ident and "/" not in ident and ident.rsplit(".", 1)[-1].lower() in (
                "py", "c", "h", "cc", "cpp", "hpp", "m", "mm", "metal", "rs", "ts", "tsx", "js", "go", "swift", "md", "toml"
            ):
                continue
            matches = self.tool_grep(
                {"pattern": rf"\b{re.escape(ident)}\b", "scope": scope, "case_sensitive": True, "max_results": 200}
            ).get("matches", [])
            via = f"rg:{ident}"

            # Automatic stale/refactored identifier stemmer (e.g. llama_kv_cache_seq_rm -> *_seq_rm)
            if not matches and "_" in ident:
                parts = [p for p in ident.split("_") if p]
                if len(parts) >= 3:
                    tail_pat = rf"\b[A-Za-z0-9_]+_{re.escape(parts[-2])}_{re.escape(parts[-1])}\b"
                    matches = self.tool_grep(
                        {"pattern": tail_pat, "scope": scope, "case_sensitive": True, "max_results": 200}
                    ).get("matches", [])
                    via = f"rg-stem:*_{parts[-2]}_{parts[-1]}"
            elif not matches and _IDENT_CAMEL_RE.fullmatch(ident):
                snake = _camel_to_snake(ident)
                matches = self.tool_grep(
                    {"pattern": rf"\b{re.escape(snake)}\b", "scope": scope, "case_sensitive": False, "max_results": 120}
                ).get("matches", [])
                via = f"rg-snake:{snake}"

            if not matches:
                continue

            # Skip bare CamelCase product names (e.g. "GraphQL", "OpenAI") that only appear in prose/docstrings with no symbol definition
            is_bare_camel = bool(_IDENT_CAMEL_RE.fullmatch(ident)) and "_" not in ident
            if is_bare_camel and not any(
                DEF_RE.match(str(m.get("text", ""))) or _C_DEF_RE.match(str(m.get("text", "")))
                for m in matches[:40]
            ):
                continue

            scored_hits: list[tuple[float, dict[str, Any]]] = []
            for m in matches:
                rel = str(m["path"])
                txt = str(m.get("text", ""))
                sc = 1.0
                is_hdr = rel.endswith((".h", ".hpp")) or "/include/" in f"/{rel}"
                is_def = bool(DEF_RE.match(txt) or _C_DEF_RE.match(txt))
                if is_def:
                    sc += 3.2
                if is_hdr and not txt.strip().startswith(("//", "*", "#include")):
                    sc += 1.6
                if txt.strip().startswith(("//", "*", "#")):
                    sc -= 1.2
                if q_path_toks:
                    ptoks = set(re.findall(r"[a-z0-9]{4,}", rel.lower()))
                    sc += min(9.0, 3.5 * len(q_path_toks.intersection(ptoks)))
                if not wants_tests and _is_test_path(rel):
                    sc -= 2.5
                if rel.endswith((".md", ".txt", ".rst")):
                    sc -= 1.5
                scored_hits.append((sc, m))
            scored_hits.sort(key=lambda x: (-x[0], x[1]["path"], x[1]["line"]))

            # Pick top 2 distinct files (favoring path-matched + header/impl diversity)
            picked_files: set[tuple[str, str]] = set()
            for sc, m in scored_hits:
                key = (m["root"], m["path"])
                if key in picked_files:
                    continue
                picked_files.add(key)
                ln = int(m["line"])
                ranked_spans.append(
                    {
                        "root": m["root"],
                        "path": m["path"],
                        "start_line": max(1, ln - 3),
                        "end_line": ln + 26,
                        "symbol": ident,
                        "via": via,
                        "score": 10.0 + sc,
                    }
                )
                if len(picked_files) >= 2:
                    break

            if want_callers:
                seen_call_files: set[tuple[str, str]] = set()
                for _sc, m in scored_hits:
                    txt = str(m.get("text", "")).strip()
                    rel = str(m["path"])
                    if rel.endswith((".h", ".hpp", ".md", ".txt")) or txt.startswith(("//", "*")):
                        continue
                    if DEF_RE.match(txt) or _C_DEF_RE.match(txt):
                        continue
                    if not wants_tests and _is_test_path(rel):
                        continue
                    ckey = (m["root"], rel)
                    if ckey in seen_call_files:
                        continue
                    seen_call_files.add(ckey)
                    caller_lines.append(f"  caller: {rel}:{m['line']}: {txt[:110]}")
                    if len(caller_lines) >= 4:
                        break
        return ranked_spans, caller_lines

    def tool_context(self, args: dict[str, Any]) -> dict[str, Any]:
        """1-call compound context gatherer fusing batched ANE vectors, ripgrep (+ suffix stemmer), AST symbols, and exact disk slicing."""
        t0 = time.perf_counter()
        scope = str(args.get("scope", "all"))
        ns = str(args.get("namespace", "all"))
        if ns not in ("all", "code", "doc", "image"):
            raise ValueError("namespace must be one of 'all', 'code', 'doc', 'image'")
        budget_default = 18_000 if len(args.get("queries") or []) >= 3 else 12_000
        budget_chars = max(1500, min(48_000, int(args.get("budget_chars") or budget_default)))
        include_callers = bool(args.get("include_callers", False))

        queries: list[str] = []
        if args.get("query"):
            q1 = str(args["query"]).strip()
            if q1:
                queries.append(q1)
        if args.get("queries"):
            for item in args["queries"]:
                qs = str(item).strip()
                if qs:
                    queries.append(qs)
        patterns = [str(p).strip() for p in (args.get("patterns") or []) if str(p).strip()]
        symbols = [str(s).strip() for s in (args.get("symbols") or []) if str(s).strip()]
        reads = list(args.get("reads") or [])

        if not queries and not patterns and not symbols and not reads:
            raise ValueError("Provide at least one of 'query', 'queries', 'patterns', 'symbols', or 'reads'")

        targets = self._select_roots(scope, cwd=args.get("cwd"))
        resolved_scope = targets[0].name if len(targets) == 1 else "all"
        sections: list[tuple[str, list[dict[str, Any]], list[str]]] = []

        # 1) Explicit batched file reads
        if reads:
            read_spans: list[dict[str, Any]] = []
            default_root = targets[0].name if len(targets) == 1 else None
            for r in reads[:20]:
                entry, _, rel = self._resolve_read_target(str(r.get("path", "")), r.get("root") or default_root)
                s_ln = max(1, int(r.get("start_line", 1)))
                e_ln = max(s_ln, int(r.get("end_line", s_ln + 80)))
                read_spans.append(
                    {"root": entry.name, "path": rel, "start_line": s_ln, "end_line": e_ln, "symbol": "", "via": "read"}
                )
            sections.append(("READS", read_spans, []))

        # 2) Explicit symbol definitions + optional callers
        for sym_name in symbols[:8]:
            sres = self.tool_symbols(
                {"name": sym_name, "scope": resolved_scope, "include_references": include_callers, "max_results": 6}
            )
            sym_spans: list[dict[str, Any]] = []
            notes: list[str] = []
            for d in sres.get("definitions", [])[:3]:
                sym_spans.append(
                    {
                        "root": d["root"],
                        "path": d["path"],
                        "start_line": int(d["start_line"]),
                        "end_line": min(int(d["end_line"]), int(d["start_line"]) + 45),
                        "symbol": str(d["name"]),
                        "via": "ast",
                    }
                )
            for ref in sres.get("references", [])[:4]:
                notes.append(f"  caller: {ref['path']}:{ref['line']}: {str(ref.get('text', '')).strip()[:110]}")
            sections.append((f"SYM: {sym_name}", sym_spans, notes))

        # 3) Explicit ripgrep patterns (deferred after primary Q1..Qn sections so guessed regexes don't crowd out answers)
        rg_sections: list[tuple[str, list[dict[str, Any]], list[str]]] = []
        for pat in patterns[:8]:
            gres = self.tool_grep({"pattern": pat, "scope": resolved_scope, "max_results": 60, "case_sensitive": False})
            pat_spans: list[dict[str, Any]] = []
            scored_m: list[tuple[float, dict[str, Any]]] = []
            for m in gres.get("matches", []):
                rel = str(m["path"])
                txt = str(m.get("text", ""))
                sc = 1.0
                if DEF_RE.match(txt) or _C_DEF_RE.match(txt):
                    sc += 3.0
                if _is_test_path(rel):
                    sc -= 2.5
                if "/routes/" in f"/{rel}" or "/views/" in f"/{rel}":
                    sc -= 1.2
                if rel.endswith((".md", ".txt", ".rst")):
                    sc -= 1.5
                scored_m.append((sc, m))
            scored_m.sort(key=lambda x: (-x[0], x[1]["path"], x[1]["line"]))
            seen_f: set[tuple[str, str]] = set()
            for _sc, m in scored_m:
                fkey = (m["root"], m["path"])
                if fkey in seen_f:
                    continue
                seen_f.add(fkey)
                ln = int(m["line"])
                pat_spans.append(
                    {"root": m["root"], "path": m["path"], "start_line": max(1, ln - 3), "end_line": ln + 35, "symbol": pat, "via": "rg"}
                )
                if len(pat_spans) >= 2:
                    break
            if pat_spans:
                rg_sections.append((f"RG: {pat}", pat_spans, []))

        # 4) Batched ANE + parallel ripgrep fused queries (with zero-retry read-only lexical fallback if sandbox blocks AF_UNIX)
        worker_boot_ms = 0.0
        index_load_ms = 0.0
        readonly_fallback = bool(args.get("readonly_hint", False))
        file_ast_cache: dict[tuple[str, str], tuple[list[str], list[tuple[int, int, str, bool]] | None]] = {}
        if queries:
            q_vecs: Any = None
            if readonly_fallback:
                q_vecs = [None] * len(queries)
            else:
                try:
                    embedder = self._ensure_embedder()
                    t_enc = time.perf_counter()
                    q_vecs, enc_meta = embedder.encode(queries, dim=768, task_prefix="task: search result | query: ")
                    enc_wall_ms = (time.perf_counter() - t_enc) * 1000.0
                    pure_enc = float(enc_meta.get("encode_ms", 0.0))
                    if enc_meta.get("client_spawned_worker"):
                        worker_boot_ms = max(0.0, enc_wall_ms - pure_enc)
                except PermissionError:
                    readonly_fallback = True
                    q_vecs = [None] * len(queries)

            engines: list[HybridSemanticEngine] = []
            for entry in targets:
                t_ld = time.perf_counter()
                if readonly_fallback:
                    eng_opt = self._ensure_lexical_engine(entry)
                    if eng_opt is not None:
                        index_load_ms += (time.perf_counter() - t_ld) * 1000.0
                        engines.append(eng_opt)
                    continue
                with self._state_lock:
                    loaded = entry.name in self._engines
                try:
                    eng = self._ensure_engine(entry)
                except RuntimeError:
                    continue
                if not loaded:
                    index_load_ms += (time.perf_counter() - t_ld) * 1000.0
                engines.append(eng)

            max_ast_lines = 115
            for qi, (q_text, q768) in enumerate(zip(queries, q_vecs, strict=True), 1):
                wants_tests = _query_wants_tests(q_text)
                q_path_toks = _query_path_tokens(q_text)
                rg_spans, caller_notes = self._rg_probe_for_query(q_text, resolved_scope, wants_tests, q_path_toks)

                hits: list[dict[str, Any]] = []
                for eng in engines:
                    if readonly_fallback or q768 is None:
                        sub = eng.search_lexical(q_text, k=10, namespace=ns)
                    else:
                        sub = eng.search_with_vector(q_text, q768, k=10, namespace=ns)
                    hits.extend(sub["results"])
                hits.sort(key=lambda r: (-float(r["rrf_score"]), -float(r["cos_768"])))

                fused: list[dict[str, Any]] = list(rg_spans)
                img_notes: list[str] = []
                # Diversify across up to 3 distinct files (allowing up to 2 spans in primary #1 file)
                file_counts: dict[tuple[str, str], int] = {}
                for h in hits:
                    if h["namespace"] == "image":
                        if len(img_notes) < 2:
                            img_notes.append(
                                f"  [IMG cos={h['cos_768']}] {h['root']}/{h['path']} ({h.get('width')}x{h.get('height')} {h.get('format')}) -> call semantic_read to view"
                            )
                        continue
                    fkey = (h["root"], h["path"])
                    n_cur = file_counts.get(fkey, 0)
                    max_for_file = 2 if (not file_counts or fkey == next(iter(file_counts))) else 1
                    if n_cur >= max_for_file:
                        continue
                    if fkey not in file_counts and len(file_counts) >= 3:
                        continue
                    file_counts[fkey] = n_cur + 1
                    syms = h.get("symbols") or []
                    via_lbl = "bm25" if readonly_fallback else f"ane:{h['cos_768']:.2f}"
                    fused.append(
                        {
                            "root": h["root"],
                            "path": h["path"],
                            "start_line": int(h["start_line"]),
                            "end_line": int(h["end_line"]),
                            "symbol": syms[0] if syms else "",
                            "via": via_lbl,
                            "score": float(h["rrf_score"]) * 100.0,
                        }
                    )

                # Expand each hit to complete enclosing AST function/class BEFORE merging so nothing gets chopped mid-body
                expanded: list[dict[str, Any]] = []
                for sp in fused:
                    es, ee, ast_sym, is_complete = self._expand_span_ast_complete(
                        sp["root"],
                        sp["path"],
                        int(sp["start_line"]),
                        int(sp["end_line"]),
                        max_lines=max_ast_lines,
                        file_cache=file_ast_cache,
                    )
                    nsp = dict(sp)
                    nsp["start_line"] = es
                    nsp["end_line"] = ee
                    if ast_sym and not nsp.get("symbol"):
                        nsp["symbol"] = ast_sym
                    nsp["complete"] = is_complete
                    expanded.append(nsp)

                # Merge overlapping/nearby spans in the same file cleanly up to 145 lines
                merged_spans: list[dict[str, Any]] = []
                for sp in expanded:
                    placed = False
                    for prev in merged_spans:
                        if prev["root"] == sp["root"] and prev["path"] == sp["path"]:
                            if sp["start_line"] <= prev["end_line"] + 15 and sp["end_line"] >= prev["start_line"] - 15:
                                ns_m = min(prev["start_line"], sp["start_line"])
                                ne_m = max(prev["end_line"], sp["end_line"])
                                if ne_m - ns_m + 1 <= 145:
                                    prev["start_line"] = ns_m
                                    prev["end_line"] = ne_m
                                    prev["complete"] = bool(prev.get("complete") or sp.get("complete"))
                                    if sp["via"] not in prev["via"]:
                                        prev["via"] = f"{prev['via']}+{sp['via']}"
                                    placed = True
                                    break
                    if not placed:
                        merged_spans.append(dict(sp))

                label = f"Q{qi}: {q_text[:90]}" if len(queries) > 1 else f"Q: {q_text[:90]}"
                sections.append((label, merged_spans[:4], caller_notes + img_notes))

        sections.extend(rg_sections)

        # 5) Render compact, zero-JSON-bloat numbered source lines under strict budget_chars
        out_lines: list[str] = []
        emitted_spans: list[tuple[str, str, int, int]] = []
        total_spans = 0
        used_chars = 0
        n_sec = max(1, len(sections))

        for s_idx, (heading, spans, notes) in enumerate(sections):
            remaining_sections = max(1, n_sec - s_idx)
            sec_budget = max(800, (budget_chars - used_chars) // remaining_sections)
            sec_used = 0
            hdr = f"\n## {heading}"
            out_lines.append(hdr)
            used_chars += len(hdr)

            for note in notes:
                out_lines.append(note)
                used_chars += len(note) + 1
                sec_used += len(note) + 1

            for sp in spans:
                if used_chars >= budget_chars or sec_used >= sec_budget:
                    break
                r_name, rel, s_ln, e_ln = sp["root"], sp["path"], int(sp["start_line"]), int(sp["end_line"])
                # Deduplicate against spans already printed in earlier sections
                dup = next(
                    (
                        (ps, pe)
                        for pr, pp, ps, pe in emitted_spans
                        if pr == r_name and pp == rel and s_ln >= ps - 3 and e_ln <= pe + 3
                    ),
                    None,
                )
                if dup is not None:
                    ref_ln = f"=== {rel}:{s_ln}-{e_ln} [already shown above at L{dup[0]}-{dup[1]}] ==="
                    out_lines.append(ref_ln)
                    used_chars += len(ref_ln) + 1
                    continue

                rs, re_ln, body = self._slice_disk_lines(r_name, rel, s_ln, e_ln)
                if not body:
                    continue
                max_slice = min(budget_chars - used_chars, sec_budget - sec_used) - 96
                if max_slice < 120:
                    break
                if len(body) > max_slice:
                    trimmed = body[:max_slice].rsplit("\n", 1)[0]
                    shown_cnt = trimmed.count("\n") + 1
                    omitted_from = rs + shown_cnt
                    body = trimmed + f"\n... [truncated; lines {omitted_from}-{re_ln} omitted]"
                    is_complete = False
                else:
                    is_complete = bool(sp.get("complete"))
                parts_tag = [p for p in (sp.get("symbol") or "", "complete" if is_complete else "", sp["via"]) if p]
                tag = " | ".join(parts_tag)
                block_hdr = f"=== {rel}:{rs}-{re_ln} [{tag}] ==="
                out_lines.append(block_hdr)
                out_lines.append(body)
                emitted_spans.append((r_name, rel, rs, re_ln))
                total_spans += 1
                delta = len(block_hdr) + len(body) + 2
                used_chars += delta
                sec_used += delta

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        summary = (
            f"# ane-semantic context [{elapsed_ms}ms | scope={resolved_scope} | {total_spans} spans | {used_chars} chars"
            f"{' | mode=readonly-lexical' if readonly_fallback else ''}"
            f"{f' | boot={worker_boot_ms:.0f}ms' if worker_boot_ms > 1 else ''}"
            f"{f' | load={index_load_ms:.0f}ms' if index_load_ms > 1 else ''}]"
        )
        rendered = summary + "\n" + "\n".join(out_lines).lstrip("\n")
        return {
            "_mcp_raw_text": rendered,
            "elapsed_ms": elapsed_ms,
            "spans": total_spans,
            "chars": len(rendered),
            "text": rendered,
        }

    def tool_packet(self, args: dict[str, Any]) -> dict[str, Any]:
        """Zero-LLM RepoPrompt-style context packet: tree + full primary spans + 1-hop codemaps + tests."""
        t0 = time.perf_counter()
        scope = str(args.get("scope", "auto"))
        ns = str(args.get("namespace", "all"))
        if ns not in ("all", "code", "doc", "image"):
            raise ValueError("namespace must be one of 'all', 'code', 'doc', 'image'")
        output_format = str(args.get("format", "text")).strip().lower()
        if output_format not in ("text", "xml"):
            raise ValueError("format must be 'text' or 'xml'")
        budget_chars = max(4_000, min(96_000, int(args.get("budget_chars") or 28_000)))
        max_primary = max(1, min(16, int(args.get("max_primary") or 6)))
        max_deps = max(0, min(24, int(args.get("max_deps") if args.get("max_deps") is not None else 12)))
        include_tree = bool(args.get("include_tree", True))
        include_codemaps = bool(args.get("include_codemaps", True))
        include_tests = bool(args.get("include_tests", True))

        queries: list[str] = []
        if args.get("query"):
            q1 = str(args["query"]).strip()
            if q1:
                queries.append(q1)
        if args.get("queries"):
            for item in args["queries"]:
                qs = str(item).strip()
                if qs:
                    queries.append(qs)
        patterns = [str(p).strip() for p in (args.get("patterns") or []) if str(p).strip()]
        symbols = [str(s).strip() for s in (args.get("symbols") or []) if str(s).strip()]
        reads = list(args.get("reads") or [])

        if not queries and not patterns and not symbols and not reads:
            raise ValueError("Provide at least one of 'query', 'queries', 'patterns', 'symbols', or 'reads'")

        targets = self._select_roots(scope, cwd=args.get("cwd"))
        resolved_scope = targets[0].name if len(targets) == 1 else "all"
        entry_by_name = {e.name: e for e in targets}

        raw_candidates: list[dict[str, Any]] = []
        notes: list[str] = []
        primary_symbols: list[str] = []

        def _add_sym(name: str) -> None:
            s = name.strip()
            if s and s not in primary_symbols:
                primary_symbols.append(s)

        # 1) Explicit read anchors (highest priority)
        if reads:
            default_root = targets[0].name if len(targets) == 1 else None
            for r in reads[:12]:
                entry, _, rel = self._resolve_read_target(str(r.get("path", "")), r.get("root") or default_root)
                s_ln = max(1, int(r.get("start_line", 1)))
                e_ln = max(s_ln, int(r.get("end_line", s_ln + 100)))
                raw_candidates.append(
                    {
                        "root": entry.name,
                        "path": rel,
                        "start_line": s_ln,
                        "end_line": e_ln,
                        "symbol": "",
                        "via": "read",
                        "score": 100.0,
                        "no_ast_snap": True,
                    }
                )

        # 2) Explicit symbol definitions
        for sym_name in symbols[:8]:
            _add_sym(sym_name)
            sres = self.tool_symbols({"name": sym_name, "scope": resolved_scope, "include_references": False, "max_results": 4})
            for d in sres.get("definitions", [])[:2]:
                raw_candidates.append(
                    {
                        "root": d["root"],
                        "path": d["path"],
                        "start_line": int(d["start_line"]),
                        "end_line": min(int(d["end_line"]), int(d["start_line"]) + 80),
                        "symbol": str(d["name"]),
                        "via": "ast",
                        "score": 90.0,
                    }
                )

        # 3) Explicit rg patterns
        for pat in patterns[:8]:
            gres = self.tool_grep({"pattern": pat, "scope": resolved_scope, "max_results": 40, "case_sensitive": False})
            scored_m: list[tuple[float, dict[str, Any]]] = []
            for m in gres.get("matches", []):
                rel = str(m["path"])
                txt = str(m.get("text", ""))
                sc = 1.0
                if DEF_RE.match(txt) or _C_DEF_RE.match(txt):
                    sc += 3.0
                if _is_test_path(rel):
                    sc -= 2.5
                scored_m.append((sc, m))
            scored_m.sort(key=lambda x: (-x[0], x[1]["path"], x[1]["line"]))
            seen_f: set[tuple[str, str]] = set()
            for sc, m in scored_m:
                fkey = (m["root"], m["path"])
                if fkey in seen_f:
                    continue
                seen_f.add(fkey)
                ln = int(m["line"])
                raw_candidates.append(
                    {
                        "root": m["root"],
                        "path": m["path"],
                        "start_line": max(1, ln - 3),
                        "end_line": ln + 35,
                        "symbol": pat if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", pat) else "",
                        "via": "rg",
                        "score": 40.0 + sc,
                    }
                )
                if len(seen_f) >= 2:
                    break

        # 4) Batched ANE + BM25 + rg hybrid retrieval (with Seatbelt readonly-lexical fallback)
        worker_boot_ms = 0.0
        index_load_ms = 0.0
        readonly_fallback = bool(args.get("readonly_hint", False))
        file_ast_cache: dict[tuple[str, str], tuple[list[str], list[tuple[int, int, str, bool]] | None]] = {}

        if queries:
            q_vecs: Any = None
            if readonly_fallback:
                q_vecs = [None] * len(queries)
            else:
                try:
                    embedder = self._ensure_embedder()
                    t_enc = time.perf_counter()
                    q_vecs, enc_meta = embedder.encode(queries, dim=768, task_prefix="task: search result | query: ")
                    enc_wall_ms = (time.perf_counter() - t_enc) * 1000.0
                    pure_enc = float(enc_meta.get("encode_ms", 0.0))
                    if enc_meta.get("client_spawned_worker"):
                        worker_boot_ms = max(0.0, enc_wall_ms - pure_enc)
                except PermissionError:
                    readonly_fallback = True
                    q_vecs = [None] * len(queries)

            engines: list[HybridSemanticEngine] = []
            for entry in targets:
                t_ld = time.perf_counter()
                if readonly_fallback:
                    eng_opt = self._ensure_lexical_engine(entry)
                    if eng_opt is not None:
                        index_load_ms += (time.perf_counter() - t_ld) * 1000.0
                        engines.append(eng_opt)
                    continue
                with self._state_lock:
                    loaded = entry.name in self._engines
                try:
                    eng = self._ensure_engine(entry)
                except RuntimeError:
                    continue
                if not loaded:
                    index_load_ms += (time.perf_counter() - t_ld) * 1000.0
                engines.append(eng)

            per_q_file_cap = 5 if len(queries) == 1 else 3
            for qi, (q_text, q768) in enumerate(zip(queries, q_vecs, strict=True)):
                wants_tests = _query_wants_tests(q_text)
                wants_docs = ns == "doc" or bool(re.search(r"\b(readme|docs?|documentation|markdown|guide|skill)\b", q_text, re.I))
                q_path_toks = _query_path_tokens(q_text)
                rg_spans, _caller_notes = self._rg_probe_for_query(q_text, resolved_scope, wants_tests, q_path_toks)
                for sp in rg_spans:
                    sp = dict(sp)
                    sp["q_idx"] = qi
                    raw_candidates.append(sp)

                hits: list[dict[str, Any]] = []
                for eng in engines:
                    if readonly_fallback or q768 is None:
                        sub = eng.search_lexical(q_text, k=20, namespace=ns)
                    else:
                        sub = eng.search_with_vector(q_text, q768, k=20, namespace=ns)
                    hits.extend(sub["results"])
                hits.sort(key=lambda r: (-float(r["rrf_score"]), -float(r["cos_768"])))

                file_counts: dict[tuple[str, str], int] = {}
                for h in hits:
                    if h["namespace"] == "image":
                        if len(notes) < 2:
                            notes.append(
                                f"  [IMG cos={h['cos_768']}] {h['root']}/{h['path']} ({h.get('width')}x{h.get('height')} {h.get('format')})"
                            )
                        continue
                    rel_h = str(h["path"])
                    if not wants_tests and _is_test_path(rel_h):
                        continue
                    fkey = (h["root"], rel_h)
                    n_cur = file_counts.get(fkey, 0)
                    max_for_file = 3 if (not file_counts or fkey == next(iter(file_counts))) else 1
                    if n_cur >= max_for_file:
                        continue
                    if fkey not in file_counts and len(file_counts) >= per_q_file_cap:
                        continue
                    file_counts[fkey] = n_cur + 1
                    syms = h.get("symbols") or []
                    via_lbl = "bm25" if readonly_fallback else f"ane:{h['cos_768']:.2f}"
                    doc_pen = -3.0 if (h.get("namespace") == "doc" and not wants_docs) else 0.0
                    raw_candidates.append(
                        {
                            "root": h["root"],
                            "path": rel_h,
                            "start_line": int(h["start_line"]),
                            "end_line": int(h["end_line"]),
                            "symbol": syms[0] if syms else "",
                            "via": via_lbl,
                            "q_idx": qi,
                            "score": float(h["rrf_score"]) * 100.0 + 2.0 + doc_pen,
                        }
                    )

                # Unindexed fallback: if no engine and rg_probe returned nothing, grep top distinct query tokens
                if not engines and not rg_spans:
                    toks = [
                        w
                        for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]{3,}", q_text)
                        if w.lower() not in {"with", "from", "that", "this", "into", "when", "where", "what", "which", "have", "does", "make", "code", "file", "repo"}
                    ]
                    toks.sort(key=len, reverse=True)
                    for kw in toks[:3]:
                        gres = self.tool_grep({"pattern": kw, "scope": resolved_scope, "max_results": 20, "case_sensitive": False})
                        for m in gres.get("matches", [])[:2]:
                            ln = int(m["line"])
                            raw_candidates.append(
                                {
                                    "root": m["root"],
                                    "path": m["path"],
                                    "start_line": max(1, ln - 3),
                                    "end_line": ln + 35,
                                    "symbol": "",
                                    "via": "rg-kw",
                                    "score": 15.0,
                                }
                            )

        # 5) AST-expand, merge nearby spans in same file, deduplicate, and pick top `max_primary`
        any_wants_tests = any(_query_wants_tests(q) for q in queries)
        rust_test_line_cache: dict[tuple[str, str], int | None] = {}

        def _is_rust_inline_test_span(sp: dict[str, Any]) -> bool:
            rel_p = str(sp["path"])
            if not rel_p.endswith(".rs"):
                return False
            key = (str(sp["root"]), rel_p)
            if key not in rust_test_line_cache:
                ent = entry_by_name.get(str(sp["root"]))
                ln_found: int | None = None
                if ent is not None:
                    full_p = (ent.resolved_path() / rel_p).resolve()
                    try:
                        for i_ln, txt in enumerate(full_p.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                            if re.match(r"^\s*(?:#\[cfg\(test\)\]|mod\s+tests\b)", txt):
                                ln_found = i_ln
                                break
                    except OSError:
                        ln_found = None
                rust_test_line_cache[key] = ln_found
            test_ln = rust_test_line_cache[key]
            return test_ln is not None and int(sp["start_line"]) >= test_ln

        non_test_cands = [
            sp
            for sp in raw_candidates
            if sp.get("no_ast_snap") or (not _is_test_path(str(sp["path"])) and not _is_rust_inline_test_span(sp))
        ]
        if not any_wants_tests and non_test_cands:
            raw_candidates = non_test_cands

        raw_candidates.sort(key=lambda sp: -float(sp.get("score", 0.0)))
        expanded: list[dict[str, Any]] = []
        for sp in raw_candidates:
            if sp.get("no_ast_snap"):
                nsp = dict(sp)
                nsp["complete"] = True
                expanded.append(nsp)
                continue
            es, ee, ast_sym, is_complete = self._expand_span_ast_complete(
                sp["root"],
                sp["path"],
                int(sp["start_line"]),
                int(sp["end_line"]),
                max_lines=140,
                file_cache=file_ast_cache,
            )
            # Avoid emitting tiny 2-6 line class header stubs when a huge class exceeded max_lines
            if not is_complete and (ee - es + 1) < 12:
                ee = es + 44
            # Keep non-test Rust implementation spans from bleeding into trailing `#[cfg(test)]` blocks
            if not any_wants_tests and str(sp["path"]).endswith(".rs"):
                t_ln = rust_test_line_cache.get((str(sp["root"]), str(sp["path"])))
                if t_ln is not None and es < t_ln <= ee:
                    ee = max(es, t_ln - 1)
            nsp = dict(sp)
            nsp["start_line"] = es
            nsp["end_line"] = ee
            if ast_sym and not nsp.get("symbol"):
                nsp["symbol"] = ast_sym
            nsp["complete"] = is_complete
            expanded.append(nsp)

        merged: list[dict[str, Any]] = []
        for sp in expanded:
            placed = False
            for prev in merged:
                if prev["root"] == sp["root"] and prev["path"] == sp["path"]:
                    if sp["start_line"] <= prev["end_line"] + 18 and sp["end_line"] >= prev["start_line"] - 18:
                        ns_m = min(prev["start_line"], sp["start_line"])
                        ne_m = max(prev["end_line"], sp["end_line"])
                        if ne_m - ns_m + 1 <= 175:
                            prev["start_line"] = ns_m
                            prev["end_line"] = ne_m
                            prev["complete"] = bool(prev.get("complete") or sp.get("complete"))
                            prev["score"] = max(float(prev.get("score", 0.0)), float(sp.get("score", 0.0)))
                            if sp["via"] not in prev["via"]:
                                prev["via"] = f"{prev['via']}+{sp['via']}"
                            if sp.get("symbol") and not prev.get("symbol"):
                                prev["symbol"] = sp["symbol"]
                            placed = True
                            break
            if not placed:
                merged.append(dict(sp))

        # Diversify primary spans across files and queries (round-robin across multi-queries so Q2 isn't starved)
        chosen_spans: list[dict[str, Any]] = []
        per_file_picked: dict[tuple[str, str], int] = {}
        if len(queries) > 1:
            by_q: dict[int, list[dict[str, Any]]] = {}
            for sp in merged:
                by_q.setdefault(int(sp.get("q_idx", -1)), []).append(sp)
            ordered_buckets = [by_q[k] for k in sorted(by_q)]
            idx_round = 0
            while len(chosen_spans) < max_primary:
                progressed = False
                for bucket in ordered_buckets:
                    if idx_round < len(bucket):
                        sp = bucket[idx_round]
                        fkey = (sp["root"], sp["path"])
                        if per_file_picked.get(fkey, 0) < 2:
                            per_file_picked[fkey] = per_file_picked.get(fkey, 0) + 1
                            chosen_spans.append(sp)
                            progressed = True
                            if len(chosen_spans) >= max_primary:
                                break
                if not progressed:
                    break
                idx_round += 1
        else:
            for sp in merged:
                fkey = (sp["root"], sp["path"])
                if per_file_picked.get(fkey, 0) >= 2:
                    continue
                per_file_picked[fkey] = per_file_picked.get(fkey, 0) + 1
                chosen_spans.append(sp)
                if len(chosen_spans) >= max_primary:
                    break

        # Slice disk lines and extract exact symbols from primary spans
        primary_blocks: list[dict[str, Any]] = []
        primary_counts: dict[str, int] = {}
        primary_span_texts: dict[str, str] = {}
        root_votes: dict[str, int] = {}

        for sp in chosen_spans:
            r_name = sp["root"]
            rel = sp["path"]
            rs, re_ln, body = self._slice_disk_lines(r_name, rel, int(sp["start_line"]), int(sp["end_line"]))
            if not body:
                continue
            primary_blocks.append(
                {
                    "root": r_name,
                    "path": rel,
                    "start_line": rs,
                    "end_line": re_ln,
                    "symbol": sp.get("symbol") or "",
                    "via": sp.get("via") or "",
                    "complete": bool(sp.get("complete")),
                    "body": body,
                }
            )
            root_votes[r_name] = root_votes.get(r_name, 0) + 1
            if sp.get("symbol"):
                _add_sym(str(sp["symbol"]))

        # Select dominant root for 1-hop dependency graph + codemap extraction
        dom_root_name = max(root_votes, key=lambda k: root_votes[k]) if root_votes else (targets[0].name if targets else None)
        dom_entry = entry_by_name.get(dom_root_name) if dom_root_name else None
        dom_root_dir = dom_entry.resolved_path() if dom_entry else None

        dom_primary_files: list[str] = []
        for blk in primary_blocks:
            rel = blk["path"]
            if dom_root_name is None or blk["root"] == dom_root_name:
                primary_counts[rel] = primary_counts.get(rel, 0) + 1
                if rel not in dom_primary_files:
                    dom_primary_files.append(rel)
                primary_span_texts[rel] = (primary_span_texts.get(rel, "") + "\n" + blk["body"]).strip()
                # Also extract concrete symbol names declared inside the sliced body
                for ln in blk["body"].splitlines():
                    code_ln = ln.split("|", 1)[1] if "|" in ln else ln
                    m_def = DEF_RE.match(code_ln)
                    if m_def:
                        nm = next((g for g in m_def.groups() if g), "")
                        if nm:
                            _add_sym(nm)
                    else:
                        m_c = _C_DEF_RE.match(code_ln)
                        if m_c:
                            m_nm = re.search(r"\b([A-Za-z_][A-Za-z0-9_]{3,})\s*(?:\(|\{)", code_ln)
                            if m_nm:
                                _add_sym(m_nm.group(1))

        # 6) 1-hop dependency discovery + multi-language codemaps + covering tests
        dep_graph = None
        codemaps = []
        if dom_root_dir is not None and dom_primary_files and (include_codemaps or include_tests):
            dep_graph = discover_1hop_dependencies(
                dom_root_dir,
                dom_primary_files,
                primary_symbols,
                primary_span_texts=primary_span_texts,
                max_deps=max_deps if include_codemaps else 0,
                max_tests=8 if include_tests else 0,
                include_tests=include_tests,
            )
            if include_codemaps:
                ref_idents = extract_referenced_identifiers(primary_span_texts, query_texts=queries)
                for dep in dep_graph.deps:
                    cm = extract_file_codemap(dom_root_dir, dep.rel_path, priority_symbols=ref_idents)
                    if cm is not None and cm.text:
                        codemaps.append((dep, cm))

        return assemble_packet(
            scope=resolved_scope,
            primary_blocks=primary_blocks,
            root_dir=dom_root_dir,
            primary_counts=primary_counts,
            dep_graph=dep_graph,
            codemaps=codemaps,
            budget_chars=budget_chars,
            output_format=output_format,
            include_tree=include_tree,
            include_codemaps=include_codemaps,
            include_tests=include_tests,
            readonly_fallback=readonly_fallback,
            worker_boot_ms=worker_boot_ms,
            index_load_ms=index_load_ms,
            elapsed_ms_start=t0,
            notes=notes,
        )

    def tool_sync(self, args: dict[str, Any]) -> dict[str, Any]:
        scope = str(args.get("scope", "all"))
        compact = bool(args.get("compact", False))
        turbo = bool(args.get("turbo", False))
        targets = self._select_roots(scope)
        embedder = self._ensure_embedder()
        reports: dict[str, Any] = {}
        for entry in targets:
            idx_dir = self._index_dir_for(entry)
            if entry.name in self._engines:
                self._engines.pop(entry.name).close()
            rep = maintain_index(
                entry.resolved_path(),
                idx_dir,
                backend=self.backend,
                artifacts_dir=self.artifacts_dir,
                is_home=entry.is_home,
                include_logs=bool(entry.include_logs),
                gpu_cache_limit_mb=self.gpu_cache_limit_mb,
                vision_cpu_only=(self.compute_policy == "ane_strict" and not turbo),
                turbo=turbo,
                embedder=embedder,
                force_compact=compact,
            )
            self._engines[entry.name] = HybridSemanticEngine(
                idx_dir,
                backend=self.backend,
                artifacts_dir=self.artifacts_dir,
                use_metal=self.use_metal,
                embedder=embedder,
                root_name=entry.name,
            )
            reports[entry.name] = rep
        return {"synced": True, "scope": scope, "roots": reports}

    def tool_roots(self, args: dict[str, Any]) -> dict[str, Any]:
        action = str(args.get("action", "list"))
        if action == "list":
            return {
                "pinned": bool(self._pinned_roots),
                "roots": [
                    {
                        "name": e.name,
                        "path": e.path,
                        "is_home": e.is_home,
                        "include_logs": bool(e.include_logs),
                    }
                    for e in self._active_roots()
                ],
            }
        if self._pinned_roots:
            raise PermissionError("Server was launched with pinned --repo/--root flags; restart without --repo to manage global roots")
        if action == "add":
            include_logs = args.get("include_logs") is True
            if bool(args.get("home", False)):
                entry = add_home_root(name=str(args.get("name") or "home"), include_logs=include_logs)
            else:
                path = str(args.get("path") or "").strip()
                if not path:
                    raise ValueError("path is required for action='add' unless home=true")
                entry = add_root(
                    path,
                    name=args.get("name"),
                    include_logs=include_logs,
                )
            return {
                "added": {
                    "name": entry.name,
                    "path": entry.path,
                    "is_home": entry.is_home,
                    "include_logs": bool(entry.include_logs),
                }
            }
        if action == "remove":
            target = str(args.get("name") or args.get("path") or "").strip()
            if not target:
                raise ValueError("name or path is required for action='remove'")
            removed = remove_root(target)
            if target in self._engines:
                self._engines.pop(target).close()
            return {"removed": removed, "target": target}
        raise ValueError(f"Unsupported action: {action}")

    def resolve_image_path(self, root_name: str, rel_path: str) -> tuple[Path, str]:
        """Resolve an indexed image strictly inside a registered root (extension & traversal checked)."""
        entry = self._select_roots(root_name)[0]
        target, rel = self._safe_resolve_in_root(entry, rel_path)
        if target.suffix.lower() not in IMAGE_EXTS:
            raise PermissionError("Requested path is not an allowed image format")
        if not target.is_file():
            raise FileNotFoundError(f"Image not found: {entry.name}/{rel}")
        return target, rel

    def _read_manifest_summary(self, mpath: Path) -> dict[str, Any] | None:
        """Read manifest summary fields without re-parsing multi-hundred-MB `file_state` on every health poll."""
        try:
            st = mpath.stat()
        except OSError:
            return None
        key = str(mpath)
        sig = (int(st.st_mtime_ns), int(st.st_size))
        cached = self._manifest_summary_cache.get(key)
        if cached is not None and cached[0] == sig:
            return cached[1]

        raw: dict[str, Any] | None = None
        try:
            if st.st_size > 262_144:
                # Header fields (active_chunks, total_chunks, tombstoned_ids, counts, updated_at) precede file_state.
                with mpath.open("rb") as fh:
                    head = fh.read(262_144).decode("utf-8", errors="ignore")
                marker = head.find('"file_state"')
                if marker > 0:
                    prefix = head[:marker].rstrip().rstrip(",") + "\n}"
                    try:
                        raw = json.loads(prefix)
                    except ValueError:
                        raw = None
            if raw is None:
                raw = json.loads(mpath.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raw = None

        summary = (
            {
                "active_chunks": raw.get("active_chunks", raw.get("total_chunks")),
                "total_chunks": raw.get("total_chunks"),
                "tombstones": int(raw.get("tombstone_count", len(raw.get("tombstoned_ids", [])))),
                "delta_rows": int(raw.get("delta_rows", 0)),
                "counts": raw.get("counts"),
                "updated_at": raw.get("updated_at"),
            }
            if isinstance(raw, dict)
            else None
        )
        self._manifest_summary_cache[key] = (sig, summary)
        return summary

    def tool_health(self, _: dict[str, Any]) -> dict[str, Any]:
        roots_info = []
        for entry in self._active_roots():
            idx_dir = self._index_dir_for(entry)
            mpath = idx_dir / "manifest.json"
            manifest = self._read_manifest_summary(mpath) if mpath.is_file() else None
            roots_info.append(
                {
                    "name": entry.name,
                    "path": entry.path,
                    "is_home": entry.is_home,
                    "include_logs": entry.include_logs,
                    "index_ready": mpath.is_file(),
                    "loaded": entry.name in self._engines,
                    "manifest": manifest,
                }
            )

        with self._state_lock:
            ws = self._embedder.status() if (self._embedder is not None and self._embedder.is_warm) else None
            prewarm_state = self._prewarm_state
            now_mono = time.monotonic()
            if self._probe_cache is None or (now_mono - self._probe_cache[0]) > 60.0:
                self._probe_cache = (now_mono, probe_ane_environment(self.artifacts_dir))
            ane_probe_val = self._probe_cache[1]
        cuda_ok = cuda_available()
        cuda_active = bool(self.use_metal and resolve_backend(self.backend) == "torch_gpu" and cuda_ok)
        gpu_mem = mlx_memory_stats() if ane_probe_val["is_apple_silicon"] else torch_gpu_memory_stats()
        return {
            "server": SERVER_NAME,
            "version": SERVER_VERSION,
            "mode": "pinned" if self._pinned_roots else "universal",
            "requested_backend": self.backend,
            "recommended_backend": ane_probe_val["recommended_backend"],
            "compute_policy": self.compute_policy,
            "gpu_cache_limit_mb": self.gpu_cache_limit_mb,
            "gpu_memory_mib": gpu_mem,
            "metal_available": metal_available(),
            "metal_active": bool(self.use_metal and metal_available()),
            "cuda_available": cuda_ok,
            "cuda_active": cuda_active,
            "vision_available": vision_available(),
            "turbo_probe": turbo_probe(self.artifacts_dir),
            "c99_fastpath": using_c99_fastpath,
            "prewarm_state": prewarm_state,
            "ane_probe": ane_probe_val,
            "worker_status": ws,
            "roots": roots_info,
            "last_maintenance": load_last_maintenance_report(),
        }

    def handle_request(self, message: dict[str, Any]) -> dict[str, Any] | None:
        method = message.get("method")
        req_id = message.get("id")
        params = message.get("params") or {}

        if req_id is None:
            return None

        try:
            if method == "initialize":
                client_ver = str(params.get("protocolVersion") or DEFAULT_PROTOCOL_VERSION)
                result: Any = {
                    "protocolVersion": client_ver,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": TOOLS}
            elif method == "resources/list":
                result = {"resources": []}
            elif method == "prompts/list":
                result = {"prompts": []}
            elif method == "tools/call":
                name = params.get("name")
                args = params.get("arguments") or {}
                dispatch = {
                    "semantic_packet": self.tool_packet,
                    "semantic_context": self.tool_context,
                    "semantic_search": self.tool_search,
                    "semantic_grep": self.tool_grep,
                    "semantic_read": self.tool_read,
                    "semantic_symbols": self.tool_symbols,
                    "semantic_sync": self.tool_sync,
                    "semantic_roots": self.tool_roots,
                    "semantic_health": self.tool_health,
                }
                if name not in dispatch:
                    return {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32601, "message": f"Unknown tool: {name}"},
                    }
                try:
                    payload = dispatch[name](args)
                    content: list[dict[str, Any]] = []
                    if isinstance(payload, dict) and "_mcp_raw_text" in payload:
                        content.append({"type": "text", "text": str(payload["_mcp_raw_text"])})
                    else:
                        img_block = payload.pop("_mcp_image", None) if isinstance(payload, dict) else None
                        content.append({"type": "text", "text": json.dumps(payload, separators=(",", ":"))})
                        if isinstance(img_block, dict):
                            content.append(img_block)
                    result = {
                        "content": content,
                        "isError": False,
                    }
                except Exception as exc:
                    result = {
                        "content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}],
                        "isError": True,
                    }
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32603, "message": f"{type(exc).__name__}: {exc}"},
            }

    def close(self) -> None:
        with self._state_lock:
            for eng in self._engines.values():
                eng.close()
            self._engines.clear()
            self._engine_mtimes.clear()
            for eng in self._lexical_engines.values():
                eng.close()
            self._lexical_engines.clear()
            if self._embedder is not None and self._owns_embedder:
                self._embedder.close()
                self._embedder = None


def _read_message(stream: Any) -> tuple[dict[str, Any] | None, bool]:
    while True:
        raw = stream.readline()
        if not raw:
            return None, False
        text = raw.decode("utf-8", errors="replace").strip()
        if not text:
            continue
        if text.lower().startswith("content-length:"):
            length = int(text.split(":", 1)[1].strip())
            while True:
                hdr = stream.readline()
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
            body = stream.read(length)
            return json.loads(body.decode("utf-8")), True
        return json.loads(text), False


def _write_message(stream: Any, payload: dict[str, Any], framed: bool) -> None:
    encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    if framed:
        header = f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii")
        stream.write(header + encoded)
    else:
        stream.write(encoded + b"\n")
    stream.flush()


def serve_stdio(
    repo_root: str | Path | None = None,
    *,
    repo_roots: list[str | Path] | None = None,
    index_dir: str | Path | None = None,
    backend: str = "auto",
    artifacts_dir: str | Path | None = None,
    use_metal: bool = True,
    compute_policy: str = "ane_first",
    gpu_cache_limit_mb: int = 256,
    auto_index: bool = False,
) -> int:
    """Run the universal MCP stdio loop until stdin closes."""
    server = SemanticMCPServer(
        repo_root=repo_root,
        repo_roots=repo_roots,
        index_dir=index_dir,
        backend=backend,
        artifacts_dir=artifacts_dir,
        use_metal=use_metal,
        compute_policy=compute_policy,
        gpu_cache_limit_mb=gpu_cache_limit_mb,
    )
    try:
        if auto_index:
            for entry in server._active_roots():
                server._ensure_engine(entry)
        elif backend != "mock":
            server.start_background_prewarm()
        stdin = sys.stdin.buffer
        stdout = sys.stdout.buffer
        while True:
            msg, framed = _read_message(stdin)
            if msg is None:
                return 0
            reply = server.handle_request(msg)
            if reply is not None:
                _write_message(stdout, reply, framed)
    finally:
        server.close()
