"""Hybrid multimodal search engine: ANE text + lazy MLX vision + Metal char4 INT8 + C99 BM25."""

from __future__ import annotations

import ast
import gzip
import hashlib
import json
import os
import re
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from .ane_worker import AneEmbedderClient
from .bm25 import FastBM25Index
from .coreml_eg2 import resolve_backend
from .meta_store import (
    DELTA_CHUNKS_FILE,
    DELTA_EMB_FILE,
    SQLITE_META_THRESHOLD,
    SqliteMetaStore,
    apply_sqlite_delta,
    fts5_available,
    load_delta_chunk_headers,
    load_delta_vectors,
    migrate_file_state_to_sqlite,
    read_manifest_header,
    write_sqlite_meta,
)
from .metal_gallery import MultiSlotGallery, quantize_matrix_centered
from .roots import (
    HOME_SKIP_TOP_DIRS,
    SKIP_DIRS,
    SKIP_NAME_PATTERNS,
    is_blocked_path,
    is_dataless_stub,
    is_skipped_dir,
    load_ignore_patterns,
    matches_ignore,
)
from .turbo_embed import IndexingCancelled, encode_texts_turbo
from .vision import (
    IMAGE_EXTS,
    MAX_IMAGE_BYTES,
    MIN_IMAGE_BYTES,
    MIN_IMAGE_EDGE,
    encode_images,
    inspect_image_header,
    vision_available,
)

NAMESPACES: tuple[str, ...] = ("code", "doc", "image")
CODE_EXTS = {
    ".rs", ".py", ".mjs", ".cjs", ".js", ".jsx", ".ts", ".tsx", ".swift",
    ".go", ".java", ".c", ".cc", ".h", ".cpp", ".hpp", ".m", ".mm", ".metal",
    ".cu", ".toml", ".sh", ".yaml", ".yml", ".bend", ".hvm", ".kind",
}
DOC_EXTS = {".md", ".txt", ".rst"}
LOG_EXTS = {".jsonl", ".ndjson"}
MAX_LOG_BYTES = 256 * 1024 * 1024  # 256 MiB ceiling for opt-in append-only log files
SMALL_CONFIG_JSONS = {"package.json", "tsconfig.json", "manifest.json"}
DEF_RE = re.compile(
    r"^\s*(?:pub\s+)?(?:async\s+)?(?:fn|struct|enum|trait|impl|def|class|function|export\s+(?:async\s+)?function|func|protocol|actor|object|kernel\s+void)\s+([A-Za-z_][A-Za-z0-9_]*)"
)

__all__ = [
    "CODE_EXTS",
    "DOC_EXTS",
    "IMAGE_EXTS",
    "LOG_EXTS",
    "MAX_LOG_BYTES",
    "NAMESPACES",
    "HybridSemanticEngine",
    "SKIP_DIRS",
    "SKIP_NAME_PATTERNS",
    "build_index",
    "chunk_file",
    "chunk_jsonl_tail",
    "compact_index",
    "default_index_dir",
    "extract_file_symbols",
    "extract_symbols",
    "format_doc_prompt",
    "maintain_index",
    "scan_directory",
    "sync_index_incremental",
    "sync_paths_delta",
]


def default_index_dir(root_path: str | Path) -> Path:
    resolved = Path(root_path).expanduser().resolve()
    digest = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:12]
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", resolved.name).strip("_") or "repo"
    base = Path(os.getenv("ANE_SEMANTIC_CACHE_DIR", str(Path.home() / ".cache" / "ane-semantic"))).expanduser()
    return base / "indexes" / f"{safe_name}-{digest}"


_TEST_DIRS: frozenset[str] = frozenset({"test", "tests", "__tests__", "spec", "specs", "fixtures"})
_TEST_QUERY_TERMS: frozenset[str] = frozenset(
    {"test", "tests", "testing", "pytest", "unittest", "spec", "specs", "fixture", "fixtures", "mock"}
)
_WORD_RE = re.compile(r"[a-z0-9_]+")


_PATH_STOPWORDS: frozenset[str] = frozenset(
    {
        "when", "where", "what", "which", "does", "that", "this", "with", "from", "into",
        "have", "about", "file", "files", "code", "line", "lines", "repo", "function",
        "class", "struct", "method", "exact", "find", "show", "give", "used", "using",
        "only", "than", "then", "also", "been", "being", "their", "there", "these", "those",
    }
)
_PATH_TOKEN_RE = re.compile(r"[a-z0-9]{4,}")


def _query_path_tokens(query: str) -> frozenset[str]:
    return frozenset(t for t in _PATH_TOKEN_RE.findall(query.lower()) if t not in _PATH_STOPWORDS)


def _is_test_path(rel_path: str) -> bool:
    p = Path(rel_path)
    if any(part.lower() in _TEST_DIRS for part in p.parts[:-1]):
        return True
    stem = p.stem.lower()
    return stem.startswith("test_") or stem.endswith(("_test", ".test", ".spec"))


def _query_wants_tests(query: str) -> bool:
    return bool(_TEST_QUERY_TERMS.intersection(_WORD_RE.findall(query.lower())))


def _human_image_preview(rel: str, w: int | None, h: int | None, fmt: str | None, size: int | None) -> str:
    stem = Path(rel).stem.replace("_", " ").replace("-", " ").strip()
    parent = str(Path(rel).parent)
    loc = f"{parent}/ — {stem}" if parent and parent != "." else stem
    sz = f"{(size or 0) / 1024:.1f} KiB" if size else ""
    dims = f"{w or '?'}×{h or '?'} {fmt or 'IMG'}"
    return f"{dims}{(' · ' + sz) if sz else ''} · {loc} (use semantic_read to view image)"


_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")


def extract_symbols(lines: list[str]) -> list[str]:
    syms: list[str] = []
    for ln in lines:
        m = DEF_RE.match(ln)
        if m and m.group(1) not in syms:
            syms.append(m.group(1))
        else:
            hm = _HEADING_RE.match(ln)
            if hm:
                heading = hm.group(2).strip()[:60]
                if heading and heading not in syms:
                    syms.append(heading)
    return syms[:6]


def extract_file_symbols(file_path: Path, lines: list[str] | None = None) -> list[dict[str, Any]]:
    """Extract exact symbol definitions (AST for Python, regex/headings for other languages)."""
    if lines is None:
        try:
            lines = file_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            return []
    if not lines:
        return []

    ext = file_path.suffix.lower()
    out: list[dict[str, Any]] = []
    if ext == ".py":
        try:
            tree = ast.parse("\n".join(lines))
        except SyntaxError:
            tree = None
        if tree is not None:
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    s_ln = min([node.lineno, *(d.lineno for d in node.decorator_list)])
                    e_ln = int(getattr(node, "end_lineno", node.lineno) or node.lineno)
                    sig = lines[node.lineno - 1].strip()[:140]
                    out.append(
                        {
                            "name": node.name,
                            "kind": "async_function" if isinstance(node, ast.AsyncFunctionDef) else "function",
                            "start_line": s_ln,
                            "end_line": e_ln,
                            "signature": sig,
                        }
                    )
                elif isinstance(node, ast.ClassDef):
                    s_ln = min([node.lineno, *(d.lineno for d in node.decorator_list)])
                    e_ln = int(getattr(node, "end_lineno", node.lineno) or node.lineno)
                    sig = lines[node.lineno - 1].strip()[:140]
                    out.append(
                        {
                            "name": node.name,
                            "kind": "class",
                            "start_line": s_ln,
                            "end_line": e_ln,
                            "signature": sig,
                        }
                    )
                    for child in node.body:
                        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            ms_ln = min([child.lineno, *(d.lineno for d in child.decorator_list)])
                            me_ln = int(getattr(child, "end_lineno", child.lineno) or child.lineno)
                            msig = lines[child.lineno - 1].strip()[:140]
                            out.append(
                                {
                                    "name": f"{node.name}.{child.name}",
                                    "kind": "method",
                                    "start_line": ms_ln,
                                    "end_line": me_ln,
                                    "signature": msig,
                                }
                            )
            return out

    # Non-Python code or Markdown docs fallback
    starts: list[tuple[int, str, str, str]] = []
    for idx, ln in enumerate(lines, 1):
        if ext in DOC_EXTS:
            hm = _HEADING_RE.match(ln)
            if hm:
                starts.append((idx, hm.group(2).strip()[:70], "heading", ln.strip()[:140]))
        else:
            m = DEF_RE.match(ln)
            if m:
                starts.append((idx, m.group(1), "symbol", ln.strip()[:140]))
    for i, (s_ln, name, kind, sig) in enumerate(starts):
        e_ln = (starts[i + 1][0] - 1) if i + 1 < len(starts) else len(lines)
        out.append({"name": name, "kind": kind, "start_line": s_ln, "end_line": max(s_ln, e_ln), "signature": sig})
    return out


def _make_preview(seg: list[str], *, max_chars: int = 480, max_lines: int = 12) -> str:
    trimmed = list(seg)
    while trimmed and not trimmed[0].strip():
        trimmed.pop(0)
    while trimmed and not trimmed[-1].strip():
        trimmed.pop()
    text = "\n".join(trimmed[:max_lines])
    if len(text) > max_chars:
        text = text[: max_chars - 1].rstrip() + "…"
    return text


def _split_span(
    start_1: int,
    end_1: int,
    syms: list[str],
    window_lines: int,
    stride_lines: int,
) -> list[tuple[int, int, list[str]]]:
    if end_1 < start_1:
        return []
    if (end_1 - start_1 + 1) <= window_lines:
        return [(start_1, end_1, syms)]
    out: list[tuple[int, int, list[str]]] = []
    pos = start_1
    while pos <= end_1:
        hi = min(end_1, pos + window_lines - 1)
        out.append((pos, hi, syms))
        if hi >= end_1:
            break
        pos += stride_lines
    return out


def _symbol_aware_spans(
    file_path: Path,
    lines: list[str],
    ns: str,
    *,
    window_lines: int = 50,
    stride_lines: int = 38,
) -> list[tuple[int, int, list[str]]]:
    """Compute clean symbol-aligned (start_line_1, end_line_1, symbols) spans."""
    n = len(lines)
    if n == 0:
        return []

    ext = file_path.suffix.lower()
    if ext == ".py":
        try:
            tree = ast.parse("\n".join(lines))
        except SyntaxError:
            tree = None
        if tree is not None:
            raw_blocks: list[tuple[int, int, list[str]]] = []
            cursor = 1
            for node in tree.body:
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                s_ln = min([node.lineno, *(d.lineno for d in node.decorator_list)])
                e_ln = int(getattr(node, "end_lineno", node.lineno) or node.lineno)
                if s_ln > cursor:
                    raw_blocks.append((cursor, s_ln - 1, []))
                if isinstance(node, ast.ClassDef) and (e_ln - s_ln + 1) > window_lines:
                    methods = [c for c in node.body if isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef))]
                    if methods:
                        first_m = min([methods[0].lineno, *(d.lineno for d in methods[0].decorator_list)])
                        if first_m > s_ln:
                            raw_blocks.append((s_ln, first_m - 1, [node.name]))
                        m_cur = first_m
                        for m_node in methods:
                            ms = min([m_node.lineno, *(d.lineno for d in m_node.decorator_list)])
                            me = int(getattr(m_node, "end_lineno", m_node.lineno) or m_node.lineno)
                            if ms > m_cur:
                                raw_blocks.append((m_cur, ms - 1, [node.name]))
                            raw_blocks.append((ms, me, [f"{node.name}.{m_node.name}"]))
                            m_cur = me + 1
                        if m_cur <= e_ln:
                            raw_blocks.append((m_cur, e_ln, [node.name]))
                    else:
                        raw_blocks.append((s_ln, e_ln, [node.name]))
                else:
                    syms = [node.name]
                    if isinstance(node, ast.ClassDef):
                        for c in node.body:
                            if isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef)) and len(syms) < 6:
                                syms.append(f"{node.name}.{c.name}")
                    raw_blocks.append((s_ln, e_ln, syms))
                cursor = max(cursor, e_ln + 1)
            if cursor <= n:
                raw_blocks.append((cursor, n, []))
            if raw_blocks:
                spans: list[tuple[int, int, list[str]]] = []
                for s_ln, e_ln, syms in raw_blocks:
                    spans.extend(_split_span(s_ln, e_ln, syms, window_lines, stride_lines))
                return spans

    # Non-Python code / Markdown docs: snap to symbol or heading starts
    file_syms = extract_file_symbols(file_path, lines)
    if file_syms:
        blocks: list[tuple[int, int, list[str]]] = []
        if file_syms[0]["start_line"] > 1:
            blocks.append((1, file_syms[0]["start_line"] - 1, []))
        for sym in file_syms:
            blocks.append((int(sym["start_line"]), int(sym["end_line"]), [str(sym["name"])]))
        # Merge adjacent tiny sections cleanly up to window_lines
        merged: list[tuple[int, int, list[str]]] = []
        for s_ln, e_ln, syms in blocks:
            if merged and (e_ln - merged[-1][0] + 1) <= window_lines and (merged[-1][1] - merged[-1][0] + 1) < 12:
                prev_s, _, prev_syms = merged[-1]
                comb = list(dict.fromkeys([*prev_syms, *syms]))[:6]
                merged[-1] = (prev_s, e_ln, comb)
            else:
                merged.append((s_ln, e_ln, syms))
        spans = []
        for s_ln, e_ln, syms in merged:
            spans.extend(_split_span(s_ln, e_ln, syms, window_lines, stride_lines))
        return spans

    return _split_span(1, n, [], window_lines, stride_lines)


def _file_head_sha256(file_path: Path, n_bytes: int = 4096) -> str:
    try:
        with file_path.open("rb") as fh:
            head = fh.read(n_bytes)
        return hashlib.sha256(head).hexdigest()
    except OSError:
        return ""


def _flatten_json_text(val: Any, *, max_chars: int = 12_000) -> str:
    if val is None:
        return ""
    if isinstance(val, str):
        return val
    if isinstance(val, list):
        parts: list[str] = []
        total = 0
        for item in val:
            if isinstance(item, str):
                s = item
            elif isinstance(item, dict):
                inner = item.get("text") or item.get("content") or item.get("message") or item.get("summary")
                s = _flatten_json_text(inner, max_chars=max_chars - total) if inner is not None else ""
            else:
                s = ""
            s = s.strip()
            if s:
                parts.append(s)
                total += len(s)
                if total >= max_chars:
                    break
        return "\n".join(parts)
    if isinstance(val, dict):
        for key in ("text", "content", "message", "summary", "body"):
            if key in val:
                s = _flatten_json_text(val[key], max_chars=max_chars)
                if s.strip():
                    return s
        return json.dumps(val, ensure_ascii=False, separators=(",", ":"))[:max_chars]
    return str(val)


def _extract_jsonl_record_text(raw_line: str) -> tuple[str, list[str]]:
    """Extract clean searchable text + compact metadata tags from a JSONL/NDJSON chat or event record."""
    stripped = raw_line.strip()
    if not stripped:
        return "", []
    try:
        obj = json.loads(stripped)
    except ValueError:
        return stripped, ["jsonl"]

    if not isinstance(obj, dict):
        return _flatten_json_text(obj).strip(), ["jsonl"]

    role = ""
    for k in ("role", "sender", "author", "type", "source"):
        v = obj.get(k)
        if isinstance(v, str) and v.strip():
            role = v.strip()[:32]
            break

    ts = ""
    for k in ("timestamp", "created_at", "ts", "time", "date"):
        v = obj.get(k)
        if isinstance(v, (str, int, float)) and str(v).strip():
            ts = str(v).strip()[:19]
            break

    title = ""
    for k in ("title", "topic", "channel", "name", "node"):
        v = obj.get(k)
        if isinstance(v, str) and v.strip():
            title = v.strip()[:60]
            break

    body = ""
    for k in ("content", "text", "message", "summary", "body", "prompt", "output"):
        if k in obj and obj[k] is not None:
            candidate = _flatten_json_text(obj[k]).strip()
            if candidate:
                body = candidate
                break

    if not body:
        skip_k = {"id", "uuid", "step_index", "status", "timestamp", "created_at", "ts", "time", "date"}
        compact = {k: v for k, v in obj.items() if k not in skip_k and v not in (None, "", [], {})}
        body = json.dumps(compact, ensure_ascii=False, separators=(",", ":")) if compact else ""

    if not body:
        return "", []

    header_parts = [p for p in (role, ts, title) if p]
    formatted = f"[{' | '.join(header_parts)}] {body}" if header_parts else body

    syms: list[str] = ["jsonl"]
    if role:
        syms.append(role)
    if len(ts) >= 10 and ts[4:5] == "-" and ts[7:8] == "-":
        syms.append(ts[:10])
    if title and title not in syms:
        syms.append(title[:40])
    return formatted, syms[:4]


def chunk_jsonl_tail(
    root: Path,
    file_path: Path,
    *,
    byte_offset: int = 0,
    line_offset: int = 0,
    ignore_patterns: list[str] | None = None,
    max_log_bytes: int = MAX_LOG_BYTES,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """O(|appended|) byte-offset tail chunker for append-only `.jsonl` / `.ndjson` logs.

    Seeks directly to `byte_offset`, parses only newly appended complete lines (leaving any
    mid-write partial JSON line without a trailing newline for the next flush), and emits
    line-accurate `namespace="doc"` chunks plus the updated tail cursor state.
    """
    try:
        rel = str(file_path.relative_to(root))
    except ValueError:
        return [], None
    if is_blocked_path(rel) or matches_ignore(rel, ignore_patterns or []):
        return [], None
    if file_path.suffix.lower() not in LOG_EXTS:
        return [], None
    try:
        st = file_path.stat()
    except OSError:
        return [], None
    if is_dataless_stub(st) or st.st_size == 0 or st.st_size > max_log_bytes:
        return [], None

    start_off = max(0, int(byte_offset))
    cur_line = max(0, int(line_offset))
    if start_off >= st.st_size:
        return [], {
            "inode": int(st.st_ino),
            "byte_offset": start_off,
            "line_count": cur_line,
            "head_sha256": _file_head_sha256(file_path, min(start_off, 4096)),
        }

    try:
        with file_path.open("rb") as fh:
            prev_byte = b""
            if start_off > 0:
                fh.seek(start_off - 1)
                prev_byte = fh.read(1)
            else:
                fh.seek(0)
            raw_tail = fh.read()
    except OSError:
        return [], None

    # If the previous flush ended cleanly with valid JSON but no trailing newline, consume the
    # terminating newline on the next append without double-counting an extra line.
    if prev_byte and prev_byte not in (b"\n", b"\r"):
        if raw_tail.startswith(b"\r\n"):
            start_off += 2
            raw_tail = raw_tail[2:]
        elif raw_tail.startswith((b"\n", b"\r")):
            start_off += 1
            raw_tail = raw_tail[1:]

    if not raw_tail:
        return [], {
            "inode": int(st.st_ino),
            "byte_offset": start_off,
            "line_count": cur_line,
            "head_sha256": _file_head_sha256(file_path, min(start_off, 4096)),
        }

    raw_lines = raw_tail.splitlines(keepends=True)
    # Guard against active writers mid-flush: if final segment lacks '\n' and is invalid JSON, defer it.
    if raw_lines and not raw_lines[-1].endswith((b"\n", b"\r")):
        tail_str = raw_lines[-1].decode("utf-8", errors="ignore").strip()
        if tail_str:
            try:
                json.loads(tail_str)
            except ValueError:
                raw_lines.pop()

    consumed_bytes = sum(len(b) for b in raw_lines)
    new_offset = start_off + consumed_bytes
    new_line_count = cur_line + len(raw_lines)

    out: list[dict[str, Any]] = []
    # Buffer consecutive short chat turns (<160 chars) into compact multi-turn chunks while keeping line spans exact
    buf_texts: list[str] = []
    buf_syms: list[str] = []
    buf_start = 0
    buf_end = 0
    buf_chars = 0

    def _flush_short_buf() -> None:
        nonlocal buf_texts, buf_syms, buf_start, buf_end, buf_chars
        if not buf_texts:
            return
        body = "\n".join(buf_texts).strip()
        if len(body) >= 20:
            out.append(
                {
                    "namespace": "doc",
                    "path": rel,
                    "start_line": buf_start,
                    "end_line": buf_end,
                    "mtime_ns": int(st.st_mtime_ns),
                    "size": int(st.st_size),
                    "symbols": list(dict.fromkeys(buf_syms))[:6] or ["jsonl"],
                    "preview": _make_preview(body.splitlines()),
                    "text": body[:2400],
                }
            )
        buf_texts = []
        buf_syms = []
        buf_start = 0
        buf_end = 0
        buf_chars = 0

    for idx_rel, raw_b in enumerate(raw_lines, 1):
        line_no = cur_line + idx_rel
        decoded = raw_b.decode("utf-8", errors="ignore")
        rec_text, rec_syms = _extract_jsonl_record_text(decoded)
        if not rec_text or len(rec_text) < 20:
            continue
        if len(rec_text) < 160:
            if not buf_texts:
                buf_start = line_no
            buf_texts.append(rec_text)
            buf_syms.extend(rec_syms)
            buf_end = line_no
            buf_chars += len(rec_text) + 1
            if len(buf_texts) >= 4 or buf_chars >= 1200:
                _flush_short_buf()
            continue

        _flush_short_buf()
        # Slice long messages cleanly into 2400-char windows on the exact same line span
        pos = 0
        while pos < len(rec_text):
            piece = rec_text[pos : pos + 2400].strip()
            if len(piece) >= 20:
                out.append(
                    {
                        "namespace": "doc",
                        "path": rel,
                        "start_line": line_no,
                        "end_line": line_no,
                        "mtime_ns": int(st.st_mtime_ns),
                        "size": int(st.st_size),
                        "symbols": rec_syms or ["jsonl"],
                        "preview": _make_preview(piece.splitlines()),
                        "text": piece,
                    }
                )
            pos += 2400

    _flush_short_buf()
    tail_state = {
        "inode": int(st.st_ino),
        "byte_offset": new_offset,
        "line_count": new_line_count,
        "head_sha256": _file_head_sha256(file_path, min(new_offset, 4096)),
    }
    return out, tail_state


def _eligible_file_stat(
    root: Path,
    file_path: Path,
    ignore_patterns: list[str],
    *,
    include_images: bool = True,
    max_image_bytes: int = MAX_IMAGE_BYTES,
    include_logs: bool = False,
    max_log_bytes: int = MAX_LOG_BYTES,
) -> tuple[str, os.stat_result, str] | None:
    rel = str(file_path.relative_to(root))
    if is_blocked_path(rel) or matches_ignore(rel, ignore_patterns):
        return None
    ext = file_path.suffix.lower()
    is_cfg = ext == ".json" and file_path.name.lower() in SMALL_CONFIG_JSONS
    is_img = include_images and max_image_bytes > 0 and ext in IMAGE_EXTS
    is_log = include_logs and ext in LOG_EXTS
    if ext not in CODE_EXTS and ext not in DOC_EXTS and not is_cfg and not is_img and not is_log:
        return None
    try:
        st = file_path.stat()
    except OSError:
        return None
    if is_dataless_stub(st):
        return None
    if is_img:
        if st.st_size < MIN_IMAGE_BYTES or st.st_size > max_image_bytes:
            return None
        return rel, st, "image"
    if is_log:
        if st.st_size == 0 or st.st_size > max_log_bytes:
            return None
        return rel, st, "doc"
    if st.st_size == 0 or st.st_size > (32_000 if is_cfg else 256_000):
        return None
    ns = "doc" if ext in DOC_EXTS else "code"
    return rel, st, ns


def chunk_file(
    root: Path,
    file_path: Path,
    window_lines: int = 40,
    stride_lines: int = 32,
    *,
    ignore_patterns: list[str] | None = None,
    include_images: bool = True,
    max_image_bytes: int = MAX_IMAGE_BYTES,
    include_logs: bool = False,
    max_log_bytes: int = MAX_LOG_BYTES,
) -> list[dict[str, Any]]:
    meta = _eligible_file_stat(
        root,
        file_path,
        ignore_patterns or [],
        include_images=include_images,
        max_image_bytes=max_image_bytes,
        include_logs=include_logs,
        max_log_bytes=max_log_bytes,
    )
    if meta is None:
        return []
    rel, st, ns = meta

    if include_logs and file_path.suffix.lower() in LOG_EXTS:
        log_chunks, _ = chunk_jsonl_tail(
            root,
            file_path,
            byte_offset=0,
            line_offset=0,
            ignore_patterns=ignore_patterns,
            max_log_bytes=max_log_bytes,
        )
        return log_chunks

    if ns == "image":
        hdr = inspect_image_header(file_path)
        if hdr is None:
            return []
        w, h, fmt = hdr
        if min(w, h) < MIN_IMAGE_EDGE:
            return []
        name_tokens = rel.replace("/", " ").replace("_", " ").replace("-", " ")
        return [
            {
                "namespace": "image",
                "path": rel,
                "start_line": 1,
                "end_line": 1,
                "mtime_ns": int(st.st_mtime_ns),
                "size": int(st.st_size),
                "width": w,
                "height": h,
                "format": fmt,
                "symbols": [f"{w}×{h} {fmt}"],
                "preview": _human_image_preview(rel, w, h, fmt, int(st.st_size)),
                "text": name_tokens,
            }
        ]

    try:
        lines = file_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return []

    out: list[dict[str, Any]] = []
    spans = _symbol_aware_spans(file_path, lines, ns, window_lines=max(window_lines, 50), stride_lines=max(stride_lines, 38))
    for s_ln, e_ln, owned_syms in spans:
        seg = lines[s_ln - 1 : e_ln]
        body = "\n".join(seg).strip()
        if len(body) >= 30:
            syms = owned_syms or extract_symbols(seg)
            out.append(
                {
                    "namespace": ns,
                    "path": rel,
                    "start_line": s_ln,
                    "end_line": e_ln,
                    "mtime_ns": int(st.st_mtime_ns),
                    "size": int(st.st_size),
                    "symbols": syms,
                    "preview": _make_preview(seg),
                    "text": body[:2400],
                }
            )
    return out


def _iter_indexable_files(
    root: str | Path,
    *,
    max_files: int = 0,
    is_home: bool | None = None,
    include_images: bool = True,
    max_image_bytes: int = MAX_IMAGE_BYTES,
    include_logs: bool = False,
    max_log_bytes: int = MAX_LOG_BYTES,
) -> list[tuple[Path, str, os.stat_result, str]]:
    root_path = Path(root).expanduser().resolve()
    home_mode = bool(is_home) if is_home is not None else (root_path == Path.home().resolve())
    ignore_patterns = load_ignore_patterns(root_path)
    results: list[tuple[Path, str, os.stat_result, str]] = []

    for dirpath, dirnames, filenames in os.walk(root_path):
        cur = Path(dirpath)
        at_root = cur == root_path
        kept_dirs: list[str] = []
        for d in sorted(dirnames):
            if is_skipped_dir(d):
                continue
            if home_mode and at_root and d in HOME_SKIP_TOP_DIRS:
                continue
            rel_dir = str((cur / d).relative_to(root_path))
            if is_blocked_path(rel_dir) or matches_ignore(rel_dir, ignore_patterns):
                continue
            kept_dirs.append(d)
        dirnames[:] = kept_dirs

        for fn in sorted(filenames):
            fp = cur / fn
            if fp.is_symlink():
                continue
            eligible = _eligible_file_stat(
                root_path,
                fp,
                ignore_patterns,
                include_images=include_images,
                max_image_bytes=max_image_bytes,
                include_logs=include_logs,
                max_log_bytes=max_log_bytes,
            )
            if eligible is None:
                continue
            rel, st, ns = eligible
            results.append((fp, rel, st, ns))
            if max_files and len(results) >= max_files:
                return results
    return results


def scan_directory(
    root: str | Path,
    max_files: int = 0,
    *,
    is_home: bool | None = None,
    include_images: bool = True,
    include_logs: bool = False,
) -> list[dict[str, Any]]:
    root_path = Path(root).expanduser().resolve()
    ignore_patterns = load_ignore_patterns(root_path)
    chunks: list[dict[str, Any]] = []
    for fp, _, _, _ in _iter_indexable_files(
        root_path,
        max_files=max_files,
        is_home=is_home,
        include_images=include_images,
        include_logs=include_logs,
    ):
        chunks.extend(
            chunk_file(
                root_path,
                fp,
                ignore_patterns=ignore_patterns,
                include_images=include_images,
                include_logs=include_logs,
            )
        )
    return chunks


def format_doc_prompt(chunk: dict[str, Any]) -> str:
    syms = chunk.get("symbols") or []
    sym_str = (" | symbols: " + ", ".join(syms)) if syms else ""
    return f"title: {chunk['path']}:{chunk['start_line']}-{chunk['end_line']}{sym_str} | text: {chunk['text'][:2400]}"


def _encode_mixed_chunks(
    source_dir: Path,
    chunks: list[dict[str, Any]],
    *,
    backend: str,
    artifacts_dir: str | Path | None,
    batch_size: int,
    embedder: AneEmbedderClient | None,
    gpu_cache_limit_mb: int = 256,
    vision_cpu_only: bool = False,
    turbo: bool = False,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    on_text_ready: Callable[[np.ndarray, str, str], None] | None = None,
) -> tuple[np.ndarray, str, str, set[int]]:
    """Encode code/doc chunks (isolated ANE by default, or opt-in Full-Silicon Turbo) and images via lazy MLX vision.

    Returns `(embeddings_768, canonical_backend, index_accelerator, skipped_chunk_indices)`.
    """
    if not chunks:
        return np.zeros((0, 768), dtype=np.float32), backend, backend, set()

    # Use float16 buffer directly on large corpora (>=50k chunks) so 4M-chunk builds use ~4x less peak RAM.
    out_dtype = np.float16 if len(chunks) >= 50_000 else np.float32
    out = np.zeros((len(chunks), 768), dtype=out_dtype)
    text_indices = [i for i, c in enumerate(chunks) if c["namespace"] != "image"]
    img_indices = [i for i, c in enumerate(chunks) if c["namespace"] == "image"]
    backend_used = "mock_deterministic" if backend == "mock" else backend
    accelerator_used = backend_used
    skipped_chunk_indices: set[int] = set()

    if text_indices:
        prompts = [format_doc_prompt(chunks[i]) for i in text_indices]
        total_text = len(prompts)
        t_text0 = time.perf_counter()
        turbo_res: tuple[str, dict[str, Any]] | None = None

        if turbo and backend != "mock":
            if progress_cb is not None:
                progress_cb(
                    {
                        "phase": "embedding",
                        "done": 0,
                        "total": total_text,
                        "images_total": len(img_indices),
                        "turbo": True,
                        "accelerator": "turbo_init",
                        "chunks_per_s": 0.0,
                    }
                )
            turbo_res = encode_texts_turbo(
                prompts,
                out=out,
                out_indices=text_indices,
                artifacts_dir=artifacts_dir,
                gpu_cache_limit_mb=max(1024, int(gpu_cache_limit_mb)),
                progress_cb=(
                    (
                        lambda done, total, cps, eng: progress_cb(
                            {
                                "phase": "embedding",
                                "done": done,
                                "total": total,
                                "images_total": len(img_indices),
                                "turbo": True,
                                "accelerator": eng,
                                "chunks_per_s": round(float(cps), 1),
                            }
                        )
                    )
                    if progress_cb is not None
                    else None
                ),
                cancel_check=cancel_check,
            )

        if turbo_res is not None:
            accelerator_used = turbo_res[0]
            # Vector space matches EmbeddingGemma-2 (>=0.999 across Core ML / CPU / GPU), so keep canonical backend compatible.
            backend_used = "torch_gpu" if accelerator_used == "torch_gpu_turbo" else "coreml_ane"
        else:
            if progress_cb is not None:
                progress_cb(
                    {
                        "phase": "embedding",
                        "done": 0,
                        "total": total_text,
                        "images_total": len(img_indices),
                        "turbo": False,
                        "accelerator": resolve_backend(backend) if backend != "mock" else "mock_deterministic",
                        "chunks_per_s": 0.0,
                    }
                )

            def _run(client: AneEmbedderClient) -> None:
                nonlocal backend_used, accelerator_used
                for start in range(0, total_text, batch_size):
                    if cancel_check is not None and cancel_check():
                        raise IndexingCancelled("Indexing cancelled by user")
                    batch_slice = prompts[start : start + batch_size]
                    batch_vecs, meta = client.encode(batch_slice, dim=768)
                    casted = batch_vecs.astype(out.dtype, copy=False)
                    for r, dst in enumerate(text_indices[start : start + len(batch_slice)]):
                        out[dst] = casted[r]
                    backend_used = str(meta.get("backend", backend_used))
                    accelerator_used = backend_used
                    if progress_cb is not None:
                        done = min(start + len(batch_slice), total_text)
                        el = max(1e-6, time.perf_counter() - t_text0)
                        progress_cb(
                            {
                                "phase": "embedding",
                                "done": done,
                                "total": total_text,
                                "images_total": len(img_indices),
                                "turbo": False,
                                "accelerator": accelerator_used,
                                "chunks_per_s": round(done / el, 1),
                            }
                        )

            if embedder is not None:
                _run(embedder)
            else:
                with AneEmbedderClient(backend=backend, artifacts_dir=artifacts_dir) as client:
                    _run(client)

        if on_text_ready is not None:
            on_text_ready(out, backend_used, accelerator_used)

    if img_indices:
        use_turbo_vision = bool(turbo and not vision_cpu_only and backend != "mock")
        vis_bs = 16 if use_turbo_vision else 4
        vis_cap = max(1024, int(gpu_cache_limit_mb)) if use_turbo_vision else int(gpu_cache_limit_mb)
        vis_acc = "mlx_eg2_vision_turbo" if use_turbo_vision else ("mlx_eg2_vision_cpu" if vision_cpu_only else "mlx_eg2_vision")
        if progress_cb is not None:
            progress_cb(
                {
                    "phase": "vision",
                    "done": 0,
                    "total": len(img_indices),
                    "text_done": len(text_indices),
                    "images_total": len(img_indices),
                    "turbo": use_turbo_vision,
                    "accelerator": vis_acc,
                    "chunks_per_s": 0.0,
                }
            )
        img_paths = [source_dir / chunks[i]["path"] for i in img_indices]
        img_rels = [chunks[i]["path"] for i in img_indices]
        skipped_img_pos: list[int] = []
        img_mat, _ = encode_images(
            img_paths,
            img_rels,
            backend=backend,
            batch_size=vis_bs,
            gpu_cache_limit_mb=vis_cap,
            cpu_only=vision_cpu_only,
            progress_cb=(
                (
                    lambda done, total, cps: progress_cb(
                        {
                            "phase": "vision",
                            "done": done,
                            "total": total,
                            "text_done": len(text_indices),
                            "images_total": total,
                            "turbo": use_turbo_vision,
                            "accelerator": vis_acc,
                            "chunks_per_s": round(float(cps), 1),
                        }
                    )
                )
                if progress_cb is not None
                else None
            ),
            cancel_check=cancel_check,
            skipped_out=skipped_img_pos,
        )
        skipped_pos_set = set(skipped_img_pos)
        casted_img = img_mat.astype(out.dtype, copy=False)
        for pos, idx in enumerate(img_indices):
            if pos in skipped_pos_set:
                skipped_chunk_indices.add(idx)
            else:
                out[idx] = casted_img[pos]
        if progress_cb is not None:
            progress_cb(
                {
                    "phase": "vision",
                    "done": len(img_indices),
                    "total": len(img_indices),
                    "text_done": len(text_indices),
                    "images_total": len(img_indices),
                    "turbo": use_turbo_vision,
                    "accelerator": vis_acc,
                }
            )

    return out, backend_used, accelerator_used, skipped_chunk_indices


def _write_index_atomic(
    out: Path,
    *,
    source_dir: Path,
    chunks: list[dict[str, Any]],
    emb768: np.ndarray,
    backend_used: str,
    tombstoned_ids: set[int],
    encode_s: float,
    total_s: float,
    is_home: bool,
    extra_file_state: dict[str, dict[str, Any]] | None = None,
    index_accelerator: str | None = None,
    fsevent_id: int = 0,
    include_logs: bool = False,
    log_tail_state: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    file_state: dict[str, dict[str, Any]] = {}
    if extra_file_state:
        for rel, meta in extra_file_state.items():
            file_state[rel] = {
                "mtime_ns": int(meta.get("mtime_ns", 0)),
                "size": int(meta.get("size", 0)),
                "chunk_ids": [],
            }
    for c in chunks:
        cid = int(c["id"])
        if cid in tombstoned_ids:
            continue
        rel = c["path"]
        entry = file_state.get(rel)
        if entry is None:
            file_state[rel] = {
                "mtime_ns": int(c.get("mtime_ns", 0)),
                "size": int(c.get("size", 0)),
                "chunk_ids": [cid],
            }
        else:
            entry["mtime_ns"] = int(c.get("mtime_ns", entry["mtime_ns"]))
            entry["size"] = int(c.get("size", entry["size"]))
            entry["chunk_ids"].append(cid)

    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)
        np.save(stage / "embeddings_768_f16.npy", emb768.astype(np.float16))
        with gzip.open(stage / "meta.jsonl.gz", "wt", encoding="utf-8") as fh:
            for c in chunks:
                fh.write(json.dumps(c) + "\n")

        sq_thresh = int(os.getenv("ANE_SEMANTIC_SQLITE_THRESHOLD", str(SQLITE_META_THRESHOLD)))
        use_sqlite = (
            len(chunks) >= sq_thresh or (out / "meta.sqlite").is_file() or bool(include_logs)
        ) and fts5_available()
        if use_sqlite:
            write_sqlite_meta(
                stage / "meta.sqlite",
                chunks,
                tombstoned_ids=tombstoned_ids,
                file_state=file_state,
                log_tail_state=log_tail_state,
                index_meta={
                    "base_rows": len(chunks),
                    "delta_rows": 0,
                    "next_id": len(chunks),
                    "fsevent_id": int(fsevent_id),
                },
            )

        counts: dict[str, int] = {}
        for ns in NAMESPACES:
            ids = [int(c["id"]) for c in chunks if c["namespace"] == ns and int(c["id"]) not in tombstoned_ids]
            counts[ns] = len(ids)
            mat256 = emb768[ids, :256].astype(np.float32) if ids else np.zeros((0, 256), dtype=np.float32)
            qi8, scales, mean256 = quantize_matrix_centered(mat256)
            np.save(stage / f"{ns}_256_i8.npy", qi8)
            np.save(stage / f"{ns}_256_scales.npy", scales)
            np.save(stage / f"{ns}_256_mean.npy", mean256)
            np.save(stage / f"{ns}_ids.npy", np.asarray(ids, dtype=np.int32))

        manifest: dict[str, Any] = {
            "version": 3,
            "source_dir": str(source_dir),
            "is_home": is_home,
            "include_logs": bool(include_logs),
            "base_rows": len(chunks),
            "delta_rows": 0,
            "total_chunks": len(chunks),
            "active_chunks": sum(counts.values()),
            "tombstone_count": len(tombstoned_ids),
            "tombstoned_ids": [] if use_sqlite else sorted(tombstoned_ids),
            "counts": counts,
            "backend": backend_used,
            "index_accelerator": index_accelerator or backend_used,
            "encode_s": round(encode_s, 3),
            "total_s": round(total_s, 3),
            "updated_at": int(time.time()),
            "fsevent_id": int(fsevent_id),
        }
        if use_sqlite:
            manifest["file_state_in_sqlite"] = True
        else:
            manifest["file_state"] = file_state
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        for item in stage.iterdir():
            dest = out / item.name
            os.replace(item, dest)
        # Clear any stale append-only delta sidecars after a full atomic build/compaction
        for stale_name in (DELTA_EMB_FILE, DELTA_CHUNKS_FILE, "meta.sqlite-wal", "meta.sqlite-shm"):
            stale = out / stale_name
            if stale.is_file():
                try:
                    stale.unlink()
                except OSError:
                    pass
    return manifest


def _can_index_images(backend: str, include_images: bool) -> bool:
    if not include_images:
        return False
    return backend == "mock" or vision_available()


def build_index(
    source_dir: str | Path,
    out_dir: str | Path,
    *,
    backend: str = "auto",
    artifacts_dir: str | Path | None = None,
    batch_size: int = 16,
    max_files: int = 0,
    is_home: bool | None = None,
    include_images: bool = True,
    max_image_bytes: int = MAX_IMAGE_BYTES,
    include_logs: bool = False,
    max_log_bytes: int = MAX_LOG_BYTES,
    gpu_cache_limit_mb: int = 256,
    vision_cpu_only: bool = False,
    turbo: bool = False,
    checkpoint_before_vision: bool = True,
    embedder: AneEmbedderClient | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Chunk a directory (code, docs, and optionally images), embed, and write an atomic index.

    When both text and image chunks are present, atomically checkpoints the completed text index
    before starting Stage 3 vision encoding so text embeddings are immediately durable and
    searchable—and any later interruption resumes seamlessly with only remaining images.
    """
    t0 = time.perf_counter()
    src = Path(source_dir).expanduser().resolve()
    out = Path(out_dir).expanduser().resolve()
    home_flag = bool(is_home) if is_home is not None else (src == Path.home().resolve())
    img_flag = _can_index_images(backend, include_images and max_image_bytes > 0)
    ignore_patterns = load_ignore_patterns(src)
    if progress_cb is not None:
        progress_cb({"phase": "scanning", "done": 0, "total": 0, "turbo": bool(turbo)})
    if cancel_check is not None and cancel_check():
        raise IndexingCancelled("Indexing cancelled by user")
    scanned_files = _iter_indexable_files(
        src,
        max_files=max_files,
        is_home=home_flag,
        include_images=img_flag,
        max_image_bytes=max_image_bytes,
        include_logs=include_logs,
        max_log_bytes=max_log_bytes,
    )
    text_chunks: list[dict[str, Any]] = []
    img_chunks: list[dict[str, Any]] = []
    zero_chunk_state: dict[str, dict[str, Any]] = {}
    log_tail_state: dict[str, dict[str, Any]] = {}
    n_files = len(scanned_files)
    for f_idx, (fp, rel, st, _) in enumerate(scanned_files, 1):
        if cancel_check is not None and (f_idx % 100 == 0) and cancel_check():
            raise IndexingCancelled("Indexing cancelled by user")
        if include_logs and fp.suffix.lower() in LOG_EXTS:
            file_chunks, tail_meta = chunk_jsonl_tail(
                src,
                fp,
                byte_offset=0,
                line_offset=0,
                ignore_patterns=ignore_patterns,
                max_log_bytes=max_log_bytes,
            )
            if tail_meta is not None:
                log_tail_state[rel] = tail_meta
        else:
            file_chunks = chunk_file(
                src,
                fp,
                ignore_patterns=ignore_patterns,
                include_images=img_flag,
                max_image_bytes=max_image_bytes,
                include_logs=include_logs,
                max_log_bytes=max_log_bytes,
            )
        if file_chunks:
            for ch in file_chunks:
                if ch["namespace"] == "image":
                    img_chunks.append(ch)
                else:
                    text_chunks.append(ch)
        else:
            zero_chunk_state[rel] = {"mtime_ns": int(st.st_mtime_ns), "size": int(st.st_size), "chunk_ids": []}
        if progress_cb is not None and (f_idx == 1 or f_idx % 100 == 0 or f_idx == n_files):
            progress_cb(
                {
                    "phase": "chunking",
                    "done": f_idx,
                    "total": n_files,
                    "chunks": len(text_chunks) + len(img_chunks),
                    "images_total": len(img_chunks),
                    "turbo": bool(turbo),
                }
            )
    chunks = text_chunks + img_chunks
    if not chunks:
        raise RuntimeError(f"No indexable files found under {src}")
    for idx, c in enumerate(chunks):
        c["id"] = idx

    n_text = len(text_chunks)
    t_enc = time.perf_counter()

    def _on_text_checkpoint(emb_buf: np.ndarray, be_used: str, acc_used: str) -> None:
        if not (checkpoint_before_vision and n_text > 0 and img_chunks):
            return
        if progress_cb is not None:
            progress_cb(
                {
                    "phase": "checkpointing",
                    "done": n_text,
                    "total": n_text,
                    "chunks": n_text,
                    "images_total": len(img_chunks),
                    "turbo": bool(turbo),
                    "accelerator": acc_used,
                }
            )
        _write_index_atomic(
            out,
            source_dir=src,
            chunks=text_chunks,
            emb768=emb_buf[:n_text],
            backend_used=be_used,
            tombstoned_ids=set(),
            encode_s=time.perf_counter() - t_enc,
            total_s=time.perf_counter() - t0,
            is_home=home_flag,
            extra_file_state=zero_chunk_state,
            index_accelerator=acc_used,
            include_logs=include_logs,
            log_tail_state=log_tail_state,
        )

    emb768, backend_used, accelerator_used, skipped_indices = _encode_mixed_chunks(
        src,
        chunks,
        backend=backend,
        artifacts_dir=artifacts_dir,
        batch_size=batch_size,
        embedder=embedder,
        gpu_cache_limit_mb=gpu_cache_limit_mb,
        vision_cpu_only=vision_cpu_only,
        turbo=turbo,
        progress_cb=progress_cb,
        cancel_check=cancel_check,
        on_text_ready=_on_text_checkpoint,
    )
    if skipped_indices:
        kept_pos = [i for i in range(len(chunks)) if i not in skipped_indices]
        for bad_i in skipped_indices:
            bad_ch = chunks[bad_i]
            zero_chunk_state[bad_ch["path"]] = {
                "mtime_ns": int(bad_ch.get("mtime_ns", 0)),
                "size": int(bad_ch.get("size", 0)),
                "chunk_ids": [],
            }
        chunks = [chunks[i] for i in kept_pos]
        for new_id, ch in enumerate(chunks):
            ch["id"] = new_id
        emb768 = emb768[kept_pos] if kept_pos else np.zeros((0, 768), dtype=emb768.dtype)
    enc_s = time.perf_counter() - t_enc
    if progress_cb is not None:
        progress_cb({"phase": "writing", "done": len(chunks), "total": len(chunks), "chunks": len(chunks), "turbo": bool(turbo), "accelerator": accelerator_used})
    return _write_index_atomic(
        out,
        source_dir=src,
        chunks=chunks,
        emb768=emb768,
        backend_used=backend_used,
        tombstoned_ids=set(),
        encode_s=enc_s,
        total_s=time.perf_counter() - t0,
        is_home=home_flag,
        extra_file_state=zero_chunk_state,
        index_accelerator=accelerator_used,
        include_logs=include_logs,
        log_tail_state=log_tail_state,
    )


def _load_existing_index(out: Path) -> tuple[dict[str, Any], list[dict[str, Any]], np.ndarray]:
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    chunks: list[dict[str, Any]] = []
    with gzip.open(out / "meta.jsonl.gz", "rt", encoding="utf-8") as fh:
        for line in fh:
            chunks.append(json.loads(line))
    emb768 = np.array(np.load(out / "embeddings_768_f16.npy", mmap_mode="r"), dtype=np.float16)
    return manifest, chunks, emb768


def _backend_mismatch(previous: str, requested: str) -> bool:
    # Core ML and CPU share the EG2 vector space. Only mock embeddings are incompatible.
    return (resolve_backend(requested) == "mock") != (previous in ("mock", "mock_deterministic"))


def sync_index_incremental(
    source_dir: str | Path,
    out_dir: str | Path,
    *,
    backend: str = "auto",
    artifacts_dir: str | Path | None = None,
    batch_size: int = 16,
    max_files: int = 0,
    is_home: bool | None = None,
    include_images: bool = True,
    max_image_bytes: int = MAX_IMAGE_BYTES,
    include_logs: bool | None = None,
    max_log_bytes: int = MAX_LOG_BYTES,
    gpu_cache_limit_mb: int = 256,
    vision_cpu_only: bool = False,
    turbo: bool = False,
    embedder: AneEmbedderClient | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Incrementally sync modified/added/deleted code, doc, and image files via mtime+size diffing."""
    t0 = time.perf_counter()
    src = Path(source_dir).expanduser().resolve()
    out = Path(out_dir).expanduser().resolve()
    home_flag = bool(is_home) if is_home is not None else (src == Path.home().resolve())
    img_flag = _can_index_images(backend, include_images and max_image_bytes > 0)

    if not ((out / "manifest.json").is_file() and (out / "meta.jsonl.gz").is_file()):
        manifest = build_index(
            src,
            out,
            backend=backend,
            artifacts_dir=artifacts_dir,
            batch_size=batch_size,
            max_files=max_files,
            is_home=home_flag,
            include_images=img_flag,
            max_image_bytes=max_image_bytes,
            include_logs=bool(include_logs),
            max_log_bytes=max_log_bytes,
            gpu_cache_limit_mb=gpu_cache_limit_mb,
            vision_cpu_only=vision_cpu_only,
            turbo=turbo,
            embedder=embedder,
            progress_cb=progress_cb,
            cancel_check=cancel_check,
        )
        return {
            "mode": "full_build",
            "added_files": len(manifest.get("file_state") or {}) or manifest.get("active_chunks", 0),
            "modified_files": 0,
            "deleted_files": 0,
            "unchanged_files": 0,
            "new_chunks": manifest["active_chunks"],
            "tombstoned_chunks": 0,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "manifest": manifest,
        }

    # Fast O(1) append-only delta path for SQLite-backed large indexes (avoids rewriting multi-GB base files!)
    header = read_manifest_header(out / "manifest.json")
    logs_flag = bool(header.get("include_logs", False) if include_logs is None else include_logs)
    prev_backend = str(header.get("backend", ""))
    backend_mismatch = _backend_mismatch(prev_backend, backend)
    # Enabling log tails on a small index requires SQLite even below the normal threshold.
    needs_log_store = logs_flag and not header.get("include_logs") and not (out / "meta.sqlite").is_file()
    if backend_mismatch or needs_log_store:
        rebuilt = build_index(
            src,
            out,
            backend=backend,
            artifacts_dir=artifacts_dir,
            batch_size=batch_size,
            max_files=max_files,
            embedder=embedder,
            is_home=home_flag,
            include_images=img_flag,
            max_image_bytes=max_image_bytes,
            include_logs=logs_flag,
            max_log_bytes=max_log_bytes,
            gpu_cache_limit_mb=gpu_cache_limit_mb,
            vision_cpu_only=vision_cpu_only,
            turbo=turbo,
            progress_cb=progress_cb,
            cancel_check=cancel_check,
        )
        return {
            "mode": "rebuild_backend_mismatch" if backend_mismatch else "rebuild_logs_enabled",
            "added_files": len(rebuilt.get("file_state") or {}) or rebuilt.get("active_chunks", 0),
            "modified_files": 0,
            "deleted_files": 0,
            "unchanged_files": 0,
            "new_chunks": rebuilt["active_chunks"],
            "tombstoned_chunks": 0,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "manifest": rebuilt,
        }

    if (out / "meta.sqlite").is_file():
        if not header.get("file_state_in_sqlite"):
            migrate_file_state_to_sqlite(out)
            header = read_manifest_header(out / "manifest.json")
        store = SqliteMetaStore(out / "meta.sqlite")
        try:
            prev_files = store.get_all_file_state()
            prev_tails = store.get_all_log_tail_state() if logs_flag else {}
        finally:
            store.close()
        ignore_patterns = load_ignore_patterns(src)
        current_files = _iter_indexable_files(
            src,
            max_files=max_files,
            is_home=home_flag,
            include_images=img_flag,
            max_image_bytes=max_image_bytes,
            include_logs=logs_flag,
            max_log_bytes=max_log_bytes,
        )
        current_map: dict[str, tuple[Path, os.stat_result]] = {rel: (fp, st) for fp, rel, st, _ in current_files}
        deleted_rels = [rel for rel in prev_files if rel not in current_map]
        added_paths_sq: list[Path] = []
        modified_paths_sq: list[Path] = []
        unchanged_sq = 0
        for rel, (fp, st) in current_map.items():
            pm = prev_files.get(rel)
            if pm is None:
                added_paths_sq.append(fp)
            elif int(pm.get("mtime_ns", -1)) == int(st.st_mtime_ns) and int(pm.get("size", -1)) == int(st.st_size):
                unchanged_sq += 1
            else:
                modified_paths_sq.append(fp)
        # Persist an explicit opt-in even if the first log hasn't been created yet.
        logs_changed = logs_flag != bool(header.get("include_logs", False))
        if not added_paths_sq and not modified_paths_sq and not deleted_rels and not logs_changed:
            return {
                "mode": "noop",
                "added_files": 0,
                "modified_files": 0,
                "deleted_files": 0,
                "unchanged_files": unchanged_sq,
                "new_chunks": 0,
                "tombstoned_chunks": 0,
                "tail_appended_files": 0,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "manifest": header,
            }
        changed_sq = added_paths_sq + modified_paths_sq
        new_chunks_sq: list[dict[str, Any]] = []
        updated_meta_sq: dict[str, tuple[int, int]] = {}
        append_only_sq: set[str] = set()
        updated_tails_sq: dict[str, dict[str, Any]] = {}
        for f_idx, fp in enumerate(changed_sq, 1):
            if cancel_check is not None and (f_idx % 100 == 0) and cancel_check():
                raise IndexingCancelled("Indexing cancelled by user")
            rel_fp = str(fp.relative_to(src))
            _, st = current_map[rel_fp]
            updated_meta_sq[rel_fp] = (int(st.st_mtime_ns), int(st.st_size))
            if logs_flag and fp.suffix.lower() in LOG_EXTS:
                prev_tail = prev_tails.get(rel_fp)
                prev_off = int(prev_tail.get("byte_offset", 0)) if prev_tail is not None else 0
                can_tail = (
                    prev_tail is not None
                    and int(prev_tail.get("inode", -1)) == int(st.st_ino)
                    and int(st.st_size) > prev_off
                    and _file_head_sha256(fp, min(prev_off, 4096)) == str(prev_tail.get("head_sha256", ""))
                )
                if can_tail:
                    file_chunks, tail_meta = chunk_jsonl_tail(
                        src,
                        fp,
                        byte_offset=int(prev_tail["byte_offset"]),
                        line_offset=int(prev_tail["line_count"]),
                        ignore_patterns=ignore_patterns,
                        max_log_bytes=max_log_bytes,
                    )
                    append_only_sq.add(rel_fp)
                else:
                    file_chunks, tail_meta = chunk_jsonl_tail(
                        src,
                        fp,
                        byte_offset=0,
                        line_offset=0,
                        ignore_patterns=ignore_patterns,
                        max_log_bytes=max_log_bytes,
                    )
                if tail_meta is not None:
                    updated_tails_sq[rel_fp] = tail_meta
            else:
                file_chunks = chunk_file(
                    src,
                    fp,
                    ignore_patterns=ignore_patterns,
                    include_images=img_flag,
                    max_image_bytes=max_image_bytes,
                    include_logs=logs_flag,
                    max_log_bytes=max_log_bytes,
                )
            new_chunks_sq.extend(file_chunks)
            if progress_cb is not None and (f_idx == 1 or f_idx % 100 == 0 or f_idx == len(changed_sq)):
                progress_cb({"phase": "chunking", "done": f_idx, "total": len(changed_sq), "chunks": len(new_chunks_sq), "turbo": bool(turbo)})
        if new_chunks_sq:
            new_emb_sq, be_sq, acc_sq, skipped_sq = _encode_mixed_chunks(
                src,
                new_chunks_sq,
                backend=backend,
                artifacts_dir=artifacts_dir,
                batch_size=batch_size,
                embedder=embedder,
                gpu_cache_limit_mb=gpu_cache_limit_mb,
                vision_cpu_only=vision_cpu_only,
                turbo=turbo,
                progress_cb=progress_cb,
                cancel_check=cancel_check,
            )
            if skipped_sq:
                kept = [i for i in range(len(new_chunks_sq)) if i not in skipped_sq]
                new_chunks_sq = [new_chunks_sq[i] for i in kept]
                new_emb_sq = new_emb_sq[kept] if kept else np.zeros((0, 768), dtype=new_emb_sq.dtype)
            if not any(c["namespace"] != "image" for c in new_chunks_sq) and prev_backend:
                be_sq = prev_backend
        else:
            new_emb_sq = np.zeros((0, 768), dtype=np.float16)
            be_sq = prev_backend or backend
            acc_sq = str(header.get("index_accelerator", be_sq))
        delta_res = apply_sqlite_delta(
            out,
            deleted_paths=deleted_rels,
            updated_file_meta=updated_meta_sq,
            new_chunks=new_chunks_sq,
            new_emb768=new_emb_sq,
            backend_used=be_sq,
            accelerator_used=acc_sq,
            append_only_paths=append_only_sq,
            updated_tail_meta=updated_tails_sq,
            include_logs=logs_flag,
        )
        return {
            "mode": "delta",
            "added_files": len(added_paths_sq),
            "modified_files": len(modified_paths_sq),
            "deleted_files": len(deleted_rels),
            "unchanged_files": unchanged_sq,
            "new_chunks": delta_res["new_chunks"],
            "tombstoned_chunks": delta_res["tombstoned_chunks"],
            "tail_appended_files": len(append_only_sq),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "manifest": delta_res["manifest"],
        }

    manifest, chunks, emb768 = _load_existing_index(out)
    prev_files: dict[str, dict[str, Any]] = manifest.get("file_state", {})
    tombstoned: set[int] = set(int(x) for x in manifest.get("tombstoned_ids", []))
    ignore_patterns = load_ignore_patterns(src)

    current_files = _iter_indexable_files(
        src,
        max_files=max_files,
        is_home=home_flag,
        include_images=img_flag,
        max_image_bytes=max_image_bytes,
        include_logs=logs_flag,
        max_log_bytes=max_log_bytes,
    )
    current_map: dict[str, tuple[Path, os.stat_result]] = {rel: (fp, st) for fp, rel, st, _ in current_files}

    added_paths: list[Path] = []
    modified_paths: list[Path] = []
    unchanged_count = 0
    newly_tombstoned: list[int] = []

    for rel, prev_meta in prev_files.items():
        if rel not in current_map:
            for cid in prev_meta.get("chunk_ids", []):
                cid_i = int(cid)
                if cid_i not in tombstoned:
                    tombstoned.add(cid_i)
                    newly_tombstoned.append(cid_i)

    deleted_count = sum(1 for rel in prev_files if rel not in current_map)

    for rel, (fp, st) in current_map.items():
        prev_meta = prev_files.get(rel)
        if prev_meta is None:
            added_paths.append(fp)
        elif int(prev_meta.get("mtime_ns", -1)) == int(st.st_mtime_ns) and int(prev_meta.get("size", -1)) == int(
            st.st_size
        ):
            unchanged_count += 1
        else:
            for cid in prev_meta.get("chunk_ids", []):
                cid_i = int(cid)
                if cid_i not in tombstoned:
                    tombstoned.add(cid_i)
                    newly_tombstoned.append(cid_i)
            modified_paths.append(fp)

    if not added_paths and not modified_paths and deleted_count == 0:
        return {
            "mode": "noop",
            "added_files": 0,
            "modified_files": 0,
            "deleted_files": 0,
            "unchanged_files": unchanged_count,
            "new_chunks": 0,
            "tombstoned_chunks": 0,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "manifest": manifest,
        }

    new_chunks: list[dict[str, Any]] = []
    zero_chunk_state: dict[str, dict[str, Any]] = {}
    # Preserve unchanged 0-chunk files still present on disk so future syncs hit noop cleanly
    for rel, prev_meta in prev_files.items():
        if rel in current_map and not prev_meta.get("chunk_ids"):
            _, st = current_map[rel]
            if int(prev_meta.get("mtime_ns", -1)) == int(st.st_mtime_ns) and int(prev_meta.get("size", -1)) == int(
                st.st_size
            ):
                zero_chunk_state[rel] = {"mtime_ns": int(st.st_mtime_ns), "size": int(st.st_size), "chunk_ids": []}

    next_id = len(chunks)
    changed_paths = added_paths + modified_paths
    n_changed = len(changed_paths)
    for f_idx, fp in enumerate(changed_paths, 1):
        if cancel_check is not None and (f_idx % 100 == 0) and cancel_check():
            raise IndexingCancelled("Indexing cancelled by user")
        rel_fp = str(fp.relative_to(src))
        file_chunks = chunk_file(
            src,
            fp,
            ignore_patterns=ignore_patterns,
            include_images=img_flag,
            max_image_bytes=max_image_bytes,
            include_logs=logs_flag,
            max_log_bytes=max_log_bytes,
        )
        if file_chunks:
            for ch in file_chunks:
                ch["id"] = next_id
                next_id += 1
                new_chunks.append(ch)
        else:
            _, st = current_map[rel_fp]
            zero_chunk_state[rel_fp] = {"mtime_ns": int(st.st_mtime_ns), "size": int(st.st_size), "chunk_ids": []}
        if progress_cb is not None and (f_idx == 1 or f_idx % 100 == 0 or f_idx == n_changed):
            progress_cb({"phase": "chunking", "done": f_idx, "total": n_changed, "chunks": len(new_chunks), "turbo": bool(turbo)})

    t_enc = time.perf_counter()
    accelerator_used = str(manifest.get("index_accelerator", manifest.get("backend", backend)))
    if new_chunks:
        new_emb, backend_used, accelerator_used, skipped_new = _encode_mixed_chunks(
            src,
            new_chunks,
            backend=backend,
            artifacts_dir=artifacts_dir,
            batch_size=batch_size,
            embedder=embedder,
            gpu_cache_limit_mb=gpu_cache_limit_mb,
            vision_cpu_only=vision_cpu_only,
            turbo=turbo,
            progress_cb=progress_cb,
            cancel_check=cancel_check,
        )
        if skipped_new:
            kept_pos = [i for i in range(len(new_chunks)) if i not in skipped_new]
            for bad_i in skipped_new:
                bad_ch = new_chunks[bad_i]
                zero_chunk_state[bad_ch["path"]] = {
                    "mtime_ns": int(bad_ch.get("mtime_ns", 0)),
                    "size": int(bad_ch.get("size", 0)),
                    "chunk_ids": [],
                }
            new_chunks = [new_chunks[i] for i in kept_pos]
            base_id = len(chunks)
            for offset, ch in enumerate(new_chunks):
                ch["id"] = base_id + offset
            new_emb = new_emb[kept_pos] if kept_pos else np.zeros((0, 768), dtype=new_emb.dtype)
        if not any(c["namespace"] != "image" for c in new_chunks) and prev_backend:
            backend_used = prev_backend
        all_emb = (
            np.vstack([emb768.astype(np.float16), new_emb.astype(np.float16)])
            if (len(emb768) and len(new_emb))
            else (new_emb.astype(np.float16) if len(new_emb) else emb768)
        )
    else:
        backend_used = str(manifest.get("backend", backend))
        all_emb = emb768
    enc_s = time.perf_counter() - t_enc

    all_chunks = chunks + new_chunks
    updated_manifest = _write_index_atomic(
        out,
        source_dir=src,
        chunks=all_chunks,
        emb768=all_emb,
        backend_used=backend_used,
        tombstoned_ids=tombstoned,
        encode_s=enc_s,
        total_s=time.perf_counter() - t0,
        is_home=home_flag,
        extra_file_state=zero_chunk_state,
        index_accelerator=accelerator_used,
        include_logs=logs_flag,
    )
    return {
        "mode": "incremental",
        "added_files": len(added_paths),
        "modified_files": len(modified_paths),
        "deleted_files": deleted_count,
        "unchanged_files": unchanged_count,
        "new_chunks": len(new_chunks),
        "tombstoned_chunks": len(newly_tombstoned),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "manifest": updated_manifest,
    }


def sync_paths_delta(
    source_dir: str | Path,
    out_dir: str | Path,
    changed_paths: list[str | Path],
    *,
    backend: str = "auto",
    artifacts_dir: str | Path | None = None,
    batch_size: int = 8,
    is_home: bool | None = None,
    include_images: bool = True,
    max_image_bytes: int = MAX_IMAGE_BYTES,
    include_logs: bool | None = None,
    max_log_bytes: int = MAX_LOG_BYTES,
    gpu_cache_limit_mb: int = 256,
    vision_cpu_only: bool = False,
    turbo: bool = False,
    embedder: AneEmbedderClient | None = None,
    fsevent_id: int | None = None,
) -> dict[str, Any]:
    """Targeted O(|changed|) incremental update for specific paths delivered by FSEvents/watchers.

    On SQLite-backed indexes, updates only the affected rows via WAL `meta.sqlite` + append-only
    `delta_768_f16.bin` (~KB written, ms latency, zero `os.walk`, zero multi-GB rewrites).
    For opt-in append-only `.jsonl`/`.ndjson` logs, seeks straight to the previous byte offset so
    only newly appended lines are chunked and embedded (zero tombstones).
    """
    t0 = time.perf_counter()
    src = Path(source_dir).expanduser().resolve()
    out = Path(out_dir).expanduser().resolve()
    home_flag = bool(is_home) if is_home is not None else (src == Path.home().resolve())
    img_flag = _can_index_images(backend, include_images and max_image_bytes > 0)

    if not (out / "manifest.json").is_file():
        return {"mode": "unbuilt", "new_chunks": 0, "tombstoned_chunks": 0, "elapsed_ms": 0.0}

    header = read_manifest_header(out / "manifest.json")
    logs_flag = bool(header.get("include_logs", False) if include_logs is None else include_logs)

    # Delegate non-SQLite syncs and incompatible vector spaces to the normal rebuild path.
    if not (out / "meta.sqlite").is_file() or _backend_mismatch(str(header.get("backend", "")), backend):
        return sync_index_incremental(
            src,
            out,
            backend=backend,
            artifacts_dir=artifacts_dir,
            batch_size=batch_size,
            is_home=home_flag,
            include_images=img_flag,
            max_image_bytes=max_image_bytes,
            include_logs=logs_flag,
            max_log_bytes=max_log_bytes,
            gpu_cache_limit_mb=gpu_cache_limit_mb,
            vision_cpu_only=vision_cpu_only,
            turbo=turbo,
            embedder=embedder,
        )

    if not header.get("file_state_in_sqlite"):
        migrate_file_state_to_sqlite(out, fsevent_id=fsevent_id)
        header = read_manifest_header(out / "manifest.json")

    ignore_patterns = load_ignore_patterns(src)

    def _is_skipped_rel(rel_str: str) -> bool:
        parts = Path(rel_str).parts
        if not parts:
            return True
        if home_flag and parts[0] in HOME_SKIP_TOP_DIRS:
            return True
        for part in parts[:-1]:
            if is_skipped_dir(part):
                return True
        if parts[-1].startswith(".") and parts[-1] not in (".aneignore",):
            return True
        return is_blocked_path(rel_str) or matches_ignore(rel_str, ignore_patterns)

    candidate_rels: list[str] = []
    seen_rel: set[str] = set()
    for raw_p in changed_paths:
        try:
            p = Path(raw_p).expanduser().resolve()
            if not p.is_relative_to(src) or p == src:
                continue
            rel = str(p.relative_to(src))
        except (OSError, ValueError):
            continue
        if rel in seen_rel or _is_skipped_rel(rel):
            continue
        seen_rel.add(rel)
        candidate_rels.append(rel)

    if not candidate_rels:
        return {
            "mode": "noop",
            "added_files": 0,
            "modified_files": 0,
            "deleted_files": 0,
            "new_chunks": 0,
            "tombstoned_chunks": 0,
            "tail_appended_files": 0,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "manifest": header,
        }

    store = SqliteMetaStore(out / "meta.sqlite")
    try:
        prev_map = store.get_file_state_for_paths(candidate_rels)
        prev_tails = store.get_log_tail_state_for_paths(candidate_rels) if logs_flag else {}
        # Also detect deleted/renamed directories via O(log N + k) PK prefix range scan
        extra_deleted_under_dirs: list[str] = []
        for rel in candidate_rels:
            if rel not in prev_map and not (src / rel).exists():
                extra_deleted_under_dirs.extend(store.get_file_state_under_prefix(rel))
    finally:
        store.close()

    deleted_rels: list[str] = list(dict.fromkeys(extra_deleted_under_dirs))
    to_chunk: list[tuple[Path, str, os.stat_result]] = []
    added_n = 0
    modified_n = 0

    for rel in candidate_rels:
        fp = src / rel
        prev_meta = prev_map.get(rel)
        if not fp.exists() or fp.is_symlink() or fp.is_dir():
            if prev_meta is not None:
                deleted_rels.append(rel)
            continue
        eligible = _eligible_file_stat(
            src,
            fp,
            ignore_patterns,
            include_images=img_flag,
            max_image_bytes=max_image_bytes,
            include_logs=logs_flag,
            max_log_bytes=max_log_bytes,
        )
        if eligible is None:
            if prev_meta is not None:
                deleted_rels.append(rel)
            continue
        _, st, _ = eligible
        if prev_meta is not None and (
            int(prev_meta.get("mtime_ns", -1)) == int(st.st_mtime_ns)
            and int(prev_meta.get("size", -1)) == int(st.st_size)
        ):
            continue
        if prev_meta is None:
            added_n += 1
        else:
            modified_n += 1
        to_chunk.append((fp, rel, st))

    if not deleted_rels and not to_chunk:
        return {
            "mode": "noop",
            "added_files": 0,
            "modified_files": 0,
            "deleted_files": 0,
            "new_chunks": 0,
            "tombstoned_chunks": 0,
            "tail_appended_files": 0,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "manifest": header,
        }

    new_chunks: list[dict[str, Any]] = []
    updated_meta: dict[str, tuple[int, int]] = {}
    append_only_paths: set[str] = set()
    updated_tails: dict[str, dict[str, Any]] = {}
    for fp, rel, st in to_chunk:
        updated_meta[rel] = (int(st.st_mtime_ns), int(st.st_size))
        if logs_flag and fp.suffix.lower() in LOG_EXTS:
            prev_tail = prev_tails.get(rel)
            prev_off = int(prev_tail.get("byte_offset", 0)) if prev_tail is not None else 0
            can_tail = (
                prev_tail is not None
                and int(prev_tail.get("inode", -1)) == int(st.st_ino)
                and int(st.st_size) > prev_off
                and _file_head_sha256(fp, min(prev_off, 4096)) == str(prev_tail.get("head_sha256", ""))
            )
            if can_tail:
                file_chunks, tail_meta = chunk_jsonl_tail(
                    src,
                    fp,
                    byte_offset=int(prev_tail["byte_offset"]),
                    line_offset=int(prev_tail["line_count"]),
                    ignore_patterns=ignore_patterns,
                    max_log_bytes=max_log_bytes,
                )
                append_only_paths.add(rel)
            else:
                file_chunks, tail_meta = chunk_jsonl_tail(
                    src,
                    fp,
                    byte_offset=0,
                    line_offset=0,
                    ignore_patterns=ignore_patterns,
                    max_log_bytes=max_log_bytes,
                )
            if tail_meta is not None:
                updated_tails[rel] = tail_meta
        else:
            file_chunks = chunk_file(
                src,
                fp,
                ignore_patterns=ignore_patterns,
                include_images=img_flag,
                max_image_bytes=max_image_bytes,
                include_logs=logs_flag,
                max_log_bytes=max_log_bytes,
            )
        new_chunks.extend(file_chunks)

    prev_backend = str(header.get("backend", ""))
    if new_chunks:
        use_turbo = bool(turbo and len(new_chunks) >= 256)
        new_emb, be_used, acc_used, skipped_idx = _encode_mixed_chunks(
            src,
            new_chunks,
            backend=backend,
            artifacts_dir=artifacts_dir,
            batch_size=batch_size,
            embedder=embedder,
            gpu_cache_limit_mb=gpu_cache_limit_mb,
            vision_cpu_only=vision_cpu_only,
            turbo=use_turbo,
        )
        if skipped_idx:
            kept = [i for i in range(len(new_chunks)) if i not in skipped_idx]
            new_chunks = [new_chunks[i] for i in kept]
            new_emb = new_emb[kept] if kept else np.zeros((0, 768), dtype=new_emb.dtype)
        if not any(c["namespace"] != "image" for c in new_chunks) and prev_backend:
            be_used = prev_backend
    else:
        new_emb = np.zeros((0, 768), dtype=np.float16)
        be_used = prev_backend or backend
        acc_used = str(header.get("index_accelerator", be_used))

    delta_res = apply_sqlite_delta(
        out,
        deleted_paths=deleted_rels,
        updated_file_meta=updated_meta,
        new_chunks=new_chunks,
        new_emb768=new_emb,
        backend_used=be_used,
        accelerator_used=acc_used,
        fsevent_id=fsevent_id,
        append_only_paths=append_only_paths,
        updated_tail_meta=updated_tails,
        include_logs=logs_flag,
    )
    return {
        "mode": "delta",
        "added_files": added_n,
        "modified_files": modified_n,
        "deleted_files": len(deleted_rels),
        "new_chunks": delta_res["new_chunks"],
        "tombstoned_chunks": delta_res["tombstoned_chunks"],
        "tail_appended_files": len(append_only_paths),
        "delta_rows": delta_res["delta_rows"],
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "manifest": delta_res["manifest"],
    }


def compact_index(out_dir: str | Path) -> dict[str, Any]:
    """Vacuum tombstoned rows and recompute exact mean-centered INT8 galleries from stored FP16 vectors (zero re-embedding)."""
    t0 = time.perf_counter()
    out = Path(out_dir).expanduser().resolve()
    manifest, chunks, emb768 = _load_existing_index(out)
    tombstoned = set(int(x) for x in manifest.get("tombstoned_ids", []))
    zero_chunk_state: dict[str, dict[str, Any]] = {}
    preserved_tails: dict[str, dict[str, Any]] = {}
    if manifest.get("file_state_in_sqlite") and (out / "meta.sqlite").is_file():
        store = SqliteMetaStore(out / "meta.sqlite")
        try:
            tombstoned.update(store.get_tombstones())
            all_fs = store.get_all_file_state()
            preserved_tails = store.get_all_log_tail_state()
        finally:
            store.close()
        zero_chunk_state = {
            rel: {"mtime_ns": int(meta.get("mtime_ns", 0)), "size": int(meta.get("size", 0)), "chunk_ids": []}
            for rel, meta in all_fs.items()
            if not meta.get("chunk_ids")
        }
        delta_rows = int(manifest.get("delta_rows", 0))
        delta_chunks_path = out / DELTA_CHUNKS_FILE
        if delta_rows > 0 and delta_chunks_path.is_file():
            delta_emb = load_delta_vectors(out, expected_rows=delta_rows)
            delta_chunks: list[dict[str, Any]] = []
            with delta_chunks_path.open("rt", encoding="utf-8") as fh:
                for idx_ln, line in enumerate(fh):
                    if idx_ln >= len(delta_emb):
                        break
                    if line.strip():
                        delta_chunks.append(json.loads(line))
            if delta_chunks:
                chunks = chunks + delta_chunks
                emb768 = (
                    np.vstack([emb768.astype(np.float16), delta_emb[: len(delta_chunks)]])
                    if len(emb768)
                    else delta_emb[: len(delta_chunks)]
                )
    else:
        zero_chunk_state = {
            rel: {"mtime_ns": int(meta.get("mtime_ns", 0)), "size": int(meta.get("size", 0)), "chunk_ids": []}
            for rel, meta in (manifest.get("file_state") or {}).items()
            if not meta.get("chunk_ids")
        }

    kept_chunks: list[dict[str, Any]] = []
    kept_indices: list[int] = []
    for idx, ch in enumerate(chunks):
        cid = int(ch["id"])
        if cid in tombstoned:
            continue
        copied = dict(ch)
        copied["id"] = len(kept_chunks)
        kept_chunks.append(copied)
        kept_indices.append(idx)

    compacted_emb = (
        emb768[kept_indices].astype(np.float16) if kept_indices else np.zeros((0, 768), dtype=np.float16)
    )
    surviving_paths = {str(ch["path"]) for ch in kept_chunks} | set(zero_chunk_state.keys())
    kept_tails = {rel: t for rel, t in preserved_tails.items() if rel in surviving_paths}
    new_manifest = _write_index_atomic(
        out,
        source_dir=Path(manifest["source_dir"]),
        chunks=kept_chunks,
        emb768=compacted_emb,
        backend_used=str(manifest.get("backend", "unknown")),
        tombstoned_ids=set(),
        encode_s=0.0,
        total_s=time.perf_counter() - t0,
        is_home=bool(manifest.get("is_home", False)),
        extra_file_state=zero_chunk_state,
        index_accelerator=str(manifest.get("index_accelerator", manifest.get("backend", "unknown"))),
        fsevent_id=int(manifest.get("fsevent_id") or 0),
        include_logs=bool(manifest.get("include_logs", False)),
        log_tail_state=kept_tails,
    )
    return {
        "compacted": True,
        "removed_tombstones": len(tombstoned),
        "active_chunks": new_manifest["active_chunks"],
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "manifest": new_manifest,
    }


def maintain_index(
    source_dir: str | Path,
    out_dir: str | Path,
    *,
    backend: str = "auto",
    artifacts_dir: str | Path | None = None,
    batch_size: int = 16,
    is_home: bool | None = None,
    include_images: bool = True,
    max_image_bytes: int = MAX_IMAGE_BYTES,
    include_logs: bool | None = None,
    max_log_bytes: int = MAX_LOG_BYTES,
    gpu_cache_limit_mb: int = 256,
    vision_cpu_only: bool = False,
    turbo: bool = False,
    embedder: AneEmbedderClient | None = None,
    compact_threshold: float = 0.15,
    force_compact: bool = False,
) -> dict[str, Any]:
    """Run incremental sync followed by automatic or forced mean-recentering vacuum compaction."""
    sync_res = sync_index_incremental(
        source_dir,
        out_dir,
        backend=backend,
        artifacts_dir=artifacts_dir,
        batch_size=batch_size,
        is_home=is_home,
        include_images=include_images,
        max_image_bytes=max_image_bytes,
        include_logs=include_logs,
        max_log_bytes=max_log_bytes,
        gpu_cache_limit_mb=gpu_cache_limit_mb,
        vision_cpu_only=vision_cpu_only,
        turbo=turbo,
        embedder=embedder,
    )
    manifest = sync_res["manifest"]
    total = max(1, int(manifest.get("total_chunks", 0)))
    n_tomb = int(manifest.get("tombstone_count", len(manifest.get("tombstoned_ids", []))))
    tomb_ratio = n_tomb / total
    compact_res = None
    if force_compact or (n_tomb > 0 and tomb_ratio >= compact_threshold):
        compact_res = compact_index(out_dir)
        manifest = compact_res["manifest"]
    return {
        "sync": {k: v for k, v in sync_res.items() if k != "manifest"},
        "compaction": ({k: v for k, v in compact_res.items() if k != "manifest"} if compact_res else None),
        "active_chunks": manifest["active_chunks"],
        "tombstone_ratio_before_compact": round(tomb_ratio, 4),
    }


_ROUTE_PATH_RE = re.compile(r"(?:^|/)(?:routes|views|controllers|handlers|blueprints)/", re.I)
_ROUTE_QUERY_RE = re.compile(r"\b(?:route|routes|endpoint|endpoints|view|views|http|flask|fastapi|blueprint|controller|handler|url|api\s+route)\b", re.I)


_DOC_QUERY_RE = re.compile(r"\b(?:docs?|readme|markdown|guide|changelog|design\s+doc|spec|architecture\s+doc)\b", re.I)


def _is_route_path(rel_path: str) -> bool:
    return bool(_ROUTE_PATH_RE.search(rel_path.replace("\\", "/")))


def _query_wants_routes(query: str) -> bool:
    return bool(_ROUTE_QUERY_RE.search(query))


def _query_wants_docs(query: str) -> bool:
    return bool(_DOC_QUERY_RE.search(query))


class HybridSemanticEngine:
    """Loads a built index and runs multimodal RRF hybrid search across code, docs, and images."""

    def __init__(
        self,
        index_dir: str | Path,
        *,
        backend: str = "auto",
        artifacts_dir: str | Path | None = None,
        use_metal: bool = True,
        embedder: AneEmbedderClient | None = None,
        root_name: str = "default",
        lexical_only: bool = False,
    ) -> None:
        self.index_dir = Path(index_dir).expanduser().resolve()
        self.root_name = root_name
        self.lexical_only = bool(lexical_only)
        self._owns_embedder = (embedder is None) and (not self.lexical_only)
        self.embedder: Any | None = (
            None
            if self.lexical_only
            else (embedder if embedder is not None else AneEmbedderClient(backend=backend, artifacts_dir=artifacts_dir))
        )
        eff_backend = resolve_backend(embedder.backend if embedder is not None else backend)
        use_cuda_gallery = bool(use_metal and eff_backend == "torch_gpu")
        self.gallery: MultiSlotGallery | None = (
            None
            if self.lexical_only
            else MultiSlotGallery(namespaces=NAMESPACES, use_metal=use_metal, use_cuda=use_cuda_gallery)
        )
        self.meta_store: SqliteMetaStore | None = None
        self.bm25: FastBM25Index | None = None
        self.chunks: dict[int, dict[str, Any]] = {}
        self._path_tokens: dict[int, frozenset[str]] = {}
        self.tombstoned_ids: set[int] = set()
        self.emb768: np.ndarray | None = (
            None if self.lexical_only else np.load(self.index_dir / "embeddings_768_f16.npy", mmap_mode="r")
        )
        self.base_rows: int = int(len(self.emb768)) if self.emb768 is not None else 0
        self.delta_emb768: np.ndarray = np.zeros((0, 768), dtype=np.float16)
        self._loaded_delta_rows: int = 0

        manifest_path = self.index_dir / "manifest.json"
        self.manifest: dict[str, Any] = read_manifest_header(manifest_path) if manifest_path.is_file() else {}
        self.tombstoned_ids = set(int(x) for x in self.manifest.get("tombstoned_ids", []))

        sqlite_path = self.index_dir / "meta.sqlite"
        if sqlite_path.is_file():
            self.meta_store = SqliteMetaStore(sqlite_path)
            self.tombstoned_ids.update(self.meta_store.get_tombstones())
        else:
            self.bm25 = FastBM25Index()
            with gzip.open(self.index_dir / "meta.jsonl.gz", "rt", encoding="utf-8") as fh:
                for line in fh:
                    row = json.loads(line)
                    cid = int(row["id"])
                    if cid in self.tombstoned_ids:
                        continue
                    self.chunks[cid] = row
                    self._path_tokens[cid] = frozenset(_PATH_TOKEN_RE.findall(row["path"].lower()))
                    self.bm25.add(cid, f"{row['path']} {' '.join(row.get('symbols', []))} {row['text']}")

        if not self.lexical_only and self.gallery is not None:
            for ns in NAMESPACES:
                p_i8 = self.index_dir / f"{ns}_256_i8.npy"
                if p_i8.is_file():
                    self.gallery.load_slot(
                        ns,
                        np.load(p_i8),
                        np.load(self.index_dir / f"{ns}_256_scales.npy"),
                        np.load(self.index_dir / f"{ns}_256_mean.npy"),
                        np.load(self.index_dir / f"{ns}_ids.npy"),
                    )
            if self.tombstoned_ids:
                self.gallery.tombstone_all(list(self.tombstoned_ids))
            self._load_pending_deltas(int(self.manifest.get("delta_rows", 0)))

    def _load_pending_deltas(self, target_delta_rows: int) -> int:
        """Append any newly written delta vectors into the live Metal/CPU gallery in O(|delta|)."""
        if self.lexical_only or self.gallery is None or target_delta_rows <= self._loaded_delta_rows:
            return 0
        delta_emb = load_delta_vectors(self.index_dir, expected_rows=target_delta_rows)
        eff_rows = len(delta_emb)
        if eff_rows <= self._loaded_delta_rows:
            return 0
        headers = load_delta_chunk_headers(
            self.index_dir,
            start_row=self._loaded_delta_rows,
            expected_rows=eff_rows,
        )
        added = 0
        for offset, (cid, ns) in enumerate(headers):
            row_idx = self._loaded_delta_rows + offset
            if row_idx >= eff_rows:
                break
            if cid not in self.tombstoned_ids:
                self.gallery.append(ns, delta_emb[row_idx, :256].astype(np.float32), cid)
            added += 1
        self.delta_emb768 = delta_emb
        self._loaded_delta_rows = self._loaded_delta_rows + added
        return added

    def refresh_delta(self) -> bool:
        """Apply on-disk append-only delta updates in-place (<2 ms) without reloading base galleries.

        Returns True if the engine was cleanly patched in-place, or False if a full rebuild/compaction
        replaced the base arrays and the caller should reopen the engine.
        """
        if self.meta_store is None:
            return False
        mpath = self.index_dir / "manifest.json"
        if not mpath.is_file():
            return False
        new_manifest = read_manifest_header(mpath)
        new_base = int(new_manifest.get("base_rows", new_manifest.get("total_chunks", 0)))
        if not new_manifest.get("file_state_in_sqlite") or new_base != self.base_rows:
            return False
        new_delta_rows = int(new_manifest.get("delta_rows", 0))
        if new_delta_rows < self._loaded_delta_rows:
            return False

        fresh_tombs = self.meta_store.get_tombstones()
        added_tombs = fresh_tombs - self.tombstoned_ids
        if added_tombs:
            self.tombstoned_ids.update(added_tombs)
            if self.gallery is not None:
                self.gallery.tombstone_all(list(added_tombs))
        self._load_pending_deltas(new_delta_rows)
        self.manifest = new_manifest
        return True

    def _fetch_emb768(self, ids: list[int]) -> np.ndarray:
        assert self.emb768 is not None
        if not ids:
            return np.zeros((0, 768), dtype=np.float32)
        if not len(self.delta_emb768) and all(cid < self.base_rows for cid in ids):
            return np.asarray(self.emb768[ids], dtype=np.float32)
        out = np.zeros((len(ids), 768), dtype=np.float32)
        for pos, cid in enumerate(ids):
            if 0 <= cid < self.base_rows:
                out[pos] = np.asarray(self.emb768[cid], dtype=np.float32)
            else:
                d_idx = cid - self.base_rows
                if 0 <= d_idx < len(self.delta_emb768):
                    out[pos] = np.asarray(self.delta_emb768[d_idx], dtype=np.float32)
        return out

    def _get_chunks_map(self, ids: list[int]) -> dict[int, dict[str, Any]]:
        if self.meta_store is not None:
            return self.meta_store.get_many(ids)
        return {cid: self.chunks[cid] for cid in ids if cid in self.chunks}

    def _chunk_path_tokens(self, cid: int, ch: dict[str, Any]) -> frozenset[str]:
        if self.meta_store is not None:
            return frozenset(_PATH_TOKEN_RE.findall(ch["path"].lower()))
        return self._path_tokens.get(cid, frozenset())

    def search_lexical(
        self,
        query: str,
        *,
        k: int = 8,
        namespace: str = "all",
        exclude_tests: bool = False,
    ) -> dict[str, Any]:
        """Pure read-only BM25 + path-affinity search (zero socket, zero GPU; safe in strict read-only sandboxes)."""
        t_bm = time.perf_counter()
        if self.meta_store is not None:
            bm_hits = [
                (int(cid), float(sc))
                for cid, sc in self.meta_store.search_bm25(query, k=max(48, k * 6), namespace=namespace)
                if int(cid) not in self.tombstoned_ids
            ]
        else:
            assert self.bm25 is not None
            bm_hits = [
                (int(cid), float(sc))
                for cid, sc in self.bm25.search(query, k=max(48, k * 6))
                if int(cid) in self.chunks and (namespace == "all" or self.chunks[int(cid)]["namespace"] == namespace)
            ]
        bm25_ms = (time.perf_counter() - t_bm) * 1000.0
        chunk_map = self._get_chunks_map([cid for cid, _ in bm_hits])
        wants_tests = _query_wants_tests(query)
        wants_routes = _query_wants_routes(query)
        wants_docs = _query_wants_docs(query)
        q_path_toks = _query_path_tokens(query)
        ranked_rows: list[tuple[float, int]] = []
        for rank, (cid, raw_sc) in enumerate(bm_hits, 1):
            ch = chunk_map.get(cid)
            if ch is None:
                continue
            if exclude_tests and _is_test_path(ch["path"]):
                continue
            score = (1.0 / (60.0 + rank)) + min(0.015, raw_sc * 0.0005)
            if q_path_toks:
                overlap = len(q_path_toks.intersection(self._chunk_path_tokens(cid, ch)))
                if overlap:
                    score += min(0.015, 0.005 * overlap)
            if not wants_tests and _is_test_path(ch["path"]):
                score *= 0.72
            if not wants_routes and _is_route_path(ch["path"]):
                score *= 0.90
            if namespace == "all" and not wants_docs and ch["namespace"] == "doc":
                score *= 0.86
            ranked_rows.append((score, cid))
        scored = sorted(ranked_rows, key=lambda x: (-x[0], x[1]))[:k]
        results: list[dict[str, Any]] = []
        for score, cid in scored:
            ch = chunk_map[cid]
            preview = ch["preview"]
            if ch["namespace"] == "image":
                preview = _human_image_preview(
                    ch["path"], ch.get("width"), ch.get("height"), ch.get("format"), ch.get("size")
                )
            results.append(
                {
                    "root": self.root_name,
                    "id": cid,
                    "namespace": ch["namespace"],
                    "path": ch["path"],
                    "start_line": ch["start_line"],
                    "end_line": ch["end_line"],
                    "symbols": ch.get("symbols", []),
                    "preview": preview,
                    "cos_768": 0.0,
                    "rrf_score": round(score, 6),
                }
            )
        return {"gallery_ms": 0.0, "bm25_ms": round(bm25_ms, 4), "rerank_ms": 0.0, "results": results}

    def search_with_vector(
        self,
        query: str,
        q768: np.ndarray,
        *,
        k: int = 8,
        namespace: str = "all",
        exclude_tests: bool = False,
    ) -> dict[str, Any]:
        """Search using a precomputed 768D query vector (enables single-encode multi-root + multimodal fan-out)."""
        assert self.gallery is not None and self.emb768 is not None
        q256 = q768[:256]
        namespaces = NAMESPACES if namespace == "all" else (namespace,)
        dense_cands: list[tuple[float, int]] = []
        gallery_ms = 0.0
        for ns in namespaces:
            res = self.gallery.search(ns, q256, k=max(32, k * 4))
            gallery_ms += float(res["gpu_ms"])
            for cid, sc in zip(res["ids"], res["scores"], strict=True):
                cid_i = int(cid)
                if self.meta_store is not None:
                    if cid_i not in self.tombstoned_ids:
                        dense_cands.append((float(sc), cid_i))
                elif cid_i in self.chunks:
                    dense_cands.append((float(sc), cid_i))
        dense_cands.sort(key=lambda x: (-x[0], x[1]))

        t_bm = time.perf_counter()
        if self.meta_store is not None:
            bm_hits = [
                (int(cid), sc)
                for cid, sc in self.meta_store.search_bm25(query, k=max(32, k * 4), namespace=namespace)
                if int(cid) not in self.tombstoned_ids
            ]
        else:
            assert self.bm25 is not None
            bm_hits = [
                (int(cid), sc)
                for cid, sc in self.bm25.search(query, k=max(32, k * 4))
                if int(cid) in self.chunks and (namespace == "all" or self.chunks[int(cid)]["namespace"] == namespace)
            ]
        bm25_ms = (time.perf_counter() - t_bm) * 1000.0

        rrf: dict[int, float] = defaultdict(float)
        for rank, (_, cid) in enumerate(dense_cands[:64], 1):
            rrf[cid] += 1.0 / (60.0 + rank)
        for rank, (cid, _) in enumerate(bm_hits[:64], 1):
            rrf[cid] += 0.85 / (60.0 + rank)

        wants_tests = _query_wants_tests(query)
        wants_routes = _query_wants_routes(query)
        wants_docs = _query_wants_docs(query)
        q_path_toks = _query_path_tokens(query)
        candidates = sorted(rrf, key=rrf.__getitem__, reverse=True)
        pool_limit = max(k * 4, 48) if exclude_tests else max(k * 3, 24)
        chunk_map = self._get_chunks_map(candidates[:pool_limit])
        candidates = [cid for cid in candidates[:pool_limit] if cid in chunk_map]
        if exclude_tests:
            candidates = [cid for cid in candidates if not _is_test_path(chunk_map[cid]["path"])]
        top_pool = candidates[: max(k * 3, 24)]
        t_rerank = time.perf_counter()
        results: list[dict[str, Any]] = []
        if top_pool:
            mat768 = self._fetch_emb768(top_pool)
            norms = np.maximum(np.linalg.norm(mat768, axis=1), 1e-12)
            cos768 = (mat768 @ q768) / norms
            ranked_rows: list[tuple[float, float, int]] = []
            for cid, c768 in zip(top_pool, cos768, strict=True):
                ch = chunk_map[cid]
                score = rrf[cid] + 0.015 * float(c768)
                if q_path_toks:
                    overlap = len(q_path_toks.intersection(self._chunk_path_tokens(cid, ch)))
                    if overlap:
                        score += min(0.0135, 0.0045 * overlap)
                if not wants_tests and _is_test_path(ch["path"]):
                    score *= 0.72
                if not wants_routes and _is_route_path(ch["path"]):
                    score *= 0.90
                if namespace == "all" and not wants_docs and ch["namespace"] == "doc":
                    score *= 0.86
                ranked_rows.append((score, float(c768), cid))
            scored = sorted(ranked_rows, key=lambda x: (-x[0], x[2]))[:k]
            for score, c768, cid in scored:
                ch = chunk_map[cid]
                preview = ch["preview"]
                if ch["namespace"] == "image":
                    preview = _human_image_preview(
                        ch["path"], ch.get("width"), ch.get("height"), ch.get("format"), ch.get("size")
                    )
                item: dict[str, Any] = {
                    "root": self.root_name,
                    "id": cid,
                    "namespace": ch["namespace"],
                    "path": ch["path"],
                    "start_line": ch["start_line"],
                    "end_line": ch["end_line"],
                    "symbols": ch.get("symbols", []),
                    "preview": preview,
                    "cos_768": round(c768, 4),
                    "rrf_score": round(score, 6),
                }
                if ch["namespace"] == "image":
                    item["width"] = ch.get("width")
                    item["height"] = ch.get("height")
                    item["format"] = ch.get("format")
                    item["size"] = ch.get("size")
                results.append(item)
        rerank_ms = (time.perf_counter() - t_rerank) * 1000.0
        return {
            "gallery_ms": round(gallery_ms, 4),
            "bm25_ms": round(bm25_ms, 4),
            "rerank_ms": round(rerank_ms, 4),
            "results": results,
        }

    def search(
        self,
        query: str,
        *,
        k: int = 8,
        namespace: str = "all",
        exclude_tests: bool = False,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        assert self.embedder is not None and self.gallery is not None
        q_vecs, enc_meta = self.embedder.encode([query], dim=768, task_prefix="task: search result | query: ")
        sub = self.search_with_vector(query, q_vecs[0], k=k, namespace=namespace, exclude_tests=exclude_tests)
        return {
            "query": query,
            "backend": enc_meta.get("backend"),
            "gallery_backend": self.gallery.stats()["backend"],
            "timings_ms": {
                "encode_ms": enc_meta.get("encode_ms", 0.0),
                "gallery_ms": sub["gallery_ms"],
                "bm25_ms": sub["bm25_ms"],
                "rerank_ms": sub["rerank_ms"],
                "total_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            },
            "results": sub["results"],
        }

    def close(self) -> None:
        if self.gallery is not None:
            self.gallery.close()
        if self.meta_store is not None:
            self.meta_store.close()
        if self._owns_embedder and self.embedder is not None:
            self.embedder.close()

    def __enter__(self) -> HybridSemanticEngine:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
