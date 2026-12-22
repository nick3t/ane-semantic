"""RepoPrompt-style whole-repo context packet builder (zero-LLM, pure stdlib + rg).

Given primary AST-complete retrieval spans for a task, builds a structured single-shot
context packet containing:
  1. Focused ASCII repo tree (`[PRIMARY]`, `[DEP]`, `[TEST]`)
  2. Full AST-complete primary source slices (provided by hybrid ANE + BM25 + rg retrieval)
  3. 1-hop dependency codemaps (signatures, structs, classes, traits, interfaces, types — zero bodies!)
  4. Covering test files + native runnable `ane-semantic verify -- <cmd>` command

Supports Python, TypeScript/JavaScript, Rust, Go, and C/C++/Objective-C/Metal with zero
external parser dependencies so cold/warm latency stays well under 400 ms.
"""

from __future__ import annotations

import ast
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as _xml_escape

from .coding_loop import (
    _CPP_EXTS,
    _CPP_INCLUDE_RE,
    _TS_IMPORT_FROM_RE,
    _TS_JS_EXTS,
    _TS_REEXPORT_NAMED_RE,
    _TS_REEXPORT_STAR_RE,
    _TS_REQUIRE_RE,
    _build_targeted_test_cmd,
    _follow_init_reexport,
    _follow_ts_barrel,
    _module_to_rel_path,
    _resolve_ts_specifier,
    _sanitize_brace_lines,
    is_test_path,
)
from .engine import DEF_RE
from .roots import SKIP_DIRS, is_blocked_path

_PY_EXTS = frozenset({".py", ".pyi"})
_RUST_EXTS = frozenset({".rs"})
_GO_EXTS = frozenset({".go"})
_OBJC_METAL_EXTS = frozenset({".m", ".mm", ".metal"})
_C_FAMILY_EXTS = _CPP_EXTS | _OBJC_METAL_EXTS
_HEADER_EXTS = frozenset({".h", ".hpp", ".hh", ".hxx"})
_C_IMPL_EXTS = frozenset({".c", ".cc", ".cpp", ".cxx", ".m", ".mm"})

_GENERIC_SYMS = frozenset(
    {
        "main",
        "init",
        "__init__",
        "__repr__",
        "__str__",
        "__len__",
        "__iter__",
        "__enter__",
        "__exit__",
        "run",
        "get",
        "set",
        "add",
        "pop",
        "put",
        "new",
        "open",
        "read",
        "write",
        "close",
        "start",
        "stop",
        "load",
        "save",
        "parse",
        "build",
        "check",
        "reset",
        "clear",
        "clone",
        "default",
        "from",
        "into",
        "status",
        "config",
        "handle",
        "update",
        "delete",
        "remove",
        "create",
        "render",
        "format",
        "encode",
        "decode",
        "search",
        "index",
        "value",
        "error",
        "print",
        "debug",
        "setup",
        "teardown",
        "helper",
        "buffer",
        "stream",
        "client",
        "server",
        "reader",
        "writer",
        "header",
        "headers",
        "parser",
        "result",
        "output",
        "input",
        "state",
        "token",
        "tokens",
        "event",
        "events",
        "cache",
        "items",
        "bytes",
        "string",
        "count",
        "length",
        "offset",
        "target",
        "source",
        "parent",
        "child",
        "entry",
        "frame",
        "packet",
        "block",
        "chunk",
        "layer",
        "model",
        "graph",
        "context",
        "options",
        "params",
        "flags",
        "utils",
        "common",
        "types",
        "errors",
        "logger",
        "handler",
        "manager",
        "service",
        "worker",
        "runner",
        "driver",
        "engine",
        "module",
        "plugin",
        "system",
        "memory",
        "alloc",
        "table",
        "queue",
        "stack",
        "mutex",
        "timer",
        "clock",
        "socket",
        "channel",
        "message",
        "request",
        "response",
        "session",
        "payload",
        "version",
        "schema",
        "record",
        "field",
        "fields",
        "method",
        "object",
        "window",
        "layout",
        "String",
        "Error",
        "Result",
        "Option",
    }
)

_OBJC_IMPORT_RE = re.compile(r'^\s*#\s*(?:include|import)\s+"([^"]+)"', re.M)
_RUST_MOD_RE = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*;", re.M)
_RUST_ANY_USE_RE = re.compile(r"\buse\s+([A-Za-z_][A-Za-z0-9_]*)::([A-Za-z0-9_:,\s{}*]+);", re.S)
_CARGO_PKG_NAME_RE = re.compile(r'^\s*name\s*=\s*"([^"]+)"', re.M)
_GO_MOD_NAME_RE = re.compile(r"^\s*module\s+(\S+)", re.M)
_GO_IMPORT_SINGLE_RE = re.compile(r'^\s*import\s+(?:[A-Za-z_][A-Za-z0-9_]*\s+)?"([^"]+)"', re.M)
_GO_IMPORT_BLOCK_RE = re.compile(r"import\s*\((.*?)\)", re.S)
_GO_QUOTED_RE = re.compile(r'"([^"]+)"')
_TS_EXPORT_DECL_RE = re.compile(
    r"^\s*(?:export\s+)?(?:default\s+)?(?:declare\s+)?(?:abstract\s+)?"
    r"(?:(interface|type|enum|class)\s+([A-Za-z_$][A-Za-z0-9_$]*)|"
    r"(?:async\s+)?function\s*\*?\s*([A-Za-z_$][A-Za-z0-9_$]*)|"
    r"(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*(?::[^=]+)?=\s*(?:async\s+)?(?:\([^)]*\)|[A-Za-z_$][A-Za-z0-9_$]*)\s*(?::[^=]+)?=>|"
    r"const\s+([A-Z][A-Z0-9_]{2,})\s*(?::[^=]+)?=)"
)
_TS_CLASS_MEMBER_RE = re.compile(
    r"^\s*(?:public\s+|private\s+|protected\s+|readonly\s+|static\s+|abstract\s+|override\s+|async\s+|get\s+|set\s+)*"
    r"(?!if\b|for\b|while\b|switch\b|catch\b|return\b|new\b|else\b)"
    r"([A-Za-z_$#][A-Za-z0-9_$]*)\s*(?:<[^>]+>)?\s*\("
)
_TS_CLASS_FIELD_RE = re.compile(
    r"^\s*(?:public\s+|private\s+|protected\s+|readonly\s+|static\s+)*"
    r"([A-Za-z_$#][A-Za-z0-9_$]*)\??\s*:\s*[^=;{]+(?:=[^;{]+)?;"
)
_RUST_ITEM_RE = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:unsafe\s+)?(?:async\s+)?(?:const\s+|extern\s+(?:\"[^\"]+\"\s+)?)?"
    r"(fn|struct|enum|trait|impl|type|mod|const|static)\b"
)
_GO_ITEM_RE = re.compile(r"^\s*(package|type|func)\b")
_C_STRUCT_RE = re.compile(
    r"^\s*(?:typedef\s+)?(?:template\s*<[^>]*>\s*)?"
    r"(?:struct|class|enum(?:\s+class)?|union)\s+(?:(?:LLAMA_API|GGML_API|GGML_BACKEND_API|__attribute__\([^)]*\))\s+)*"
    r"([A-Za-z_][A-Za-z0-9_:]*)"
)
_C_NAMESPACE_RE = re.compile(r'^\s*(?:namespace(?:\s+[A-Za-z_][A-Za-z0-9_:]*)?|extern\s+"C(?:\+\+)?"\s*)\s*\{')
_C_SKIP_DEFINE_NAMES = frozenset({"LLAMA_API", "GGML_API", "GGML_BACKEND_API", "GGML_CALL", "JSON_ASSERT"})
_C_USING_TYPEDEF_RE = re.compile(r"^\s*(?:using\s+[A-Za-z_][A-Za-z0-9_]*\s*=|typedef\s+(?!struct\b|enum\b|union\b)[^;]+;)")
_C_FN_RE = re.compile(
    r"^\s*(?:template\s*<[^>]*>\s*)?"
    r"(?:(?:LLAMA_API|GGML_API|GGML_BACKEND_API|GGML_CALL|static|inline|extern|virtual|constexpr|consteval|explicit|friend|__device__|__global__|kernel|device|constant|threadgroup)\s+)*"
    r"(?:const\s+|unsigned\s+|signed\s+|struct\s+|enum\s+|typename\s+|auto\s+)*"
    r"[A-Za-z_~][A-Za-z0-9_:<>*&\s]{0,64}\b([A-Za-z_~][A-Za-z0-9_:~]*)\s*\("
)
_C_DEFINE_CONST_RE = re.compile(r"^\s*#\s*define\s+([A-Z][A-Z0-9_]{3,})\s+(\S.{0,48})")
_C_CONTROL_KW = frozenset({"if", "for", "while", "switch", "catch", "return", "else", "do", "sizeof", "alignof", "decltype"})
_OBJC_DECL_RE = re.compile(r"^\s*(?:@interface|@protocol|@implementation|[-+]\s*\([^)]+\)\s*[A-Za-z_])")
_REF_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{3,}\b")
_REF_STOPWORDS = frozenset(
    {
        "self",
        "None",
        "True",
        "False",
        "true",
        "false",
        "nullptr",
        "NULL",
        "this",
        "that",
        "from",
        "import",
        "return",
        "yield",
        "pass",
        "break",
        "continue",
        "else",
        "elif",
        "while",
        "switch",
        "case",
        "default",
        "const",
        "static",
        "inline",
        "extern",
        "virtual",
        "override",
        "struct",
        "class",
        "enum",
        "union",
        "typedef",
        "using",
        "namespace",
        "template",
        "typename",
        "auto",
        "void",
        "bool",
        "char",
        "short",
        "long",
        "float",
        "double",
        "signed",
        "unsigned",
        "size_t",
        "ssize_t",
        "int8_t",
        "int16_t",
        "int32_t",
        "int64_t",
        "uint8_t",
        "uint16_t",
        "uint32_t",
        "uint64_t",
        "string",
        "vector",
        "dict",
        "list",
        "tuple",
        "bytes",
        "object",
        "async",
        "await",
        "function",
        "interface",
        "export",
        "public",
        "private",
        "protected",
        "readonly",
        "trait",
        "impl",
        "match",
        "where",
        "crate",
        "super",
        "func",
        "package",
        "defer",
        "range",
        "chan",
        "make",
        "append",
        "error",
        "String",
        "Option",
        "Result",
        "Promise",
        "Array",
        "Record",
        "Path",
    }
)


def extract_referenced_identifiers(
    primary_span_texts: dict[str, str],
    *,
    query_texts: list[str] | None = None,
    max_idents: int = 240,
) -> set[str]:
    """Extract high-signal code identifiers referenced inside primary spans (and optional queries)."""
    counts: dict[str, int] = {}
    for body in primary_span_texts.values():
        for raw_ln in body.splitlines():
            # Strip leading `123: ` line number prefix if present
            code_ln = raw_ln.split(": ", 1)[1] if ": " in raw_ln[:10] and raw_ln.split(": ", 1)[0].strip().isdigit() else raw_ln
            # Strip simple `//` or `#` comments
            if "//" in code_ln and "://" not in code_ln:
                code_ln = code_ln.split("//", 1)[0]
            for ident in _REF_IDENT_RE.findall(code_ln):
                if ident in _REF_STOPWORDS or ident in _GENERIC_SYMS:
                    continue
                counts[ident] = counts.get(ident, 0) + 1
    for q in query_texts or []:
        for ident in _REF_IDENT_RE.findall(q):
            if ("_" in ident or any(c.isupper() for c in ident[1:])) and ident not in _REF_STOPWORDS:
                counts[ident] = counts.get(ident, 0) + 2
    # Favor identifiers with underscores or CamelCase (API symbols) and higher frequency
    ranked = sorted(
        counts.items(),
        key=lambda kv: (-(1 if ("_" in kv[0] or any(c.isupper() for c in kv[0][1:])) else 0), -kv[1], -len(kv[0]), kv[0]),
    )
    return {k for k, _ in ranked[:max_idents]}


@dataclass
class CodemapResult:
    rel_path: str
    language: str
    total_lines: int
    symbol_count: int
    lines: list[str]
    text: str


@dataclass
class DependencyEntry:
    rel_path: str
    reasons: list[str] = field(default_factory=list)
    score: float = 0.0
    used_in_primary_span: bool = False
    is_header_pair: bool = False


@dataclass
class CoveringTest:
    rel_path: str
    matched_symbols: list[str] = field(default_factory=list)
    hit_count: int = 0


@dataclass
class DependencyGraph:
    deps: list[DependencyEntry]
    tests: list[CoveringTest]
    verify_cmd: str | None
    primary_symbols: list[str]
    elapsed_ms: float


def _detect_language(rel_path: str) -> str:
    ext = Path(rel_path).suffix.lower()
    if ext in _PY_EXTS:
        return "python"
    if ext in _TS_JS_EXTS:
        return "ts" if ext in (".ts", ".tsx") else "js"
    if ext in _RUST_EXTS:
        return "rust"
    if ext in _GO_EXTS:
        return "go"
    if ext in _C_FAMILY_EXTS:
        if ext == ".metal":
            return "metal"
        if ext in (".m", ".mm"):
            return "objc"
        return "cpp" if ext in (".cc", ".cpp", ".cxx", ".hpp", ".hh", ".hxx") else "c"
    return ext.lstrip(".") or "text"


def _compact_ws(text: str, max_len: int = 140) -> str:
    s = " ".join(text.split())
    if len(s) > max_len:
        return s[: max_len - 3].rstrip() + "..."
    return s


def _collect_signature_until(
    lines: list[str],
    start_idx: int,
    *,
    stop_chars: str = "{;",
    max_join_lines: int = 6,
) -> tuple[str, int]:
    """Join a multi-line signature starting at `start_idx` until an opening `{` or `;` (outside parens)."""
    parts: list[str] = []
    paren_depth = 0
    end_idx = start_idx
    limit = min(len(lines), start_idx + max_join_lines)
    for idx in range(start_idx, limit):
        raw = lines[idx].strip()
        if not raw:
            break
        # Strip trailing single-line comment outside strings naively
        code_part = raw.split("//", 1)[0].rstrip() if "//" in raw and "://" not in raw else raw
        end_idx = idx
        hit_stop = False
        buf: list[str] = []
        for ch in code_part:
            if ch == "(":
                paren_depth += 1
            elif ch == ")" and paren_depth > 0:
                paren_depth -= 1
            if paren_depth == 0 and ch in stop_chars:
                if ch == ";":
                    buf.append(";")
                hit_stop = True
                break
            buf.append(ch)
        seg = "".join(buf).strip()
        if seg:
            parts.append(seg)
        if hit_stop:
            break
    sig = _compact_ws(" ".join(parts), max_len=150)
    return sig, end_idx


def _extract_python_codemap(lines: list[str], *, max_entries: int = 48) -> tuple[list[str], int]:
    src = "\n".join(lines)
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return _extract_generic_codemap(lines, max_entries=max_entries)

    out: list[str] = []
    sym_count = 0

    mod_doc = ast.get_docstring(tree, clean=True)
    if mod_doc:
        first_line = mod_doc.splitlines()[0].strip()
        if first_line:
            out.append(f'L1: """{_compact_ws(first_line, 110)}"""')

    const_count = 0

    def _fmt_args(args: ast.arguments) -> str:
        try:
            return ast.unparse(args)
        except Exception:
            return "..."

    def _fmt_func(node: ast.FunctionDef | ast.AsyncFunctionDef, indent: str = "") -> str:
        prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
        decs: list[str] = []
        for d in node.decorator_list:
            try:
                ds = ast.unparse(d)
            except Exception:
                continue
            if ds in ("property", "staticmethod", "classmethod", "abstractmethod") or ds.startswith("dataclass"):
                decs.append(f"@{ds}")
        dec_prefix = f"{' '.join(decs)} " if decs else ""
        ret = ""
        if node.returns is not None:
            try:
                ret = f" -> {ast.unparse(node.returns)}"
            except Exception:
                ret = ""
        sig = f"{dec_prefix}{prefix} {node.name}({_fmt_args(node.args)}){ret}"
        return f"L{node.lineno}: {indent}{_compact_ws(sig, 145)}"

    for node in tree.body:
        if len(out) >= max_entries:
            break
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.append(_fmt_func(node))
            sym_count += 1
        elif isinstance(node, ast.ClassDef):
            bases = []
            for b in node.bases:
                try:
                    bases.append(ast.unparse(b))
                except Exception:
                    continue
            decs = []
            for d in node.decorator_list:
                try:
                    ds = ast.unparse(d)
                except Exception:
                    continue
                if "dataclass" in ds or ds in ("final", "runtime_checkable"):
                    decs.append(f"@{ds}")
            dec_s = f"{' '.join(decs)} " if decs else ""
            base_s = f"({', '.join(bases)})" if bases else ""
            out.append(f"L{node.lineno}: {dec_s}class {node.name}{base_s}:")
            sym_count += 1
            cls_doc = ast.get_docstring(node, clean=True)
            if cls_doc and len(out) < max_entries:
                fl = cls_doc.splitlines()[0].strip()
                if fl:
                    out.append(f'    """{_compact_ws(fl, 100)}"""')
            field_shown = 0
            for item in node.body:
                if len(out) >= max_entries:
                    break
                if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    if field_shown < 8:
                        try:
                            ann = ast.unparse(item.annotation)
                            out.append(f"L{item.lineno}:   {item.target.id}: {_compact_ws(ann, 60)}")
                            field_shown += 1
                        except Exception:
                            pass
                elif isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    out.append(_fmt_func(item, indent="  "))
                    sym_count += 1
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            nm = node.target.id
            if (nm.isupper() or nm.endswith("Type") or nm.endswith("Alias")) and const_count < 8:
                try:
                    ann = ast.unparse(node.annotation)
                    out.append(f"L{node.lineno}: {nm}: {_compact_ws(ann, 70)}")
                    const_count += 1
                    sym_count += 1
                except Exception:
                    pass
        elif isinstance(node, ast.Assign) and const_count < 8:
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id.isupper() and len(tgt.id) >= 3:
                    try:
                        val = ast.unparse(node.value)
                    except Exception:
                        val = "..."
                    out.append(f"L{node.lineno}: {tgt.id} = {_compact_ws(val, 60)}")
                    const_count += 1
                    sym_count += 1
                    break

    total_defs = sum(
        1
        for n in ast.walk(tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    )
    return out, max(sym_count, total_defs)


def _extract_ts_codemap(lines: list[str], *, max_entries: int = 56) -> tuple[list[str], int]:
    san = _sanitize_brace_lines(lines)
    out: list[str] = []
    sym_count = 0
    depth = 0
    in_class_depth: int | None = None
    in_iface_depth: int | None = None
    iface_members = 0
    idx = 0
    n = len(lines)

    while idx < n:
        raw = lines[idx]
        stripped = raw.strip()
        clean = san[idx]
        prev_depth = depth
        opens = clean.count("{")
        closes = clean.count("}")
        next_depth = max(0, depth + opens - closes)

        if in_class_depth is not None and prev_depth < in_class_depth:
            in_class_depth = None
        if in_iface_depth is not None and prev_depth < in_iface_depth:
            in_iface_depth = None
            iface_members = 0

        if not stripped or stripped.startswith(("//", "/*", "*")):
            depth = next_depth
            idx += 1
            continue

        if prev_depth == 0:
            m = _TS_EXPORT_DECL_RE.match(raw)
            if m:
                sym_count += 1
                if len(out) < max_entries:
                    kind = m.group(1) or ""
                    if kind in ("interface", "enum"):
                        sig, end_i = _collect_signature_until(lines, idx, stop_chars="{;", max_join_lines=3)
                        out.append(f"L{idx + 1}: {sig}")
                        if "{" in clean and next_depth > 0:
                            in_iface_depth = next_depth
                            iface_members = 0
                        elif end_i > idx:
                            for k in range(idx + 1, end_i + 1):
                                depth = max(0, depth + san[k].count("{") - san[k].count("}"))
                            if depth > 0:
                                in_iface_depth = depth
                                iface_members = 0
                            idx = end_i + 1
                            continue
                    elif kind == "class":
                        sig, _ = _collect_signature_until(lines, idx, stop_chars="{", max_join_lines=3)
                        out.append(f"L{idx + 1}: {sig}")
                        if next_depth > 0:
                            in_class_depth = next_depth
                    elif kind == "type":
                        sig, _ = _collect_signature_until(lines, idx, stop_chars=";", max_join_lines=4)
                        out.append(f"L{idx + 1}: {sig}")
                        if "{" in clean and next_depth > 0:
                            in_iface_depth = next_depth
                            iface_members = 0
                    else:
                        sig, _ = _collect_signature_until(lines, idx, stop_chars="{;", max_join_lines=5)
                        out.append(f"L{idx + 1}: {sig}")
        elif in_iface_depth is not None and prev_depth == in_iface_depth:
            if not stripped.startswith("}") and iface_members < 10 and len(out) < max_entries:
                out.append(f"L{idx + 1}:   {_compact_ws(stripped, 120)}")
                iface_members += 1
        elif in_class_depth is not None and prev_depth == in_class_depth:
            if not stripped.startswith("}"):
                if _TS_CLASS_MEMBER_RE.match(raw):
                    sym_count += 1
                    if len(out) < max_entries:
                        sig, _ = _collect_signature_until(lines, idx, stop_chars="{;", max_join_lines=4)
                        out.append(f"L{idx + 1}:   {sig}")
                elif _TS_CLASS_FIELD_RE.match(raw) and len(out) < max_entries:
                    out.append(f"L{idx + 1}:   {_compact_ws(stripped, 120)}")

        depth = next_depth
        idx += 1

    return out, sym_count


def _extract_rust_codemap(lines: list[str], *, max_entries: int = 56, is_test_file: bool = False) -> tuple[list[str], int]:
    san = _sanitize_brace_lines(lines)
    out: list[str] = []
    sym_count = 0
    depth = 0
    container_kind: str | None = None
    container_depth: int | None = None
    member_count = 0

    for idx, raw in enumerate(lines):
        stripped = raw.strip()
        if not is_test_file and depth == 0 and re.match(r"^\s*(?:#\[cfg\(test\)\]|mod\s+tests\b)", raw):
            break
        clean = san[idx]
        prev_depth = depth
        next_depth = max(0, depth + clean.count("{") - clean.count("}"))

        if container_depth is not None and prev_depth < container_depth:
            container_kind = None
            container_depth = None
            member_count = 0

        if not stripped or stripped.startswith(("//", "/*", "*", "#[")):
            depth = next_depth
            continue

        if prev_depth == 0:
            m = _RUST_ITEM_RE.match(raw)
            if m:
                kw = m.group(1)
                sym_count += 1
                if len(out) < max_entries:
                    sig, _ = _collect_signature_until(lines, idx, stop_chars="{;", max_join_lines=5)
                    out.append(f"L{idx + 1}: {sig}")
                if kw in ("struct", "enum", "trait", "impl") and next_depth > 0:
                    container_kind = kw
                    container_depth = next_depth
                    member_count = 0
        elif container_depth is not None and prev_depth == container_depth and not stripped.startswith("}"):
            if container_kind in ("struct", "enum"):
                if member_count < 12 and len(out) < max_entries:
                    out.append(f"L{idx + 1}:   {_compact_ws(stripped, 120)}")
                    member_count += 1
            elif container_kind in ("trait", "impl"):
                m_inner = _RUST_ITEM_RE.match(raw)
                if m_inner and m_inner.group(1) in ("fn", "type", "const"):
                    sym_count += 1
                    if len(out) < max_entries:
                        sig, _ = _collect_signature_until(lines, idx, stop_chars="{;", max_join_lines=5)
                        out.append(f"L{idx + 1}:   {sig}")

        depth = next_depth

    return out, sym_count


def _extract_go_codemap(lines: list[str], *, max_entries: int = 56) -> tuple[list[str], int]:
    san = _sanitize_brace_lines(lines)
    out: list[str] = []
    sym_count = 0
    depth = 0
    in_type_depth: int | None = None
    type_members = 0

    for idx, raw in enumerate(lines):
        stripped = raw.strip()
        clean = san[idx]
        prev_depth = depth
        next_depth = max(0, depth + clean.count("{") - clean.count("}"))

        if in_type_depth is not None and prev_depth < in_type_depth:
            in_type_depth = None
            type_members = 0

        if not stripped or stripped.startswith(("//", "/*", "*")):
            depth = next_depth
            continue

        if prev_depth == 0:
            m = _GO_ITEM_RE.match(raw)
            if m:
                kw = m.group(1)
                if kw == "package":
                    if len(out) < max_entries:
                        out.append(f"L{idx + 1}: {_compact_ws(stripped, 80)}")
                elif kw == "type":
                    sym_count += 1
                    if len(out) < max_entries:
                        sig, _ = _collect_signature_until(lines, idx, stop_chars="{", max_join_lines=2)
                        out.append(f"L{idx + 1}: {sig}")
                    if "{" in clean and next_depth > 0:
                        in_type_depth = next_depth
                        type_members = 0
                elif kw == "func":
                    sym_count += 1
                    if len(out) < max_entries:
                        sig, _ = _collect_signature_until(lines, idx, stop_chars="{", max_join_lines=4)
                        out.append(f"L{idx + 1}: {sig}")
        elif in_type_depth is not None and prev_depth == in_type_depth and not stripped.startswith("}"):
            if type_members < 12 and len(out) < max_entries:
                out.append(f"L{idx + 1}:   {_compact_ws(stripped, 120)}")
                type_members += 1

        depth = next_depth

    return out, sym_count


def _extract_c_family_codemap(lines: list[str], *, max_entries: int = 64) -> tuple[list[str], int]:
    san = _sanitize_brace_lines(lines)
    out: list[str] = []
    sym_count = 0
    depth = 0
    ns_depths: list[int] = []
    record_depth: int | None = None
    record_members = 0
    define_count = 0

    for idx, raw in enumerate(lines):
        stripped = raw.strip()
        clean = san[idx]
        prev_depth = depth
        next_depth = max(0, depth + clean.count("{") - clean.count("}"))

        while ns_depths and prev_depth < ns_depths[-1]:
            ns_depths.pop()
        if record_depth is not None and prev_depth < record_depth:
            record_depth = None
            record_members = 0

        eff_top = ns_depths[-1] if ns_depths else 0

        if not stripped or stripped.startswith(("//", "/*", "*")):
            depth = next_depth
            continue

        # Capture notable `#define CONST VALUE` (skip include guards and export-visibility macros)
        if stripped.startswith("#"):
            m_def = _C_DEFINE_CONST_RE.match(raw)
            if (
                m_def
                and not m_def.group(1).endswith(("_H", "_HPP", "_H_"))
                and m_def.group(1) not in _C_SKIP_DEFINE_NAMES
                and define_count < 4
            ):
                if len(out) < max_entries:
                    out.append(f"L{idx + 1}: #define {m_def.group(1)} {_compact_ws(m_def.group(2), 50)}")
                    define_count += 1
                    sym_count += 1
            depth = next_depth
            continue

        if prev_depth == eff_top:
            if _C_NAMESPACE_RE.match(raw):
                if next_depth > prev_depth:
                    ns_depths.append(next_depth)
                depth = next_depth
                continue
            if _OBJC_DECL_RE.match(raw):
                sym_count += 1
                if len(out) < max_entries:
                    sig, _ = _collect_signature_until(lines, idx, stop_chars="{;", max_join_lines=3)
                    out.append(f"L{idx + 1}: {sig}")
                depth = next_depth
                continue
            m_st = _C_STRUCT_RE.match(raw)
            if m_st and not stripped.endswith(";") or (m_st and "{" in clean):
                sym_count += 1
                if len(out) < max_entries:
                    sig, _ = _collect_signature_until(lines, idx, stop_chars="{;", max_join_lines=3)
                    out.append(f"L{idx + 1}: {sig}")
                if next_depth > prev_depth:
                    record_depth = next_depth
                    record_members = 0
                depth = next_depth
                continue
            if _C_USING_TYPEDEF_RE.match(raw):
                sym_count += 1
                if len(out) < max_entries:
                    out.append(f"L{idx + 1}: {_compact_ws(stripped, 130)}")
                depth = next_depth
                continue
            m_fn = _C_FN_RE.match(raw)
            if m_fn:
                fn_name = m_fn.group(1).split("::")[-1]
                if fn_name not in _C_CONTROL_KW and not stripped.startswith(("return ", "delete ", "throw ")):
                    sig, end_i = _collect_signature_until(lines, idx, stop_chars="{;", max_join_lines=5)
                    # Reject macro invocations or call statements lacking a return/param signature
                    if "(" in sig and (")" in sig or end_i > idx) and not re.match(r"^[A-Z0-9_]+\s*\(", stripped):
                        sym_count += 1
                        if len(out) < max_entries:
                            out.append(f"L{idx + 1}: {sig}")
        elif record_depth is not None and prev_depth == record_depth and not stripped.startswith("}"):
            if stripped.startswith((":", ",")):
                # Skip multi-line C++ constructor member-initializer list continuations
                depth = next_depth
                continue
            if stripped in ("public:", "private:", "protected:"):
                if record_members < 14 and len(out) < max_entries:
                    out.append(f"L{idx + 1}:  {stripped}")
            elif record_members < 14 and len(out) < max_entries:
                if "(" in clean and not stripped.startswith(("if ", "for ", "while ", "return ")):
                    sig, _ = _collect_signature_until(lines, idx, stop_chars="{;", max_join_lines=3)
                    # Strip C++ constructor member-initializer list (`Foo(x) : a(x), b(y)`) without breaking `std::string`
                    sig = re.sub(r"\)\s*:(?!:).*$", ")", sig)
                    out.append(f"L{idx + 1}:   {sig}")
                    sym_count += 1
                    record_members += 1
                elif stripped.endswith(";") or stripped.endswith(","):
                    out.append(f"L{idx + 1}:   {_compact_ws(stripped, 120)}")
                    record_members += 1

        depth = next_depth

    return out, sym_count


def _extract_generic_codemap(lines: list[str], *, max_entries: int = 40) -> tuple[list[str], int]:
    out: list[str] = []
    sym_count = 0
    for idx, raw in enumerate(lines, 1):
        if DEF_RE.match(raw):
            sym_count += 1
            if len(out) < max_entries:
                out.append(f"L{idx}: {_compact_ws(raw, 130)}")
    return out, sym_count


def _is_codemap_child_line(line: str) -> bool:
    if line.startswith("    "):
        return True
    if ":   " in line[:12] or ":  " in line[:12]:
        prefix = line.split(":", 1)[0]
        if prefix.startswith("L") and prefix[1:].isdigit():
            return True
    return False


def _prioritize_codemap_lines(
    cm_lines: list[str],
    priority_symbols: set[str] | frozenset[str] | None,
    *,
    max_entries: int,
    max_chars: int,
) -> tuple[list[str], int]:
    """When a codemap would truncate, float declarations matching `priority_symbols` to the top first."""
    total_chars = sum(len(ln) + 1 for ln in cm_lines)
    # If the entire codemap fits cleanly without truncation, keep pure natural source order!
    if not priority_symbols or (len(cm_lines) <= max_entries and total_chars <= max_chars):
        kept: list[str] = []
        used = 0
        for ln in cm_lines[:max_entries]:
            if used + len(ln) + 1 > max_chars:
                break
            kept.append(ln)
            used += len(ln) + 1
        omitted = len(cm_lines) - len(kept)
        if omitted > 0:
            kept.append(f"... ({omitted} more codemap lines omitted)")
        return kept, 0

    # Group into logical declaration blocks: (header_line, [child_lines...])
    groups: list[tuple[str, list[str]]] = []
    for ln in cm_lines:
        if _is_codemap_child_line(ln) and groups:
            groups[-1][1].append(ln)
        else:
            groups.append((ln, []))

    def _line_hits(ln: str) -> int:
        # Ignore leading `L123:` token when matching identifiers
        body = ln.split(":", 1)[1] if ln.startswith("L") and ":" in ln[:12] else ln
        return sum(1 for tok in set(_REF_IDENT_RE.findall(body)) if tok in priority_symbols)

    matched_blocks: list[list[str]] = []
    other_blocks: list[list[str]] = []
    ref_hits = 0

    for hdr, children in groups:
        hdr_h = _line_hits(hdr)
        matched_children = [c for c in children if _line_hits(c) > 0]
        if hdr_h > 0 or matched_children:
            ref_hits += 1
            if not children:
                matched_blocks.append([hdr])
            elif matched_children and len(children) > 6:
                # Large class/struct: show container header + directly referenced members (keep compact!)
                blk = [hdr, *matched_children[:12]]
                if len(children) > len(matched_children):
                    blk.append(f"    ... (+{len(children) - len(matched_children)} other members)")
                matched_blocks.append(blk)
            else:
                matched_blocks.append([hdr, *children[:12]])
        else:
            other_blocks.append([hdr, *children])

    if not matched_blocks:
        # No primary-referenced symbols matched -> standard top-down truncation
        kept = []
        used = 0
        for ln in cm_lines[:max_entries]:
            if used + len(ln) + 1 > max_chars:
                break
            kept.append(ln)
            used += len(ln) + 1
        omitted = len(cm_lines) - len(kept)
        if omitted > 0:
            kept.append(f"... ({omitted} more codemap lines omitted)")
        return kept, 0

    ordered: list[str] = ["# referenced by primary spans:"]
    for blk in matched_blocks:
        ordered.extend(blk)
    if other_blocks:
        ordered.append("# other file declarations:")
        for blk in other_blocks:
            ordered.extend(blk)

    kept = []
    used = 0
    for ln in ordered:
        if len(kept) >= max_entries or (used + len(ln) + 1 > max_chars and kept):
            break
        kept.append(ln)
        used += len(ln) + 1
    # Drop trailing section label if nothing fit under it
    if kept and kept[-1] == "# other file declarations:":
        kept.pop()
    omitted = max(0, len(cm_lines) - sum(1 for ln in kept if not ln.startswith("# ") and not ln.strip().startswith("... (+")))
    if omitted > 0:
        kept.append(f"... ({omitted} more codemap lines omitted)")
    return kept, ref_hits


def extract_codemap_from_text(
    rel_path: str,
    text: str,
    *,
    max_entries: int = 56,
    max_chars: int = 2800,
    priority_symbols: set[str] | frozenset[str] | None = None,
) -> CodemapResult:
    """Extract a body-free structural codemap (types, classes, structs, signatures) from source text.

    When `priority_symbols` is supplied and the file has more declarations than fit in the budget,
    declarations matching `priority_symbols` are emitted first before top-down outline fill.
    """
    lines = text.splitlines()
    lang = _detect_language(rel_path)
    scan_entries = max(max_entries, 600) if priority_symbols else max_entries
    if lang == "python":
        cm_lines, sym_count = _extract_python_codemap(lines, max_entries=scan_entries)
    elif lang in ("ts", "js"):
        cm_lines, sym_count = _extract_ts_codemap(lines, max_entries=scan_entries)
    elif lang == "rust":
        cm_lines, sym_count = _extract_rust_codemap(lines, max_entries=scan_entries, is_test_file=is_test_path(rel_path))
    elif lang == "go":
        cm_lines, sym_count = _extract_go_codemap(lines, max_entries=scan_entries)
    elif lang in ("c", "cpp", "objc", "metal"):
        cm_lines, sym_count = _extract_c_family_codemap(lines, max_entries=scan_entries)
    else:
        cm_lines, sym_count = _extract_generic_codemap(lines, max_entries=min(scan_entries, 400 if priority_symbols else 40))

    kept, _ref_hits = _prioritize_codemap_lines(
        cm_lines,
        priority_symbols,
        max_entries=max_entries,
        max_chars=max_chars,
    )

    return CodemapResult(
        rel_path=rel_path,
        language=lang,
        total_lines=len(lines),
        symbol_count=sym_count,
        lines=kept,
        text="\n".join(kept),
    )


def extract_file_codemap(
    root_dir: Path,
    rel_path: str,
    *,
    max_entries: int = 56,
    max_chars: int = 2800,
    priority_symbols: set[str] | frozenset[str] | None = None,
) -> CodemapResult | None:
    target = (root_dir / rel_path).resolve()
    if not target.is_file() or not target.is_relative_to(root_dir) or is_blocked_path(rel_path):
        return None
    try:
        text = target.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    return extract_codemap_from_text(
        rel_path,
        text,
        max_entries=max_entries,
        max_chars=max_chars,
        priority_symbols=priority_symbols,
    )


def _resolve_python_module(root_dir: Path, from_file: Path, module: str | None, level: int) -> str | None:
    """Resolve relative or package-absolute Python imports across both flat and `src/` layouts."""
    if level > 0:
        base = from_file.parent
        for _ in range(max(0, level - 1)):
            base = base.parent
        parts = [p for p in (module or "").split(".") if p]
        cand_py = base.joinpath(*parts).with_suffix(".py") if parts else base / "__init__.py"
        if cand_py.is_file() and cand_py.is_relative_to(root_dir):
            return str(cand_py.relative_to(root_dir))
        if parts:
            cand_init = base.joinpath(*parts, "__init__.py")
            if cand_init.is_file() and cand_init.is_relative_to(root_dir):
                return str(cand_init.relative_to(root_dir))
        return None

    if not module:
        return None
    rel = _module_to_rel_path(root_dir, module)
    if rel:
        return rel
    # Support `src/<pkg>/...` layout (very common in Python packages like ane-semantic)
    src_dir = root_dir / "src"
    if src_dir.is_dir():
        rel_src = _module_to_rel_path(src_dir, module)
        if rel_src:
            return str(Path("src") / rel_src)
    return None


def _extract_python_imports(
    root_dir: Path,
    rel_path: str,
    src: str,
    span_text: str,
) -> list[tuple[str, str, bool]]:
    target = (root_dir / rel_path).resolve()
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []
    found: dict[str, tuple[str, bool]] = {}

    def _add(dep_rel: str | None, local_names: list[str]) -> None:
        if not dep_rel or dep_rel == rel_path or is_test_path(dep_rel):
            return
        used = any(bool(re.search(rf"\b{re.escape(nm)}\b", span_text)) for nm in local_names if nm and nm != "*")
        prev = found.get(dep_rel)
        if prev is None or (used and not prev[1]):
            found[dep_rel] = (f"imported by {Path(rel_path).name}", used)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                dep = _resolve_python_module(root_dir, target, alias.name, 0)
                local_nm = (alias.asname or alias.name).split(".")[0]
                _add(dep, [local_nm, alias.name.split(".")[-1]])
        elif isinstance(node, ast.ImportFrom):
            local_names = [a.asname or a.name for a in node.names]
            dep = _resolve_python_module(root_dir, target, node.module, int(node.level or 0))
            if dep:
                if dep.endswith("__init__.py"):
                    followed_any = False
                    for alias in node.names:
                        f_rel = _follow_init_reexport(root_dir, dep, alias.name)
                        if not f_rel:
                            # Also check submodule inside that package directory
                            pkg_dir = (root_dir / dep).parent
                            sub_cand = pkg_dir / f"{alias.name}.py"
                            if sub_cand.is_file() and sub_cand.is_relative_to(root_dir):
                                f_rel = str(sub_cand.relative_to(root_dir))
                        if f_rel:
                            _add(f_rel, [alias.asname or alias.name])
                            followed_any = True
                    if not followed_any:
                        _add(dep, local_names)
                else:
                    _add(dep, local_names)
            elif node.level > 0 and not node.module:
                # `from . import foo, bar`
                for alias in node.names:
                    sub = _resolve_python_module(root_dir, target, alias.name, int(node.level))
                    _add(sub, [alias.asname or alias.name])
            elif node.module:
                for alias in node.names:
                    sub = _resolve_python_module(root_dir, target, f"{node.module}.{alias.name}", int(node.level or 0))
                    _add(sub, [alias.asname or alias.name])

    return [(k, v[0], v[1]) for k, v in found.items()]


def _extract_ts_imports(
    root_dir: Path,
    rel_path: str,
    src: str,
    span_text: str,
) -> list[tuple[str, str, bool]]:
    target = (root_dir / rel_path).resolve()
    found: dict[str, tuple[str, bool]] = {}

    def _add(dep_rel: str | None, names: list[str]) -> None:
        if not dep_rel or dep_rel == rel_path or is_test_path(dep_rel):
            return
        used = any(bool(re.search(rf"\b{re.escape(nm)}\b", span_text)) for nm in names if nm)
        prev = found.get(dep_rel)
        if prev is None or (used and not prev[1]):
            found[dep_rel] = (f"imported by {Path(rel_path).name}", used)

    for m in _TS_IMPORT_FROM_RE.finditer(src):
        named_raw, def_nm, ns_nm, spec = m.group(1), m.group(2), m.group(3), m.group(4)
        dep = _resolve_ts_specifier(root_dir, target, spec)
        if not dep:
            continue
        names: list[str] = []
        if named_raw:
            for item in named_raw.split(","):
                item = re.sub(r"^type\s+", "", item.strip())
                if not item:
                    continue
                parts = [p.strip() for p in re.split(r"\s+as\s+", item) if p.strip()]
                if parts:
                    orig, local = parts[0], parts[-1]
                    names.append(local)
                    followed = _follow_ts_barrel(root_dir, dep, orig)
                    if followed:
                        _add(followed[0], [local, followed[1]])
        if def_nm:
            names.append(def_nm)
        if ns_nm:
            names.append(ns_nm)
        _add(dep, names)

    for m in _TS_REQUIRE_RE.finditer(src):
        named_raw, def_nm, spec = m.group(1), m.group(2), m.group(3)
        dep = _resolve_ts_specifier(root_dir, target, spec)
        if not dep:
            continue
        names = []
        if named_raw:
            for item in named_raw.split(","):
                parts = [p.strip() for p in item.split(":") if p.strip()]
                if parts:
                    names.append(parts[-1])
        elif def_nm:
            names.append(def_nm)
        _add(dep, names)

    for m in _TS_REEXPORT_NAMED_RE.finditer(src):
        dep = _resolve_ts_specifier(root_dir, target, m.group(2))
        _add(dep, [])
    for m in _TS_REEXPORT_STAR_RE.finditer(src):
        dep = _resolve_ts_specifier(root_dir, target, m.group(1))
        _add(dep, [])

    return [(k, v[0], v[1]) for k, v in found.items()]


def _discover_rust_workspace_crates(root_dir: Path) -> dict[str, tuple[str, Path]]:
    """Map Rust crate ident (`foo_bar`) -> (cargo_pkg_name, src_dir) across workspace Cargo.toml files."""
    crates: dict[str, tuple[str, Path]] = {}
    cand_tomls: list[Path] = []
    if (root_dir / "Cargo.toml").is_file():
        cand_tomls.append(root_dir / "Cargo.toml")
    for sub in ("crates", "packages", "libs"):
        sub_dir = root_dir / sub
        if sub_dir.is_dir():
            for child in sorted(sub_dir.iterdir()):
                t = child / "Cargo.toml"
                if t.is_file():
                    cand_tomls.append(t)
    for child in sorted(root_dir.iterdir()):
        if child.is_dir() and child.name not in SKIP_DIRS:
            t = child / "Cargo.toml"
            if t.is_file() and t not in cand_tomls:
                cand_tomls.append(t)
    for toml_path in cand_tomls[:64]:
        src_dir = toml_path.parent / "src"
        if not src_dir.is_dir():
            continue
        try:
            txt = toml_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        m = _CARGO_PKG_NAME_RE.search(txt)
        if not m:
            continue
        pkg_name = m.group(1).strip()
        ident = pkg_name.replace("-", "_")
        crates[ident] = (pkg_name, src_dir)
    return crates


def _find_rust_crate_info(root_dir: Path, file_path: Path) -> tuple[str | None, Path]:
    cur = file_path.parent
    while cur.is_relative_to(root_dir):
        toml_p = cur / "Cargo.toml"
        if toml_p.is_file() and (cur / "src").is_dir():
            pkg_name = None
            try:
                m = _CARGO_PKG_NAME_RE.search(toml_p.read_text(encoding="utf-8", errors="ignore"))
                if m:
                    pkg_name = m.group(1).strip()
            except OSError:
                pass
            return pkg_name, cur / "src"
        if cur == root_dir:
            break
        cur = cur.parent
    return None, root_dir / "src"


def _extract_rust_imports(
    root_dir: Path,
    rel_path: str,
    src: str,
    span_text: str,
    workspace_crates: dict[str, tuple[str, Path]] | None = None,
) -> list[tuple[str, str, bool]]:
    target = (root_dir / rel_path).resolve()
    _, crate_src = _find_rust_crate_info(root_dir, target)
    ws_crates = workspace_crates or {}
    found: dict[str, tuple[str, bool]] = {}

    def _add(cand: Path, label: str, hint_names: list[str]) -> bool:
        if not cand.is_file() or not cand.is_relative_to(root_dir):
            return False
        dep_rel = str(cand.relative_to(root_dir))
        if dep_rel == rel_path or is_test_path(dep_rel):
            return False
        used = any(bool(re.search(rf"\b{re.escape(nm)}\b", span_text)) for nm in hint_names if nm and nm != "*")
        prev = found.get(dep_rel)
        if prev is None or (used and not prev[1]):
            found[dep_rel] = (label, used)
        return True

    for m in _RUST_MOD_RE.finditer(src):
        mod_nm = m.group(1)
        if mod_nm == "tests":
            continue
        stem_dir = target.parent / target.stem if target.stem not in ("mod", "lib", "main") else target.parent
        for base in (target.parent, stem_dir):
            _add(base / f"{mod_nm}.rs", f"mod of {Path(rel_path).name}", [mod_nm])
            _add(base / mod_nm / "mod.rs", f"mod of {Path(rel_path).name}", [mod_nm])

    def _resolve_rust_path(base_dirs: list[Path], parts: list[str], label: str, hint_names: list[str], *, fallback_lib: bool = False) -> None:
        matched_sub = False
        for base_dir in base_dirs:
            for depth in (len(parts), max(1, len(parts) - 1)) if parts else ():
                sub = parts[:depth]
                if _add(base_dir.joinpath(*sub).with_suffix(".rs"), label, hint_names):
                    matched_sub = True
                if _add(base_dir.joinpath(*sub, "mod.rs"), label, hint_names):
                    matched_sub = True
        if fallback_lib and not matched_sub:
            for base_dir in base_dirs:
                _add(base_dir / "lib.rs", label, hint_names)

    for m in _RUST_ANY_USE_RE.finditer(src):
        root_kw, path_tail = m.group(1), m.group(2).strip()
        if root_kw == "crate":
            base_dirs = [crate_src]
            fallback_lib = False
        elif root_kw == "super":
            base_dirs = [target.parent, target.parent.parent]
            fallback_lib = False
        elif root_kw in ws_crates:
            base_dirs = [ws_crates[root_kw][1]]
            fallback_lib = True
        else:
            continue

        label = f"used by {Path(rel_path).name}"
        if path_tail.startswith("{"):
            # `use crate::{foo, bar::Baz};` or `use my_net::{Frame, auth::verify};`
            inner = path_tail.strip("{}")
            top_hints: list[str] = []
            for raw_item in inner.split(","):
                item = raw_item.strip().split(" as ")[0].strip()
                if not item or item in ("self", "*"):
                    continue
                item_parts = [p.strip() for p in item.split("::") if p.strip() and p.strip() != "*"]
                if not item_parts:
                    continue
                top_hints.append(item_parts[-1])
                _resolve_rust_path(base_dirs, item_parts, label, [item_parts[-1], item_parts[0]], fallback_lib=False)
            if fallback_lib and top_hints:
                for base_dir in base_dirs:
                    _add(base_dir / "lib.rs", label, top_hints)
            continue

        seg = path_tail.split("{", 1)[0].strip().rstrip(":")
        parts = [p.strip() for p in seg.split("::") if p.strip() and p.strip() != "*"]
        leaf_names = [parts[-1]] if parts else []
        if "{" in path_tail:
            inner = path_tail.split("{", 1)[1].split("}", 1)[0]
            leaf_names.extend([p.strip().split(" as ")[-1].strip() for p in inner.split(",") if p.strip()])
        _resolve_rust_path(base_dirs, parts, label, leaf_names, fallback_lib=fallback_lib)

    return [(k, v[0], v[1]) for k, v in found.items()]


def _read_go_module_prefix(root_dir: Path) -> str | None:
    gomod = root_dir / "go.mod"
    if not gomod.is_file():
        return None
    try:
        m = _GO_MOD_NAME_RE.search(gomod.read_text(encoding="utf-8", errors="ignore"))
        return m.group(1).strip() if m else None
    except OSError:
        return None


def _extract_go_imports(
    root_dir: Path,
    rel_path: str,
    src: str,
    span_text: str,
    go_mod_prefix: str | None,
) -> list[tuple[str, str, bool]]:
    target = (root_dir / rel_path).resolve()
    found: dict[str, tuple[str, bool]] = {}

    # 1) Same-package sibling non-test .go files (capped at 4)
    for sib in sorted(target.parent.glob("*.go")):
        if sib == target or sib.name.endswith("_test.go") or not sib.is_file():
            continue
        if sib.is_relative_to(root_dir):
            rel_s = str(sib.relative_to(root_dir))
            found[rel_s] = (f"same pkg as {target.name}", False)
            if len(found) >= 4:
                break

    # 2) In-repo package imports via go.mod module prefix
    if go_mod_prefix:
        imp_paths: list[str] = list(_GO_IMPORT_SINGLE_RE.findall(src))
        for blk in _GO_IMPORT_BLOCK_RE.findall(src):
            imp_paths.extend(_GO_QUOTED_RE.findall(blk))
        prefix_slash = go_mod_prefix.rstrip("/") + "/"
        for imp in imp_paths:
            if not imp.startswith(prefix_slash):
                continue
            sub_dir = (root_dir / imp[len(prefix_slash) :]).resolve()
            if not sub_dir.is_dir() or not sub_dir.is_relative_to(root_dir):
                continue
            pkg_leaf = sub_dir.name
            used = bool(re.search(rf"\b{re.escape(pkg_leaf)}\.", span_text))
            pkg_files = [p for p in sorted(sub_dir.glob("*.go")) if not p.name.endswith("_test.go") and p.is_file()]
            # Prefer <pkg>.go first
            pkg_files.sort(key=lambda p: (0 if p.stem == pkg_leaf else 1, p.name))
            for pf in pkg_files[:2]:
                rel_p = str(pf.relative_to(root_dir))
                if rel_p != rel_path:
                    found[rel_p] = (f"imported by {target.name}", used)

    return [(k, v[0], v[1]) for k, v in found.items()]


def _extract_c_includes(
    root_dir: Path,
    rel_path: str,
    src: str,
) -> list[tuple[str, str, bool, bool]]:
    """Return (dep_rel, reason, used_in_span, is_header_pair) for C/C++/Obj-C/Metal files."""
    target = (root_dir / rel_path).resolve()
    ext = target.suffix.lower()
    stem = target.stem
    search_bases = (
        target.parent,
        target.parent.parent,
        root_dir,
        root_dir / "include",
        root_dir / "src",
        root_dir / "common",
        root_dir / "ggml" / "include",
        root_dir / "ggml" / "src",
    )
    found: dict[str, tuple[str, bool, bool]] = {}

    rx = _OBJC_IMPORT_RE if ext in (".m", ".mm") else _CPP_INCLUDE_RE
    for m in rx.finditer(src):
        inc = m.group(1).strip()
        if not inc:
            continue
        for base in search_bases:
            if not base.is_dir():
                continue
            cand = (base / inc).resolve()
            if cand.is_file() and cand.is_relative_to(root_dir):
                rel_c = str(cand.relative_to(root_dir))
                if rel_c != rel_path and not is_test_path(rel_c):
                    is_pair = cand.stem == stem and cand.suffix.lower() in _HEADER_EXTS
                    reason = f"header for {target.name}" if is_pair else f"included by {target.name}"
                    found[rel_c] = (reason, is_pair, is_pair)
                break

    # If the primary file itself is a header, link its sibling implementation file too
    if ext in _HEADER_EXTS:
        for impl_ext in (".cpp", ".cc", ".c", ".mm", ".m"):
            for cand in (
                target.with_suffix(impl_ext),
                root_dir / "src" / f"{stem}{impl_ext}",
                target.parent.parent / "src" / f"{stem}{impl_ext}",
            ):
                if cand.is_file() and cand.is_relative_to(root_dir):
                    rel_i = str(cand.relative_to(root_dir))
                    if rel_i != rel_path and rel_i not in found:
                        found[rel_i] = (f"impl of {target.name}", True, True)
                    break

    return [(k, v[0], v[1], v[2]) for k, v in found.items()]


def _rg_batch_symbol_refs(
    root_dir: Path,
    symbols: list[str],
    *,
    max_total_lines: int = 400,
) -> list[tuple[str, int, str]]:
    """Single ripgrep sweep for multiple whole-word fixed symbols (~10-25ms), with pure-Python fallback."""
    if not symbols:
        return []
    rg_bin = shutil.which("rg")
    if rg_bin:
        cmd = [
            rg_bin,
            "--no-heading",
            "--line-number",
            "--color=never",
            "--max-filesize",
            "1M",
            "--max-count",
            "6",
            "-w",
            "-F",
        ]
        for s in SKIP_DIRS:
            cmd.extend(["-g", f"!{s}/**"])
        cmd.extend(["-g", "!*.egg-info/**"])
        for sym in symbols:
            cmd.extend(["-e", sym])
        cmd.append(".")
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(root_dir),
                capture_output=True,
                text=True,
                errors="replace",
                timeout=3.0,
            )
        except (OSError, subprocess.SubprocessError):
            return []
        if proc.returncode not in (0, 1):
            return []
        hits: list[tuple[str, int, str]] = []
        for ln in proc.stdout.splitlines():
            parts = ln.split(":", 2)
            if len(parts) != 3:
                continue
            rel = parts[0].lstrip("./")
            try:
                line_no = int(parts[1])
            except ValueError:
                continue
            hits.append((rel, line_no, parts[2]))
            if len(hits) >= max_total_lines:
                break
        return hits

    # Pure-Python fallback when ripgrep (`rg`) is not installed on PATH
    pat = re.compile(r"\b(?:" + "|".join(re.escape(s) for s in symbols) + r")\b")
    hits = []
    for p in sorted(root_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = str(p.relative_to(root_dir))
        parts_p = Path(rel).parts
        if any(seg in SKIP_DIRS or seg.endswith(".egg-info") for seg in parts_p[:-1]):
            continue
        if is_blocked_path(rel):
            continue
        try:
            if p.stat().st_size > 1_000_000:
                continue
            per_file = 0
            for idx, ln_txt in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                if pat.search(ln_txt):
                    hits.append((rel, idx, ln_txt))
                    per_file += 1
                    if len(hits) >= max_total_lines:
                        return hits
                    if per_file >= 6:
                        break
        except OSError:
            continue
    return hits


def _convention_test_candidates(root_dir: Path, primary_files: list[str]) -> list[str]:
    """Fast filesystem fallback to locate obvious test files when symbol grep finds none."""
    cands: list[str] = []
    for rel in primary_files[:4]:
        p = Path(rel)
        stem = p.stem
        ext = p.suffix.lower()
        checks: list[Path] = []
        if ext == ".py":
            checks.extend(
                [
                    root_dir / "tests" / f"test_{stem}.py",
                    root_dir / "test" / f"test_{stem}.py",
                    root_dir / "tests" / p.parent / f"test_{stem}.py",
                    (root_dir / p.parent) / f"test_{stem}.py",
                ]
            )
        elif ext in _TS_JS_EXTS:
            checks.extend(
                [
                    (root_dir / p.parent) / f"{stem}.test{ext}",
                    (root_dir / p.parent) / f"{stem}.spec{ext}",
                    (root_dir / p.parent) / "__tests__" / f"{stem}.test{ext}",
                    root_dir / "test" / p.parent / f"{stem}.test{ext}",
                    root_dir / "tests" / p.parent / f"{stem}.test{ext}",
                    root_dir / "test" / p.parent / f"{stem}.spec{ext}",
                ]
            )
        elif ext == ".go":
            checks.append((root_dir / p.parent) / f"{stem}_test.go")
        elif ext in _C_FAMILY_EXTS:
            checks.extend(
                [
                    root_dir / "tests" / f"test-{stem}.cpp",
                    root_dir / "tests" / f"test_{stem}.cpp",
                    root_dir / "tests" / f"test-{stem}.c",
                ]
            )
        elif ext == ".rs":
            checks.append(root_dir / "tests" / f"{stem}.rs")
        for ck in checks:
            if ck.is_file() and ck.is_relative_to(root_dir):
                r_str = str(ck.relative_to(root_dir))
                if r_str not in cands:
                    cands.append(r_str)
        # Also detect local package test directories (e.g. `tools/server/tests/` in monorepos)
        local_tests_dir = (root_dir / p.parent) / "tests"
        if not cands and local_tests_dir.is_dir() and local_tests_dir.is_relative_to(root_dir):
            for pat in ("test_*.py", "unit/test_*.py", "*_test.go", "test-*.cpp", "*.test.ts"):
                for tf in sorted(local_tests_dir.glob(pat))[:4]:
                    if tf.is_file():
                        r_str = str(tf.relative_to(root_dir))
                        if r_str not in cands:
                            cands.append(r_str)
                if cands:
                    break
    return cands


def _select_high_signal_symbols(primary_symbols: list[str], *, limit: int = 6) -> list[str]:
    """Select distinctive symbols for inbound caller/test grep (prefer compound snake_case/CamelCase over plain nouns)."""
    cands: list[tuple[int, int, str]] = []
    seen: set[str] = set()
    for idx, raw in enumerate(primary_symbols):
        sym = raw.strip().split("::")[-1].split(".")[-1]
        if len(sym) < 4 or sym in _GENERIC_SYMS or sym.lower() in _GENERIC_SYMS:
            continue
        if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", sym):
            continue
        if sym in seen:
            continue
        seen.add(sym)
        is_compound = 1 if ("_" in sym or any(c.isupper() for c in sym[1:])) else 0
        cands.append((-is_compound, idx, sym))
    cands.sort()
    return [sym for _, _, sym in cands[:limit]]


def _file_stem_tokens(rel_path: str) -> set[str]:
    stem = Path(rel_path).stem.lower()
    raw_toks = re.findall(r"[a-z0-9]{3,}", stem)
    skip = {"test", "tests", "spec", "impl", "main", "init", "index", "mod", "lib", "util", "utils", "common", "base", "core", "src"}
    return {t for t in raw_toks if t not in skip}


def discover_1hop_dependencies(
    root_dir: Path,
    primary_files: list[str],
    primary_symbols: list[str],
    *,
    primary_span_texts: dict[str, str] | None = None,
    max_deps: int = 12,
    max_tests: int = 8,
    include_tests: bool = True,
) -> DependencyGraph:
    """Discover 1-hop outbound imports/headers, inbound callers, covering tests, and verify command."""
    t0 = time.perf_counter()
    root_dir = root_dir.resolve()
    primary_set = set(primary_files)
    span_texts = primary_span_texts or {}
    deps_map: dict[str, DependencyEntry] = {}
    go_mod_prefix: str | None = None
    go_mod_checked = False
    rust_ws_crates: dict[str, tuple[str, Path]] | None = None
    rust_inline_test_files: list[str] = []

    def _record_dep(rel: str, reason: str, weight: float, *, used: bool = False, header_pair: bool = False) -> None:
        if not rel or rel in primary_set or is_test_path(rel):
            return
        full = (root_dir / rel).resolve()
        if not full.is_file() or not full.is_relative_to(root_dir) or is_blocked_path(rel):
            return
        ent = deps_map.get(rel)
        if ent is None:
            ent = DependencyEntry(rel_path=rel)
            deps_map[rel] = ent
        if reason not in ent.reasons:
            ent.reasons.append(reason)
        ent.score += weight
        if used:
            ent.used_in_primary_span = True
        if header_pair:
            ent.is_header_pair = True

    # 1) Outbound imports / includes / same-package dependencies from each primary file
    for p_rel in primary_files[:8]:
        full = (root_dir / p_rel).resolve()
        if not full.is_file() or not full.is_relative_to(root_dir) or is_blocked_path(p_rel):
            continue
        try:
            src = full.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        sp_txt = span_texts.get(p_rel, "")
        ext = full.suffix.lower()
        if ext in _PY_EXTS:
            for dep_rel, reason, used in _extract_python_imports(root_dir, p_rel, src, sp_txt):
                _record_dep(dep_rel, reason, 8.0 if used else 5.0, used=used)
        elif ext in _TS_JS_EXTS:
            for dep_rel, reason, used in _extract_ts_imports(root_dir, p_rel, src, sp_txt):
                _record_dep(dep_rel, reason, 8.0 if used else 5.0, used=used)
        elif ext in _RUST_EXTS:
            if rust_ws_crates is None:
                rust_ws_crates = _discover_rust_workspace_crates(root_dir)
            if include_tests and ("#[test]" in src or "#[cfg(test)]" in src) and p_rel not in rust_inline_test_files:
                rust_inline_test_files.append(p_rel)
            for dep_rel, reason, used in _extract_rust_imports(root_dir, p_rel, src, sp_txt, rust_ws_crates):
                _record_dep(dep_rel, reason, 8.0 if used else 5.0, used=used)
        elif ext in _GO_EXTS:
            if not go_mod_checked:
                go_mod_prefix = _read_go_module_prefix(root_dir)
                go_mod_checked = True
            for dep_rel, reason, used in _extract_go_imports(root_dir, p_rel, src, sp_txt, go_mod_prefix):
                _record_dep(dep_rel, reason, 7.0 if used else 4.0, used=used)
        elif ext in _C_FAMILY_EXTS:
            for dep_rel, reason, used, is_pair in _extract_c_includes(root_dir, p_rel, src):
                _record_dep(dep_rel, reason, 11.0 if is_pair else 6.0, used=used, header_pair=is_pair)

    # 2) Single fast ripgrep sweep for inbound 1-hop callers + covering test files (IDF-weighted)
    sig_syms = _select_high_signal_symbols(primary_symbols, limit=6)
    sym_patterns = [(s, re.compile(rf"\b{re.escape(s)}\b")) for s in sig_syms]
    caller_syms: dict[str, set[str]] = {}
    test_hits: dict[str, CoveringTest] = {}
    sym_file_df: dict[str, set[str]] = {s: set() for s in sig_syms}

    if sig_syms:
        for rel, _ln, txt in _rg_batch_symbol_refs(root_dir, sig_syms, max_total_lines=450):
            if rel.endswith((".md", ".rst", ".txt", ".json", ".lock", ".yaml", ".yml")):
                continue
            matched = [s for s, rx in sym_patterns if rx.search(txt)]
            if not matched:
                continue
            for s in matched:
                sym_file_df[s].add(rel)
            if is_test_path(rel):
                if include_tests:
                    tr = test_hits.get(rel)
                    if tr is None:
                        tr = CoveringTest(rel_path=rel)
                        test_hits[rel] = tr
                    tr.hit_count += 1
                    for s in matched:
                        if s not in tr.matched_symbols:
                            tr.matched_symbols.append(s)
            elif rel not in primary_set:
                bucket = caller_syms.setdefault(rel, set())
                bucket.update(matched)

    # Downweight ubiquitous repo-wide symbols (appearing in >24 distinct files in our bounded grep)
    sym_idf = {s: (0.25 if len(files) >= 24 else 1.0) for s, files in sym_file_df.items()}

    for rel, syms in caller_syms.items():
        ordered_s = sorted(syms, key=lambda s: (-sym_idf.get(s, 1.0), sig_syms.index(s)))
        idf_sum = sum(sym_idf.get(s, 1.0) for s in ordered_s)
        label = f"caller of {', '.join(ordered_s[:2])}" + (f" (+{len(ordered_s) - 2})" if len(ordered_s) > 2 else "")
        _record_dep(rel, label, 2.0 + 2.5 * idf_sum)

    # Convention fallback + Rust inline `#[cfg(test)]` files
    if include_tests:
        for cand_rel in _convention_test_candidates(root_dir, primary_files):
            if cand_rel not in test_hits:
                test_hits[cand_rel] = CoveringTest(rel_path=cand_rel, matched_symbols=[], hit_count=0)
        if not test_hits and rust_inline_test_files:
            for r_rel in rust_inline_test_files[:4]:
                test_hits[r_rel] = CoveringTest(rel_path=r_rel, matched_symbols=["#[test]"], hit_count=1)

    ranked_deps = sorted(
        deps_map.values(),
        key=lambda d: (-d.score, 0 if d.is_header_pair else 1, d.rel_path),
    )[: max(0, max_deps)]

    # Prioritize covering tests whose filename shares stems with primary files before generic matches
    primary_stems: set[str] = set()
    for pf in primary_files:
        primary_stems.update(_file_stem_tokens(pf))

    def _test_rank_key(t: CoveringTest) -> tuple[int, float, int, str]:
        stem_ov = len(primary_stems.intersection(_file_stem_tokens(t.rel_path)))
        sym_score = sum(sym_idf.get(s, 1.0) for s in t.matched_symbols)
        return (-stem_ov, -sym_score, -t.hit_count, t.rel_path)

    ranked_tests = sorted(test_hits.values(), key=_test_rank_key)[: max(0, max_tests)]

    verify_cmd: str | None = None
    if include_tests and ranked_tests:
        test_paths = [t.rel_path for t in ranked_tests]
        if all(tp.endswith(".rs") for tp in test_paths) and any(tp in rust_inline_test_files for tp in test_paths):
            pkg_name, _ = _find_rust_crate_info(root_dir, (root_dir / test_paths[0]).resolve())
            verify_cmd = f"ane-semantic verify -- cargo test -p {pkg_name}" if pkg_name else "ane-semantic verify -- cargo test"
        else:
            raw_cmd = _build_targeted_test_cmd(root_dir, test_paths, {})
            if raw_cmd:
                first_cmd = raw_cmd.splitlines()[0].strip()
                verify_cmd = f"ane-semantic verify -- {first_cmd}"

    return DependencyGraph(
        deps=ranked_deps,
        tests=ranked_tests,
        verify_cmd=verify_cmd,
        primary_symbols=sig_syms,
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )


def render_focused_tree(
    primary_counts: dict[str, int],
    deps: list[DependencyEntry],
    tests: list[CoveringTest],
    *,
    max_chars: int = 2400,
) -> str:
    """Render a compact RepoPrompt-style ASCII tree annotated with [PRIMARY], [DEP], and [TEST]."""
    annotations: dict[str, str] = {}
    for rel, cnt in primary_counts.items():
        annotations[rel] = f"[PRIMARY · {cnt} span{'s' if cnt != 1 else ''}]"
    for d in deps:
        if d.rel_path not in annotations:
            hint = d.reasons[0] if d.reasons else "dep"
            annotations[d.rel_path] = f"[DEP · {hint}]"
    for t in tests:
        if t.rel_path not in annotations:
            if t.matched_symbols:
                annotations[t.rel_path] = f"[TEST · {', '.join(t.matched_symbols[:2])}]"
            else:
                annotations[t.rel_path] = "[TEST]"

    if not annotations:
        return ""

    # Build nested dict tree: dir -> dict, file -> None
    tree: dict[str, Any] = {}
    for rel in sorted(annotations):
        parts = [p for p in Path(rel).parts if p not in ("", ".")]
        node = tree
        for p in parts[:-1]:
            nxt = node.setdefault(p, {})
            if isinstance(nxt, dict):
                node = nxt
        if parts:
            node[parts[-1]] = rel

    lines: list[str] = ["."]

    def _walk(node: dict[str, Any], prefix: str) -> None:
        # Sort directories before files, alphabetically within each
        items = sorted(node.items(), key=lambda kv: (0 if isinstance(kv[1], dict) else 1, kv[0]))
        for i, (name, val) in enumerate(items):
            is_last = i == len(items) - 1
            branch = "└── " if is_last else "├── "
            child_prefix = prefix + ("    " if is_last else "│   ")
            if isinstance(val, dict):
                # Collapse single-child directory chains (`src/ane_semantic/`) to save vertical lines!
                chain = [name]
                cur = val
                while len(cur) == 1:
                    only_k, only_v = next(iter(cur.items()))
                    if isinstance(only_v, dict):
                        chain.append(only_k)
                        cur = only_v
                    else:
                        break
                lines.append(f"{prefix}{branch}{'/'.join(chain)}/")
                _walk(cur, child_prefix)
            else:
                tag = annotations.get(val, "")
                lines.append(f"{prefix}{branch}{name}  {tag}".rstrip())

    _walk(tree, "")

    out: list[str] = []
    used = 0
    for ln in lines:
        if used + len(ln) + 1 > max_chars:
            out.append(f"... ({len(lines) - len(out)} tree entries omitted)")
            break
        out.append(ln)
        used += len(ln) + 1
    return "\n".join(out)


def _xml_attr(value: Any) -> str:
    return _xml_escape(str(value), {'"': "&quot;"})


def assemble_packet(
    *,
    scope: str,
    primary_blocks: list[dict[str, Any]],
    root_dir: Path | None,
    primary_counts: dict[str, int],
    dep_graph: DependencyGraph | None,
    codemaps: list[tuple[DependencyEntry, CodemapResult]],
    budget_chars: int = 28_000,
    output_format: str = "text",
    include_tree: bool = True,
    include_codemaps: bool = True,
    include_tests: bool = True,
    readonly_fallback: bool = False,
    worker_boot_ms: float = 0.0,
    index_load_ms: float = 0.0,
    elapsed_ms_start: float | None = None,
    notes: list[str] | None = None,
) -> dict[str, Any]:
    """Assemble the full budget-enforced RepoPrompt-style packet (`text` or `xml`) and metadata."""
    fmt = str(output_format or "text").strip().lower()
    if fmt not in ("text", "xml"):
        raise ValueError("format must be 'text' or 'xml'")
    budget_chars = max(4_000, min(96_000, int(budget_chars)))
    deps = dep_graph.deps if dep_graph else []
    tests = dep_graph.tests if (dep_graph and include_tests) else []
    verify_cmd = dep_graph.verify_cmd if (dep_graph and include_tests) else None

    # 1) Pre-build optional compact footer (`## COVERING TESTS & VERIFY` / `<covering_tests>`)
    footer_lines: list[str] = []
    if include_tests and (tests or verify_cmd):
        if fmt == "xml":
            v_attr = f' verify="{_xml_attr(verify_cmd)}"' if verify_cmd else ""
            footer_lines.append(f"<covering_tests{v_attr}>")
            for t in tests:
                if t.matched_symbols:
                    footer_lines.append(
                        f'  <test path="{_xml_attr(t.rel_path)}" matches="{_xml_attr(", ".join(t.matched_symbols[:4]))}" hits="{t.hit_count}" />'
                    )
                else:
                    footer_lines.append(f'  <test path="{_xml_attr(t.rel_path)}" />')
            footer_lines.append("</covering_tests>")
        else:
            footer_lines.append("\n## COVERING TESTS & VERIFY")
            for t in tests:
                if t.matched_symbols:
                    footer_lines.append(
                        f"- {t.rel_path}  (matches: {', '.join(t.matched_symbols[:4])}, {t.hit_count} hits)"
                    )
                else:
                    footer_lines.append(f"- {t.rel_path}")
            if verify_cmd:
                footer_lines.append(f"verify: {verify_cmd}")
    footer_text = "\n".join(footer_lines)
    footer_cap = min(len(footer_text), max(400, int(budget_chars * 0.10)))
    if len(footer_text) > footer_cap:
        if fmt == "xml":
            footer_text = footer_text[: max(120, footer_cap - 24)].rsplit("\n", 1)[0] + "\n</covering_tests>"
        else:
            footer_text = footer_text[:footer_cap].rsplit("\n", 1)[0] + "\n... [more tests omitted]"

    # Reserve header (~240 chars) + footer + optional tree budget so tree reflects ACTUAL emitted files!
    header_reserve = 240
    body_budget = max(2_000, budget_chars - header_reserve - len(footer_text) - 8)
    sections: list[str] = []
    used = 0

    if notes:
        note_block = "<notes>\n" + "\n".join(notes) + "\n</notes>" if fmt == "xml" else "\n".join(notes)
        sections.append(note_block)
        used += len(note_block) + 1

    tree_cap = min(2_400, max(500, int(body_budget * 0.12))) if (include_tree and (primary_counts or deps or tests)) else 0

    # 2) Primary full AST-complete code spans (~62% of post-tree budget, or ~98% if no codemaps)
    has_codemaps = include_codemaps and bool(codemaps)
    rem_for_code = max(1_000, body_budget - used - tree_cap)
    primary_budget = int(rem_for_code * (0.62 if has_codemaps else 0.98))
    primary_lines: list[str] = ["<file_contents>" if fmt == "xml" else "\n## PRIMARY CODE (AST-complete spans)"]
    p_used = len(primary_lines[0]) + 1
    emitted_primary = 0
    emitted_primary_files: list[str] = []
    emitted_primary_counts: dict[str, int] = {}

    for blk in primary_blocks:
        if p_used >= primary_budget:
            break
        rel = blk["path"]
        rs = int(blk["start_line"])
        re_ln = int(blk["end_line"])
        body = str(blk["body"])
        if not body:
            continue
        rem_p = primary_budget - p_used - 110
        if rem_p < 140:
            break
        is_complete = bool(blk.get("complete"))
        if len(body) > rem_p:
            trimmed = body[:rem_p].rsplit("\n", 1)[0]
            shown_cnt = trimmed.count("\n") + 1
            body = trimmed + f"\n... [truncated; lines {rs + shown_cnt}-{re_ln} omitted]"
            is_complete = False
        if fmt == "xml":
            sym_attr = f' symbol="{_xml_attr(blk.get("symbol"))}"' if blk.get("symbol") else ""
            via_attr = f' via="{_xml_attr(blk.get("via"))}"' if blk.get("via") else ""
            open_tag = f'<file path="{_xml_attr(rel)}" lines="{rs}-{re_ln}"{sym_attr} complete="{str(is_complete).lower()}"{via_attr}>'
            primary_lines.append(open_tag)
            primary_lines.append(body)
            primary_lines.append("</file>")
            p_used += len(open_tag) + len(body) + 10
        else:
            tag_parts = [p for p in (blk.get("symbol") or "", "complete" if is_complete else "", blk.get("via") or "") if p]
            tag = " | ".join(tag_parts)
            hdr = f"=== {rel}:{rs}-{re_ln} [{tag}] ==="
            primary_lines.append(hdr)
            primary_lines.append(body)
            p_used += len(hdr) + len(body) + 2
        emitted_primary += 1
        emitted_primary_counts[rel] = emitted_primary_counts.get(rel, 0) + 1
        if rel not in emitted_primary_files:
            emitted_primary_files.append(rel)

    if emitted_primary == 0 and fmt != "xml":
        primary_lines.append("(no primary spans matched)")
    if fmt == "xml":
        primary_lines.append("</file_contents>")
    primary_sec = "\n".join(primary_lines)

    # 3) 1-Hop Dependency Codemaps (gets remaining budget including unused primary rollover!)
    emitted_codemaps: list[str] = []
    emitted_dep_entries: list[DependencyEntry] = []
    cm_sec = ""
    if has_codemaps:
        cm_budget = max(0, body_budget - used - tree_cap - len(primary_sec) - 2)
        if cm_budget >= 240:
            cm_lines: list[str] = [
                "<codemaps>" if fmt == "xml" else "\n## DEPENDENCY CODEMAPS (1-hop signatures & types — zero bodies)"
            ]
            c_used = len(cm_lines[0]) + 1
            omitted_cm = 0
            for dep, cm in codemaps:
                if not cm.text:
                    continue
                reason = "; ".join(dep.reasons[:2])
                if fmt == "xml":
                    hdr = (
                        f'<codemap path="{_xml_attr(dep.rel_path)}" relation="{_xml_attr(reason)}" '
                        f'declarations="{cm.symbol_count}" total_lines="{cm.total_lines}">'
                    )
                    close_len = 12
                else:
                    hdr = f"=== {dep.rel_path} [codemap | {reason} | {cm.symbol_count} decls / {cm.total_lines} lines] ==="
                    close_len = 2
                rem_c = cm_budget - c_used - len(hdr) - close_len - 4
                if rem_c < 100:
                    omitted_cm += 1
                    continue
                body = cm.text
                if len(body) > rem_c:
                    trimmed = body[:rem_c].rsplit("\n", 1)[0]
                    body = trimmed + "\n... [codemap truncated under budget]"
                cm_lines.append(hdr)
                cm_lines.append(body)
                if fmt == "xml":
                    cm_lines.append("</codemap>")
                c_used += len(hdr) + len(body) + close_len + 2
                emitted_codemaps.append(dep.rel_path)
                emitted_dep_entries.append(dep)
            if omitted_cm > 0 and fmt != "xml":
                cm_lines.append(f"... ({omitted_cm} additional dependency codemaps omitted under budget)")
            if fmt == "xml":
                cm_lines.append("</codemaps>")
            if emitted_codemaps:
                cm_sec = "\n".join(cm_lines)

    # 4) Render focused repo tree using the ACTUAL emitted primary/dep/test sets (guaranteed count parity!)
    if tree_cap > 0 and (emitted_primary_counts or emitted_dep_entries or tests):
        tree_str = render_focused_tree(emitted_primary_counts, emitted_dep_entries, tests, max_chars=tree_cap)
        if tree_str:
            n_p = len(emitted_primary_counts)
            n_d = len(emitted_dep_entries)
            n_t = len(tests)
            if fmt == "xml":
                sections.append(f'<file_map primary="{n_p}" deps="{n_d}" tests="{n_t}">\n{tree_str}\n</file_map>')
            else:
                sections.append(f"## REPO TREE ({n_p} primary, {n_d} deps, {n_t} tests)\n{tree_str}")

    sections.append(primary_sec)
    if cm_sec:
        sections.append(cm_sec)

    if footer_text:
        sections.append(footer_text)

    body_text = "\n".join(sections).lstrip("\n")
    elapsed_ms = round((time.perf_counter() - elapsed_ms_start) * 1000.0, 2) if elapsed_ms_start is not None else 0.0
    mode = "readonly-lexical" if readonly_fallback else "hybrid"
    if fmt == "xml":
        open_pkt = (
            f'<context_packet generator="ane-semantic" scope="{_xml_attr(scope)}" mode="{mode}" '
            f'elapsed_ms="{elapsed_ms}" primary_spans="{emitted_primary}" primary_files="{len(emitted_primary_files)}" '
            f'dep_codemaps="{len(emitted_codemaps)}" tests="{len(tests)}" chars="{len(body_text)}">'
        )
        rendered = f"{open_pkt}\n{body_text}\n</context_packet>"
    else:
        summary = (
            f"# ane-semantic packet [{elapsed_ms}ms | scope={scope}"
            f" | {emitted_primary} primary spans ({len(emitted_primary_files)} files)"
            f" | {len(emitted_codemaps)} dep codemaps"
            f" | {len(tests)} tests"
            f" | {len(body_text)} chars"
            f"{' | mode=readonly-lexical' if readonly_fallback else ''}"
            f"{f' | boot={worker_boot_ms:.0f}ms' if worker_boot_ms > 1 else ''}"
            f"{f' | load={index_load_ms:.0f}ms' if index_load_ms > 1 else ''}]"
        )
        rendered = summary + "\n" + body_text
    return {
        "_mcp_raw_text": rendered,
        "text": rendered,
        "format": fmt,
        "elapsed_ms": elapsed_ms,
        "scope": scope,
        "mode": mode,
        "root": str(root_dir) if root_dir is not None else None,
        "primary_spans": emitted_primary,
        "primary_files": emitted_primary_files,
        "codemap_files": emitted_codemaps,
        "test_files": [t.rel_path for t in tests],
        "verify_cmd": verify_cmd,
        "chars": len(rendered),
    }
