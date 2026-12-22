"""Zero-detractor local coding-loop primitives: `verify` (failure-to-AST splicer) and `impact` (blast-radius + test map).

Pure Python stdlib + `rg` (zero numpy/ML import overhead; ~35-90ms startup, 100% safe inside read-only sandboxes).
"""

from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

_TEST_PATH_RE = re.compile(
    r"(?:^|/)(?:tests?|__tests__|spec|specs)/|"
    r"(?:^|/)test_[^/]+\.(?:py|c|cc|cpp|rs)$|"
    r"_test\.(?:py|go|rs|ts|tsx|js|jsx|mjs|cjs|c|cc|cpp)$|"
    r"\.(?:test|spec)\.(?:ts|tsx|js|jsx|mjs|cjs)$",
    re.I,
)
_SKIP_DIR_PARTS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        "node_modules",
        "site-packages",
        "dist-packages",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        "target",
        "build",
        "dist",
    }
)


def _has_skipped_dir_part(parts: tuple[str, ...]) -> bool:
    return any(p in _SKIP_DIR_PARTS or p.endswith(".egg-info") for p in parts)
_DEF_RE = re.compile(
    r"^\s*(?:export\s+)?(?:default\s+)?(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?"
    r"(?:def|class|fn|func|function|struct|enum|trait|impl|interface|type|object)\s+"
    r"(?:\([^)]*\)\s+)?[A-Za-z_][A-Za-z0-9_]*"
)
_TS_CONST_FN_RE = re.compile(
    r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*(?::[^=]+)?=\s*(?:async\s+)?(?:\([^)]*\)|[A-Za-z_$][A-Za-z0-9_$]*)\s*(?::[^=]+)?=>"
)
_C_DEF_RE = re.compile(
    r"^\s*(?:static\s+|inline\s+|extern\s+|const\s+|virtual\s+|constexpr\s+)*"
    r"(?:struct|enum|class|typedef|union|[A-Za-z_][A-Za-z0-9_:*&<>\s]{1,48}\s+)[A-Za-z_][A-Za-z0-9_:]*\s*(?:\(|\{)"
)
_BRACE_EXTS = frozenset(
    {
        ".c",
        ".h",
        ".cc",
        ".cpp",
        ".hpp",
        ".m",
        ".mm",
        ".metal",
        ".rs",
        ".ts",
        ".tsx",
        ".js",
        ".jsx",
        ".mjs",
        ".cjs",
        ".go",
        ".swift",
        ".java",
    }
)
_TS_JS_EXTS = frozenset({".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs"})
_CPP_EXTS = frozenset({".c", ".h", ".cc", ".cpp", ".hpp", ".m", ".mm"})

# Error / traceback frame extractors (Python, pytest, Rust/Cargo, TS/JS/Bun/tsc, Ruff/Mypy, GCC/Clang, Go)
_PY_TB_RE = re.compile(r'File "([^"]+)", line (\d+)')
_RUST_LOC_RE = re.compile(r"-->\s*([^\s:]+):(\d+)(?::(\d+))?")
_TSC_LOC_RE = re.compile(
    r"(?:^|[\s(\['\"])([A-Za-z0-9_./-]+\.(?:ts|tsx|js|jsx|mjs|cjs))\((\d+),(\d+)\)"
)
_COLON_LOC_RE = re.compile(
    r"(?:^|[\s(\['\"])([A-Za-z0-9_./-]+\.(?:py|rs|ts|tsx|js|jsx|mjs|cjs|c|h|cc|cpp|hpp|m|mm|metal|go|swift|java|bend|hvm|kind)):(\d+)(?::(\d+))?(?=[:\s\])'\"]|$)"
)
_PYTEST_FAILED_ID_RE = re.compile(r"^FAILED\s+([^\s]+)", re.M)
_PYTEST_SUMMARY_RE = re.compile(
    r"=*\s*((?:\d+\s+(?:failed|passed|skipped|xfailed|xpassed|errors?|warnings?)(?:,\s*)?)+in\s+[0-9.]+s)\s*=*",
    re.I,
)
_CARGO_SUMMARY_RE = re.compile(r"test result:\s*(ok|FAILED)\.\s*([^\n]+)")
_BUN_SUMMARY_RE = re.compile(r"(\d+\s+pass(?:\s*\n\s*|\s*,\s*)\d+\s+fail[^\n]*)", re.I)
_VITEST_SUMMARY_RE = re.compile(r"(?:Tests|Test Files)\s+(\d+\s+passed[^\n]*)", re.I)
_GO_OK_SUMMARY_RE = re.compile(r"^(ok\s+\S+\s+[0-9.]+s[^\n]*)$", re.M)
_DIFF_FILE_RE = re.compile(r"^\+\+\+\s+b/(.+)$")
_DIFF_HUNK_RE = re.compile(r"^@@\s+-\d+(?:,\d+)?\s+\+(\d+)(?:,(\d+))?\s+@@")

_ERROR_KEEP_RE = re.compile(
    r"(?:^FAILED\b|^ERROR\b|^E\s+|AssertionError|Exception|Error:|error\[E\d+\]:|error TS\d+:|^\s*-->\s+|"
    r"Traceback \(most recent|panic:|panicked at|short test summary info|^_{3,}\s+.+\s+_{3,}$|"
    r"^\s*\^+|Found \d+ error|FAIL\s+|---\s+FAIL:|^\(fail\)\s+|Expected:|Received:)",
    re.I,
)

_JS_TEST_CALL_RE = re.compile(r"""^\s*(?:it|test)\s*(?:\.[a-z]+)?\(\s*["'`]([^"'`]{1,60})["'`]""")
_BLOCK_NAME_RE = re.compile(
    r"(?:(?:def|class|fn|function|struct|enum|trait|interface|type)\s+([A-Za-z_$][A-Za-z0-9_$]*)|"
    r"\bfunc\s+(?:\([^)]*\)\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*\()"
)
_C_FUNC_NAME_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_:]*)\s*\([^;]*$")
_CONTROL_KW = frozenset({"if", "for", "while", "switch", "catch", "else", "match", "return", "sizeof", "typeof"})


_RUST_LIFETIME_RE = re.compile(r"'[A-Za-z_][A-Za-z0-9_]*\b(?!')")


def _sanitize_brace_lines(lines: list[str]) -> list[str]:
    """Strip // comments, multi-line /* ... */ comments, and string/char literals while preserving Rust lifetimes."""
    sanitized: list[str] = []
    in_block_comment = False
    for line in lines:
        out: list[str] = []
        i = 0
        n = len(line)
        in_quote: str | None = None
        while i < n:
            ch = line[i]
            if in_block_comment:
                end = line.find("*/", i)
                if end == -1:
                    break
                in_block_comment = False
                i = end + 2
                continue
            if in_quote:
                if ch == "\\" and i + 1 < n:
                    i += 2
                    continue
                if ch == in_quote:
                    in_quote = None
                i += 1
                continue
            if ch == "/" and i + 1 < n:
                nxt = line[i + 1]
                if nxt == "/":
                    break
                if nxt == "*":
                    end = line.find("*/", i + 2)
                    if end == -1:
                        in_block_comment = True
                        break
                    i = end + 2
                    continue
            if ch == "'":
                # Preserve Rust lifetimes (`'a`, `'static`, `'_`) without opening a string literal
                m_lt = _RUST_LIFETIME_RE.match(line, i)
                if m_lt:
                    out.append(m_lt.group(0))
                    i = m_lt.end()
                    continue
                in_quote = "'"
                i += 1
                continue
            if ch in ('"', "`"):
                in_quote = ch
                i += 1
                continue
            out.append(ch)
            i += 1
        sanitized.append("".join(out))
    return sanitized


def _strip_comments_and_strings(line: str) -> str:
    """Single-line convenience wrapper around `_sanitize_brace_lines`."""
    return _sanitize_brace_lines([line])[0]


def _extract_brace_symbol_name(lines: list[str], sig_start: int, open_ln: int) -> str:
    """Extract the enclosing function/method/class/test name from a C-family/TS/Rust/Go header."""
    for idx in range(sig_start - 1, min(len(lines), open_ln)):
        ln = lines[idx]
        m = _BLOCK_NAME_RE.search(ln)
        if m:
            return m.group(1) or m.group(2) or ""
        m_ts = _TS_CONST_FN_RE.match(ln)
        if m_ts:
            return m_ts.group(1)
        m_js_test = _JS_TEST_CALL_RE.match(ln)
        if m_js_test:
            return m_js_test.group(1)
    # Fallback: C/C++ or TS class method signature (`foo(...) {`)
    hdr = " ".join(lines[i].strip() for i in range(sig_start - 1, min(len(lines), open_ln)))
    hdr_before_brace = hdr.split("{", 1)[0].strip()
    m_c = _C_FUNC_NAME_RE.search(hdr_before_brace)
    if m_c:
        cand = m_c.group(1).rsplit("::", 1)[-1]
        if cand not in _CONTROL_KW:
            return cand
    return ""


def _is_def_header(lines: list[str], sig_start: int, open_ln: int) -> bool:
    for idx in range(sig_start - 1, min(len(lines), open_ln)):
        ln = lines[idx]
        if _DEF_RE.match(ln) or _TS_CONST_FN_RE.match(ln) or _JS_TEST_CALL_RE.match(ln):
            return True
        if _C_DEF_RE.match(ln):
            head = ln.strip().split("(", 1)[0].split()[-1] if "(" in ln else ""
            if head not in _CONTROL_KW:
                return True
        # TS/JS/Java/Swift class method: `async foo(a, b) {`
        m_meth = re.match(r"^\s*(?:public|private|protected|static|async|override|virtual|\s)*([A-Za-z_$][A-Za-z0-9_$]*)\s*\(", ln)
        if m_meth and m_meth.group(1) not in _CONTROL_KW:
            return True
    return False


def _find_sig_start(lines: list[str], open_ln: int) -> int:
    sig_start = open_ln
    for back in range(1, 7):
        if open_ln - back < 1:
            break
        prev_t = lines[open_ln - back - 1].strip()
        if not prev_t or prev_t.endswith((";", "}", "{")):
            break
        if prev_t.startswith(("//", "/*", "*")):
            break
        sig_start = open_ln - back
    return sig_start


def _match_closing_brace(clean_lines: list[str], open_ln: int, limit_end: int) -> int | None:
    depth = 0
    seen_open = False
    for cur in range(open_ln, min(len(clean_lines), limit_end) + 1):
        clean = clean_lines[cur - 1]
        o_cnt = clean.count("{")
        c_cnt = clean.count("}")
        if o_cnt:
            seen_open = True
        depth += o_cnt - c_cnt
        if seen_open and depth <= 0:
            return cur
    return None


def _expand_brace_block(lines: list[str], s: int, e: int, max_lines: int) -> tuple[int, int, str, bool] | None:
    """Comment/string-aware outward brace walker that snaps line `s` to its enclosing function/method/test."""
    n_lines = len(lines)
    clean_lines = _sanitize_brace_lines(lines)
    # 1) Check if `s` itself sits on a definition header whose opening `{` is on `s..s+4`
    if _is_def_header(lines, s, min(n_lines, s + 4)):
        for cand in range(s, min(n_lines, s + 5)):
            clean = clean_lines[cand - 1]
            if "{" in clean:
                sig_start = _find_sig_start(lines, cand)
                end_ln = _match_closing_brace(clean_lines, cand, sig_start + max_lines)
                if end_ln is not None and end_ln >= s:
                    sym = _extract_brace_symbol_name(lines, sig_start, cand)
                    return min(s, sig_start), max(e, end_ln), sym, True
                break
            if ";" in clean:
                break

    # 2) Walk outward (backward) from line `s` to collect enclosing `{` blocks
    enclosing_opens: list[int] = []
    balance = 0
    min_back = max(1, s - max_lines)
    for cur in range(s, min_back - 1, -1):
        clean = clean_lines[cur - 1]
        for ch in reversed(clean):
            if ch == "}":
                balance += 1
            elif ch == "{":
                if balance > 0:
                    balance -= 1
                else:
                    enclosing_opens.append(cur)
                    if len(enclosing_opens) >= 6:
                        break
        if len(enclosing_opens) >= 6:
            break

    # Prefer the innermost enclosing block whose header is a real function/method/test definition
    fallback_block: tuple[int, int, str, bool] | None = None
    for open_ln in enclosing_opens:
        sig_start = _find_sig_start(lines, open_ln)
        end_ln = _match_closing_brace(clean_lines, open_ln, sig_start + max_lines)
        if end_ln is None or end_ln < s or (end_ln - sig_start + 1) > max_lines:
            continue
        sym = _extract_brace_symbol_name(lines, sig_start, open_ln)
        if _is_def_header(lines, sig_start, open_ln):
            return min(s, sig_start), max(e, end_ln), sym, True
        if fallback_block is None:
            fallback_block = (min(s, sig_start), max(e, end_ln), sym, True)
    return fallback_block


def is_test_path(rel_path: str) -> bool:
    return bool(_TEST_PATH_RE.search(rel_path.replace("\\", "/")))


def expand_span_ast_complete(
    root_dir: Path,
    rel_path: str,
    start_line: int,
    end_line: int,
    *,
    max_lines: int = 110,
    file_cache: dict[str, tuple[list[str], list[tuple[int, int, str, bool]] | None]] | None = None,
) -> tuple[int, int, str, bool, list[str]]:
    """Expand [start_line, end_line] to the enclosing AST function/class (Python) or brace block.

    Returns (new_start, new_end, symbol_name, is_complete, file_lines). Never shrinks a larger span to a tiny stub.
    """
    cache = file_cache if file_cache is not None else {}
    cached = cache.get(rel_path)
    if cached is None:
        target = (root_dir / rel_path).resolve()
        if not target.is_file() or not target.is_relative_to(root_dir):
            return start_line, end_line, "", False, []
        try:
            raw_text = target.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return start_line, end_line, "", False, []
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
        cache[rel_path] = cached

    lines, py_nodes = cached
    n_lines = len(lines)
    if n_lines == 0:
        return start_line, end_line, "", False, []

    s = max(1, min(n_lines, int(start_line)))
    e = max(s, min(n_lines, int(end_line)))

    if py_nodes is not None:
        min_fn_lines = 4 if (e - s) >= 5 else 1
        overlapping = [
            (sn, en, nm, is_cls)
            for (sn, en, nm, is_cls) in py_nodes
            if sn <= e and en >= s and (en - sn + 1) <= max_lines
        ]
        funcs = [x for x in overlapping if not x[3] and (x[1] - x[0] + 1) >= min_fn_lines]
        if funcs:
            best = max(funcs, key=lambda x: (min(x[1], e) - max(x[0], s), x[1] - x[0]))
            ns, ne = min(s, best[0]), max(e, best[1])
            if ne - ns + 1 <= max_lines:
                return ns, ne, best[2], True, lines
            return best[0], best[1], best[2], True, lines
        classes = [x for x in overlapping if x[3] and (x[1] - x[0] + 1) >= 6]
        if classes:
            best = max(classes, key=lambda x: (min(x[1], e) - max(x[0], s), x[1] - x[0]))
            ns, ne = min(s, best[0]), max(e, best[1])
            if ne - ns + 1 <= max_lines:
                return ns, ne, best[2], True, lines
            return best[0], best[1], best[2], True, lines
        return max(1, s - 8), min(n_lines, max(e + 12, s + 30)), "", False, lines

    ext = Path(rel_path).suffix.lower()
    if ext in _BRACE_EXTS:
        snapped = _expand_brace_block(lines, s, e, max_lines)
        if snapped is not None:
            return snapped[0], snapped[1], snapped[2], snapped[3], lines

    return max(1, s - 8), min(n_lines, min(e + 18, s + max_lines - 1)), "", False, lines


_GO_FAIL_PKG_RE = re.compile(r"^FAIL\t([^\s]+)", re.M)
_CARGO_COUNTS_RE = re.compile(r"(\d+)\s+passed;\s*(\d+)\s+failed;\s*(\d+)\s+ignored")


def _resolve_in_repo(root_dir: Path, raw_path: str, pkg_hints: tuple[str, ...] = ()) -> str | None:
    cleaned = raw_path.strip().strip("\"'")
    if not cleaned or "\x00" in cleaned:
        return None
    p = Path(cleaned)
    cand = p.resolve() if p.is_absolute() else (root_dir / p).resolve()
    if cand.is_file() and cand.is_relative_to(root_dir):
        rel = str(cand.relative_to(root_dir))
        if not _has_skipped_dir_part(Path(rel).parts):
            return rel

    # Go `go test ./...` prints basename-only locations (`foo_test.go:12`); resolve via package hints or unique filename!
    if "/" not in cleaned and "\\" not in cleaned:
        for hint in pkg_hints:
            parts = [seg for seg in hint.strip("/").split("/") if seg]
            for start in range(len(parts)):
                sub = root_dir.joinpath(*parts[start:], cleaned).resolve()
                if sub.is_file() and sub.is_relative_to(root_dir):
                    rel = str(sub.relative_to(root_dir))
                    if not _has_skipped_dir_part(Path(rel).parts):
                        return rel
        matches: list[str] = []
        for f in root_dir.rglob(cleaned):
            if not f.is_file():
                continue
            rel = str(f.relative_to(root_dir))
            if _has_skipped_dir_part(Path(rel).parts):
                continue
            matches.append(rel)
            if len(matches) > 1:
                break
        if len(matches) == 1:
            return matches[0]
    return None


def _extract_pass_summary(output: str) -> str:
    m = _PYTEST_SUMMARY_RE.findall(output)
    if m:
        return m[-1].strip()
    m2 = _CARGO_SUMMARY_RE.findall(output)
    if m2:
        tot_p = tot_f = tot_i = 0
        counted = False
        for _status, rest in m2:
            mc = _CARGO_COUNTS_RE.search(rest)
            if mc:
                tot_p += int(mc.group(1))
                tot_f += int(mc.group(2))
                tot_i += int(mc.group(3))
                counted = True
        if counted:
            ign = f"; {tot_i} ignored" if tot_i else ""
            return f"cargo ok: {tot_p} passed; {tot_f} failed{ign}"
        status, rest = m2[-1]
        return f"cargo {status}: {rest.strip()}"
    m_bun = _BUN_SUMMARY_RE.findall(output)
    if m_bun:
        return " ".join(m_bun[-1].split())
    m_vit = _VITEST_SUMMARY_RE.findall(output)
    if m_vit:
        return " ".join(m_vit[-1].split())
    m_go = _GO_OK_SUMMARY_RE.findall(output)
    if m_go:
        return " ".join(m_go[-1].split()) if len(m_go) == 1 else f"go test ok ({len(m_go)} pkgs)"
    for ln in reversed(output.splitlines()):
        s = ln.strip()
        if s and not set(s).issubset({".", "=", "-", " "}):
            return " ".join(s.split())[:140]
    return "ok"


def _extract_compact_errors(output: str, max_chars: int = 4500) -> str:
    lines = output.splitlines()
    # If output is already tiny, return it intact!
    if len(output) <= min(2200, max_chars):
        return output.strip()

    kept: list[str] = []
    # Find short test summary / error lines with a 2-line context window
    hit_indices: set[int] = set()
    in_short_summary = False
    for i, ln in enumerate(lines):
        if "short test summary info" in ln.lower():
            in_short_summary = True
        if in_short_summary:
            hit_indices.add(i)
            continue
        if _ERROR_KEEP_RE.search(ln):
            for j in range(max(0, i - 1), min(len(lines), i + 3)):
                hit_indices.add(j)

    if not hit_indices:
        # Unknown runner format -> return the last lines under budget
        tail = "\n".join(lines[-50:])
        return tail[-max_chars:]

    prev_idx = -2
    used = 0
    for i in sorted(hit_indices):
        ln = lines[i]
        if i > prev_idx + 1 and kept:
            kept.append("...")
            used += 4
        prev_idx = i
        if used + len(ln) + 1 > max_chars:
            kept.append(f"... [{len(hit_indices) - len(kept)} diagnostic lines omitted]")
            break
        kept.append(ln)
        used += len(ln) + 1
    return "\n".join(kept).strip()


def _extract_in_repo_frames(root_dir: Path, output: str) -> list[tuple[str, int]]:
    """Extract ordered, deduplicated in-repo (rel_path, line_no) frames prioritizing implementation over tests."""
    # Associate Go `FAIL\t<mod>/<pkg>` hints per output block so two packages with identically named tests stay distinct
    sections: list[tuple[str, tuple[str, ...]]] = []
    buf: list[str] = []
    for ln in output.splitlines():
        m_pkg = _GO_FAIL_PKG_RE.match(ln)
        if m_pkg:
            buf.append(ln)
            sections.append(("\n".join(buf), (m_pkg.group(1),)))
            buf = []
        else:
            buf.append(ln)
    if buf:
        all_hints = tuple(dict.fromkeys(_GO_FAIL_PKG_RE.findall(output)))
        sections.append(("\n".join(buf), all_hints))

    raw_hits: list[tuple[str, int]] = []
    for sec_text, pkg_hints in sections:
        for regex in (_PY_TB_RE, _RUST_LOC_RE, _TSC_LOC_RE, _COLON_LOC_RE):
            for m in regex.finditer(sec_text):
                rel = _resolve_in_repo(root_dir, m.group(1), pkg_hints=pkg_hints)
                if rel is None:
                    continue
                try:
                    ln = int(m.group(2))
                except ValueError:
                    continue
                if ln >= 1:
                    raw_hits.append((rel, ln))

    # Deduplicate exact (rel, ln) preserving order; also prioritize deepest frames (impl frames first, then tests)
    seen: set[tuple[str, int]] = set()
    impl_frames: list[tuple[str, int]] = []
    test_frames: list[tuple[str, int]] = []
    # Iterate in reverse so innermost traceback frames come first, while keeping distinct files
    for rel, ln in reversed(raw_hits):
        if (rel, ln) in seen:
            continue
        seen.add((rel, ln))
        if is_test_path(rel):
            test_frames.append((rel, ln))
        else:
            impl_frames.append((rel, ln))

    # Interleave: up to 4 impl frames + 2 test frames (so agent sees BOTH the broken impl AND the failing test!)
    ordered: list[tuple[str, int]] = []
    ordered.extend(impl_frames[:4])
    ordered.extend(test_frames[:3])
    for f in impl_frames[4:] + test_frames[3:]:
        if f not in ordered:
            ordered.append(f)
    return ordered


def _module_to_rel_path(root_dir: Path, module_name: str) -> str | None:
    """Resolve a dotted Python import path (stripping optional repo-alias prefix) to a real file in root_dir."""
    parts = [p for p in module_name.split(".") if p]
    if not parts:
        return None
    # Try full path first, then strip a leading package alias (e.g. `pkg.sub.mod` -> `sub/mod.py`), across root and `src/`
    bases = [root_dir]
    src_dir = root_dir / "src"
    if src_dir.is_dir():
        bases.append(src_dir)
    for base in bases:
        for start in range(min(2, len(parts))):
            sub = parts[start:]
            cand_py = base.joinpath(*sub).with_suffix(".py")
            if cand_py.is_file():
                return str(cand_py.relative_to(root_dir))
            cand_init = base.joinpath(*sub, "__init__.py")
            if cand_init.is_file():
                return str(cand_init.relative_to(root_dir))
    return None


def _follow_init_reexport(root_dir: Path, init_rel: str, sym_name: str) -> str | None:
    """Follow one package `__init__.py` re-export hop (e.g. `from .write_guard import check_operation_approval`)."""
    if not init_rel.endswith("__init__.py"):
        return None
    init_path = (root_dir / init_rel).resolve()
    pkg_dir = init_path.parent
    try:
        tree = ast.parse(init_path.read_text(encoding="utf-8", errors="ignore"))
    except (OSError, SyntaxError):
        return None
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom):
            continue
        names = {alias.asname or alias.name: alias.name for alias in node.names}
        if sym_name not in names:
            continue
        if node.level and node.module:
            base = pkg_dir
            for _ in range(max(0, node.level - 1)):
                base = base.parent
            cand = (base / Path(*node.module.split("."))).with_suffix(".py")
            if cand.is_file() and cand.is_relative_to(root_dir):
                return str(cand.relative_to(root_dir))
        elif node.module:
            rel = _module_to_rel_path(root_dir, node.module)
            if rel and rel != init_rel:
                return rel
    return None


_CALL_IDENT_RE = re.compile(r"\b([A-Za-z_$][A-Za-z0-9_$]*)\s*\(")
_METHOD_CALL_RE = re.compile(r"(?:\.|::|->)\s*([A-Za-z_$][A-Za-z0-9_$]*)\s*\(")
_TS_IMPORT_FROM_RE = re.compile(
    r"""import\s+(?:type\s+)?(?:\{([^}]+)\}|([A-Za-z_$][A-Za-z0-9_$]*)|\*\s+as\s+([A-Za-z_$][A-Za-z0-9_$]*))\s+from\s+["']([^"']+)["']""",
    re.S,
)
_TS_REQUIRE_RE = re.compile(
    r"""(?:const|let|var)\s+(?:\{([^}]+)\}|([A-Za-z_$][A-Za-z0-9_$]*))\s*=\s*require\(\s*["']([^"']+)["']\s*\)"""
)
_TS_REEXPORT_NAMED_RE = re.compile(r"""export\s+\{([^}]+)\}\s+from\s+["']([^"']+)["']""", re.S)
_TS_REEXPORT_STAR_RE = re.compile(r"""export\s+\*\s+from\s+["']([^"']+)["']""")
_RUST_USE_RE = re.compile(r"""use\s+(crate|super)::([A-Za-z0-9_:,\s{}*]+);""")
_CPP_INCLUDE_RE = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.M)
_NON_PY_IGNORE_CALLS = frozenset(
    {
        "if",
        "for",
        "while",
        "switch",
        "catch",
        "return",
        "sizeof",
        "typeof",
        "expect",
        "describe",
        "it",
        "test",
        "beforeEach",
        "afterEach",
        "beforeAll",
        "afterAll",
        "toBe",
        "toEqual",
        "toStrictEqual",
        "toContain",
        "toThrow",
        "toMatch",
        "toHaveBeenCalled",
        "assert",
        "assert_eq",
        "assert_ne",
        "println",
        "eprintln",
        "format",
        "vec",
        "Some",
        "None",
        "Ok",
        "Err",
        "unwrap",
        "clone",
        "into",
        "from",
        "len",
        "push",
        "Errorf",
        "Fatalf",
        "Fatal",
        "Error",
        "Logf",
        "Run",
        "Sprintf",
        "Printf",
        "Equal",
        "REQUIRE",
        "CHECK",
        "EXPECT_EQ",
        "ASSERT_EQ",
    }
)


def _find_brace_def_line(
    root_dir: Path,
    rel_file: str,
    sym_name: str,
    file_cache: dict[str, tuple[list[str], list[tuple[int, int, str, bool]] | None]],
    *,
    max_line: int | None = None,
) -> int | None:
    """Locate the 1-based definition line of `sym_name` inside a C/C++/Rust/Go/TS/JS file."""
    _, _, _, _, lines = expand_span_ast_complete(root_dir, rel_file, 1, 1, file_cache=file_cache)
    if not lines:
        return None
    limit = min(len(lines), max_line) if max_line is not None else len(lines)
    esc = re.escape(sym_name)
    exact_pats = (
        re.compile(
            rf"^\s*(?:export\s+)?(?:default\s+)?(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?"
            rf"(?:fn\s+|func\s+(?:\([^)]*\)\s+)?|function\s+|class\s+|struct\s+|enum\s+|trait\s+|interface\s+|type\s+){esc}\b"
        ),
        re.compile(rf"^\s*(?:export\s+)?(?:const|let|var)\s+{esc}\b\s*(?::[^=]+)?="),
        re.compile(rf"^\s*(?:public|private|protected|static|async|inline|extern|const|virtual|constexpr|\s)*[A-Za-z_][A-Za-z0-9_:*&<>\s]{{0,48}}\b(?:[A-Za-z_][A-Za-z0-9_]*::)?{esc}\s*\("),
        re.compile(rf"^\s*(?:public|private|protected|static|async|\s)*{esc}\s*\([^;]*\{{"),
    )
    fallback_ln: int | None = None
    for idx in range(limit):
        ln_txt = lines[idx]
        if sym_name not in ln_txt:
            continue
        stripped = ln_txt.strip()
        if stripped.startswith(("//", "/*", "*", "return ", "import ", "use ")):
            continue
        if exact_pats[0].match(ln_txt) or exact_pats[1].match(ln_txt) or exact_pats[3].match(ln_txt):
            return idx + 1
        if exact_pats[2].match(ln_txt) and not stripped.endswith(";"):
            return idx + 1
        if exact_pats[2].match(ln_txt) and fallback_ln is None:
            fallback_ln = idx + 1
    return fallback_ln


def _resolve_ts_specifier(root_dir: Path, from_file: Path, spec: str) -> str | None:
    """Resolve a TS/JS relative or `@/` / `src/` import specifier to an in-repo file."""
    spec_clean = spec.strip()
    if not spec_clean:
        return None
    bases: list[Path] = []
    if spec_clean.startswith("."):
        bases.append((from_file.parent / spec_clean).resolve())
    elif spec_clean.startswith("@/"):
        tail = spec_clean[2:]
        bases.append((root_dir / "src" / tail).resolve())
        bases.append((root_dir / tail).resolve())
    elif spec_clean.startswith("src/"):
        bases.append((root_dir / spec_clean).resolve())
    else:
        return None

    for base in bases:
        # Handle ESM `.js` specifiers pointing to `.ts`/`.tsx` sources
        stem_variants = [base]
        if base.suffix in (".js", ".mjs", ".cjs"):
            stem_variants.append(base.with_suffix(""))
        for cand_base in stem_variants:
            if cand_base.is_file() and cand_base.is_relative_to(root_dir):
                return str(cand_base.relative_to(root_dir))
            for ext in (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs"):
                f_ext = Path(f"{cand_base}{ext}")
                if f_ext.is_file() and f_ext.is_relative_to(root_dir):
                    return str(f_ext.relative_to(root_dir))
            for idx_name in ("index.ts", "index.tsx", "index.js", "index.jsx"):
                f_idx = cand_base / idx_name
                if f_idx.is_file() and f_idx.is_relative_to(root_dir):
                    return str(f_idx.relative_to(root_dir))
    return None


def _follow_ts_barrel(root_dir: Path, barrel_rel: str, sym_name: str) -> tuple[str, str] | None:
    """Follow one `index.ts`/`index.js` barrel re-export hop (`export { orig as alias } from './impl'`)."""
    barrel_path = (root_dir / barrel_rel).resolve()
    if barrel_path.stem != "index":
        return None
    try:
        src = barrel_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    for m in _TS_REEXPORT_NAMED_RE.finditer(src):
        names_raw, spec = m.group(1), m.group(2)
        for item in names_raw.split(","):
            parts = [p.strip() for p in re.split(r"\s+as\s+", item.strip()) if p.strip()]
            if not parts:
                continue
            orig_nm = parts[0]
            exported_nm = parts[-1]
            if exported_nm == sym_name:
                target = _resolve_ts_specifier(root_dir, barrel_path, spec)
                if target and target != barrel_rel:
                    return target, orig_nm
    for m in _TS_REEXPORT_STAR_RE.finditer(src):
        target = _resolve_ts_specifier(root_dir, barrel_path, m.group(1))
        if target and target != barrel_rel:
            t_path = root_dir / target
            try:
                if re.search(rf"\b{re.escape(sym_name)}\b", t_path.read_text(encoding="utf-8", errors="ignore")):
                    return target, sym_name
            except OSError:
                continue
    return None


def _extract_span_calls(lines: list[str], start_line: int, end_line: int) -> tuple[list[str], list[str]]:
    direct: list[str] = []
    methods: list[str] = []
    for i in range(max(1, start_line), min(len(lines), end_line) + 1):
        clean = _strip_comments_and_strings(lines[i - 1])
        for m in _CALL_IDENT_RE.finditer(clean):
            nm = m.group(1)
            if nm not in _NON_PY_IGNORE_CALLS and nm not in direct:
                direct.append(nm)
        for m in _METHOD_CALL_RE.finditer(clean):
            nm = m.group(1)
            if nm not in _NON_PY_IGNORE_CALLS and nm not in methods:
                methods.append(nm)
    return direct, methods


def _resolve_ts_callees(
    root_dir: Path,
    test_rel: str,
    test_start: int,
    test_end: int,
    file_cache: dict[str, tuple[list[str], list[tuple[int, int, str, bool]] | None]],
) -> list[tuple[str, int, str]]:
    target = (root_dir / test_rel).resolve()
    try:
        src = target.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []
    lines = src.splitlines()
    imported: dict[str, tuple[str, str]] = {}
    imported_files: list[str] = []

    def _register(local_nm: str, orig_nm: str, rel_mod: str) -> None:
        if is_test_path(rel_mod):
            return
        followed = _follow_ts_barrel(root_dir, rel_mod, orig_nm)
        resolved_mod, target_sym = followed if followed else (rel_mod, orig_nm)
        if is_test_path(resolved_mod):
            return
        imported[local_nm] = (resolved_mod, target_sym)
        if resolved_mod not in imported_files:
            imported_files.append(resolved_mod)

    for m in _TS_IMPORT_FROM_RE.finditer(src):
        named_raw, def_nm, ns_nm, spec = m.group(1), m.group(2), m.group(3), m.group(4)
        rel_mod = _resolve_ts_specifier(root_dir, target, spec)
        if not rel_mod:
            continue
        if named_raw:
            for item in named_raw.split(","):
                item = re.sub(r"^type\s+", "", item.strip())
                if not item:
                    continue
                parts = [p.strip() for p in re.split(r"\s+as\s+", item) if p.strip()]
                orig = parts[0]
                local = parts[-1]
                _register(local, orig, rel_mod)
        if def_nm:
            _register(def_nm, def_nm, rel_mod)
        if ns_nm and not is_test_path(rel_mod) and rel_mod not in imported_files:
            imported_files.append(rel_mod)

    for m in _TS_REQUIRE_RE.finditer(src):
        named_raw, def_nm, spec = m.group(1), m.group(2), m.group(3)
        rel_mod = _resolve_ts_specifier(root_dir, target, spec)
        if not rel_mod:
            continue
        if named_raw:
            for item in named_raw.split(","):
                parts = [p.strip() for p in item.split(":") if p.strip()]
                if parts:
                    _register(parts[-1], parts[0], rel_mod)
        elif def_nm:
            _register(def_nm, def_nm, rel_mod)

    direct, methods = _extract_span_calls(lines, test_start, test_end)
    resolved: list[tuple[str, int, str]] = []
    seen: set[tuple[str, str]] = set()
    for nm in direct:
        if nm in imported:
            rel_f, orig = imported[nm]
            ln = _find_brace_def_line(root_dir, rel_f, orig, file_cache)
            if ln is not None and (rel_f, orig) not in seen:
                seen.add((rel_f, orig))
                resolved.append((rel_f, ln, orig))
                if len(resolved) >= 2:
                    return resolved
    if not resolved:
        for nm in [*direct, *methods]:
            for rel_f in imported_files:
                ln = _find_brace_def_line(root_dir, rel_f, nm, file_cache)
                if ln is not None and (rel_f, nm) not in seen:
                    seen.add((rel_f, nm))
                    resolved.append((rel_f, ln, nm))
                    break
            if len(resolved) >= 2:
                break
    return resolved


def _resolve_rust_callees(
    root_dir: Path,
    test_rel: str,
    test_start: int,
    test_end: int,
    file_cache: dict[str, tuple[list[str], list[tuple[int, int, str, bool]] | None]],
) -> list[tuple[str, int, str]]:
    target = (root_dir / test_rel).resolve()
    try:
        src = target.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []
    lines = src.splitlines()
    direct, methods = _extract_span_calls(lines, test_start, test_end)
    resolved: list[tuple[str, int, str]] = []
    seen: set[tuple[str, str]] = set()

    # 1) Same-file `#[cfg(test)] mod tests` -> resolve functions defined above `mod tests`
    mod_tests_ln = None
    for idx, ln_txt in enumerate(lines, 1):
        if re.match(r"^\s*(?:#\[cfg\(test\)\]|mod\s+tests\b)", ln_txt):
            if idx <= test_start:
                mod_tests_ln = idx
    if mod_tests_ln is not None and test_start >= mod_tests_ln:
        for nm in [*direct, *methods]:
            ln = _find_brace_def_line(root_dir, test_rel, nm, file_cache, max_line=mod_tests_ln - 1)
            if ln is not None and (test_rel, nm) not in seen:
                seen.add((test_rel, nm))
                resolved.append((test_rel, ln, nm))
                if len(resolved) >= 2:
                    return resolved

    # 2) Cross-file `use crate::...` / `use super::...`
    cand_files: list[str] = []
    for m in _RUST_USE_RE.finditer(src):
        root_kw, path_tail = m.group(1), m.group(2)
        seg = path_tail.split("{", 1)[0].strip().rstrip(":")
        parts = [p.strip() for p in seg.split("::") if p.strip() and p.strip() != "*"]
        if not parts:
            continue
        base_dirs = [root_dir / "src"] if root_kw == "crate" else [target.parent, target.parent.parent]
        for base_dir in base_dirs:
            for depth in (len(parts), max(1, len(parts) - 1)):
                sub = parts[:depth]
                for cand in (base_dir.joinpath(*sub).with_suffix(".rs"), base_dir.joinpath(*sub, "mod.rs")):
                    if cand.is_file() and cand.is_relative_to(root_dir):
                        rel_c = str(cand.relative_to(root_dir))
                        if rel_c != test_rel and rel_c not in cand_files:
                            cand_files.append(rel_c)
    for nm in [*direct, *methods]:
        for rel_f in cand_files:
            ln = _find_brace_def_line(root_dir, rel_f, nm, file_cache)
            if ln is not None and (rel_f, nm) not in seen:
                seen.add((rel_f, nm))
                resolved.append((rel_f, ln, nm))
                break
        if len(resolved) >= 2:
            break
    return resolved


def _resolve_go_callees(
    root_dir: Path,
    test_rel: str,
    test_start: int,
    test_end: int,
    file_cache: dict[str, tuple[list[str], list[tuple[int, int, str, bool]] | None]],
) -> list[tuple[str, int, str]]:
    target = (root_dir / test_rel).resolve()
    try:
        lines = target.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return []
    direct, methods = _extract_span_calls(lines, test_start, test_end)
    siblings = [
        str(p.relative_to(root_dir))
        for p in sorted(target.parent.glob("*.go"))
        if p.is_file() and not p.name.endswith("_test.go")
    ]
    resolved: list[tuple[str, int, str]] = []
    seen: set[tuple[str, str]] = set()
    for nm in [*direct, *methods]:
        for rel_f in siblings:
            ln = _find_brace_def_line(root_dir, rel_f, nm, file_cache)
            if ln is not None and (rel_f, nm) not in seen:
                seen.add((rel_f, nm))
                resolved.append((rel_f, ln, nm))
                break
        if len(resolved) >= 2:
            break
    return resolved


def _resolve_cpp_callees(
    root_dir: Path,
    src_rel: str,
    span_start: int,
    span_end: int,
    file_cache: dict[str, tuple[list[str], list[tuple[int, int, str, bool]] | None]],
) -> list[tuple[str, int, str]]:
    target = (root_dir / src_rel).resolve()
    try:
        src = target.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []
    lines = src.splitlines()
    direct, methods = _extract_span_calls(lines, span_start, span_end)
    cand_files: list[str] = []
    for m in _CPP_INCLUDE_RE.finditer(src):
        inc = m.group(1)
        for base in (target.parent, root_dir, root_dir / "include", root_dir / "src"):
            cand = (base / inc).resolve()
            if cand.is_file() and cand.is_relative_to(root_dir):
                # Prefer sibling .cpp/.cc/.c implementation over 1-line .h/.hpp prototype (header stays as fallback)
                for ext in (".cpp", ".cc", ".c"):
                    for impl_cand in (cand.with_suffix(ext), root_dir / "src" / f"{cand.stem}{ext}"):
                        if impl_cand.is_file() and impl_cand.is_relative_to(root_dir):
                            rel_i = str(impl_cand.relative_to(root_dir))
                            if rel_i != src_rel and rel_i not in cand_files:
                                cand_files.append(rel_i)
                rel_h = str(cand.relative_to(root_dir))
                if rel_h != src_rel and rel_h not in cand_files:
                    cand_files.append(rel_h)
                break
    resolved: list[tuple[str, int, str]] = []
    seen: set[tuple[str, str]] = set()
    for nm in [*direct, *methods]:
        for rel_f in cand_files:
            ln = _find_brace_def_line(root_dir, rel_f, nm, file_cache)
            if ln is not None and (rel_f, nm) not in seen:
                seen.add((rel_f, nm))
                resolved.append((rel_f, ln, nm))
                break
        if len(resolved) >= 2:
            break
    return resolved


def _resolve_test_callees(
    root_dir: Path,
    test_rel: str,
    test_start: int,
    test_end: int,
    file_cache: dict[str, tuple[list[str], list[tuple[int, int, str, bool]] | None]],
) -> list[tuple[str, int, str]]:
    """Resolve imported/same-package in-repo callees from failing test/compile frames across Python, TS/JS, Rust, Go, and C/C++."""
    ext = Path(test_rel).suffix.lower()
    if ext in _TS_JS_EXTS:
        return _resolve_ts_callees(root_dir, test_rel, test_start, test_end, file_cache)
    if ext == ".rs":
        return _resolve_rust_callees(root_dir, test_rel, test_start, test_end, file_cache)
    if test_rel.endswith("_test.go"):
        return _resolve_go_callees(root_dir, test_rel, test_start, test_end, file_cache)
    if ext in _CPP_EXTS:
        return _resolve_cpp_callees(root_dir, test_rel, test_start, test_end, file_cache)
    if ext != ".py":
        return []
    target = (root_dir / test_rel).resolve()
    if not target.is_file():
        return []
    try:
        src = target.read_text(encoding="utf-8", errors="ignore")
        tree = ast.parse(src)
    except (OSError, SyntaxError):
        return []

    # Map local imported names -> (repo_rel_file, original_symbol_name)
    imported: dict[str, tuple[str, str]] = {}
    imported_files: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            rel_mod = _module_to_rel_path(root_dir, node.module)
            if rel_mod and not is_test_path(rel_mod):
                if rel_mod not in imported_files:
                    imported_files.append(rel_mod)
                for alias in node.names:
                    local_nm = alias.asname or alias.name
                    resolved_mod = rel_mod
                    if rel_mod.endswith("__init__.py"):
                        followed = _follow_init_reexport(root_dir, rel_mod, alias.name)
                        if followed and not is_test_path(followed):
                            resolved_mod = followed
                            if resolved_mod not in imported_files:
                                imported_files.append(resolved_mod)
                    imported[local_nm] = (resolved_mod, alias.name)
            else:
                # Handle `from pkg.sub import module_name`
                for alias in node.names:
                    rel_sub = _module_to_rel_path(root_dir, f"{node.module}.{alias.name}")
                    if rel_sub and not is_test_path(rel_sub):
                        local_nm = alias.asname or alias.name
                        imported[local_nm] = (rel_sub, alias.name)
                        if rel_sub not in imported_files:
                            imported_files.append(rel_sub)

    # Collect direct function calls and attribute method calls inside the failing test function span
    direct_calls: list[str] = []
    method_calls: list[str] = []
    _IGNORE_METHODS = frozenset(
        {
            "assertEqual",
            "assertNotEqual",
            "assertTrue",
            "assertFalse",
            "assertIs",
            "assertIsNot",
            "assertIsNone",
            "assertIsNotNone",
            "assertIn",
            "assertNotIn",
            "assertRaises",
            "assertRaisesRegex",
            "raises",
            "subTest",
            "append",
            "extend",
            "get",
            "items",
            "keys",
            "values",
            "strip",
            "split",
            "join",
            "format",
            "add",
            "update",
            "pop",
        }
    )
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        ln = int(getattr(node, "lineno", 0) or 0)
        if not (test_start <= ln <= test_end):
            continue
        fn = node.func
        if isinstance(fn, ast.Name):
            if fn.id in imported and fn.id not in direct_calls:
                direct_calls.append(fn.id)
        elif isinstance(fn, ast.Attribute):
            if fn.attr not in _IGNORE_METHODS and not fn.attr.startswith("assert") and fn.attr not in method_calls:
                method_calls.append(fn.attr)

    resolved: list[tuple[str, int, str]] = []
    seen_targets: set[tuple[str, str]] = set()

    def _find_def_line(rel_file: str, sym_name: str, prefer_func: bool = True) -> int | None:
        _, _, _, _, lines = expand_span_ast_complete(root_dir, rel_file, 1, 1, file_cache=file_cache)
        cached = file_cache.get(rel_file)
        if not cached or not cached[1]:
            return None
        matches = [(sn, en, nm, is_cls) for (sn, en, nm, is_cls) in cached[1] if nm == sym_name]
        if not matches:
            return None
        if prefer_func:
            fn_m = [m for m in matches if not m[3]]
            if fn_m:
                return fn_m[0][0]
        return matches[0][0]

    # 1) Direct imported function calls (highest precision — skip pure dataclass/exception constructors if a real function was also called)
    fn_direct: list[tuple[str, int, str]] = []
    cls_direct: list[tuple[str, int, str]] = []
    for name in direct_calls:
        rel_file, orig_sym = imported[name]
        cached_check = _find_def_line(rel_file, orig_sym, prefer_func=True)
        if cached_check is None:
            continue
        # Check whether orig_sym is a function vs class
        py_nodes = (file_cache.get(rel_file) or ([], []))[1] or []
        is_cls = any(sn == cached_check and is_c for sn, _, nm, is_c in py_nodes if nm == orig_sym)
        entry = (rel_file, cached_check, orig_sym)
        if (rel_file, orig_sym) not in seen_targets:
            seen_targets.add((rel_file, orig_sym))
            if is_cls:
                cls_direct.append(entry)
            else:
                fn_direct.append(entry)

    resolved.extend(fn_direct[:2])

    # 2) Method calls (e.g. `self.service.login(...)`) resolved against imported in-repo modules!
    if not resolved and method_calls:
        for meth in method_calls:
            for rel_file in imported_files:
                ln_def = _find_def_line(rel_file, meth, prefer_func=True)
                if ln_def is not None and (rel_file, meth) not in seen_targets:
                    seen_targets.add((rel_file, meth))
                    resolved.append((rel_file, ln_def, meth))
                    break
            if len(resolved) >= 2:
                break

    if not resolved and cls_direct:
        resolved.extend(cls_direct[:1])
    return resolved


def run_verify(
    command: list[str],
    *,
    cwd: str | Path | None = None,
    budget_chars: int = 16_000,
    max_frames: int = 8,
    raw_on_fail: bool = False,
) -> dict[str, Any]:
    """Run a build/lint/test command; emit 1 line on PASS, or compact errors + AST-complete failing frames on FAIL."""
    if not command:
        raise ValueError("Provide a command after `verify -- <cmd...>`")
    root_dir = Path(cwd or os.getcwd()).expanduser().resolve()
    t0 = time.perf_counter()
    proc = subprocess.run(
        command,
        cwd=str(root_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
    )
    elapsed_s = round(time.perf_counter() - t0, 2)
    output = proc.stdout or ""
    rc = int(proc.returncode)

    if rc == 0:
        summary = _extract_pass_summary(output)
        text = f"PASS [{elapsed_s:.2f}s | {summary}]"
        return {
            "passed": True,
            "returncode": 0,
            "elapsed_s": elapsed_s,
            "summary": summary,
            "frames": [],
            "text": text,
        }

    frames = _extract_in_repo_frames(root_dir, output)
    failed_ids = list(dict.fromkeys(_PYTEST_FAILED_ID_RE.findall(output)))
    err_budget = min(4800, max(2000, int(budget_chars * 0.38)))
    compact_err = output.strip() if raw_on_fail else _extract_compact_errors(output, max_chars=err_budget)

    # Splice complete enclosing AST blocks for failing in-repo frames + auto-resolved test callees!
    file_cache: dict[str, tuple[list[str], list[tuple[int, int, str, bool]] | None]] = {}
    emitted_spans: list[tuple[str, int, int]] = []
    frame_blocks: list[str] = []
    spliced_meta: list[dict[str, Any]] = []
    used = len(compact_err) + 200

    # Group failing line numbers per file so multiple error lines in one function all get `>>>` markers
    lines_by_file: dict[str, set[int]] = defaultdict(set)
    for rel, ln in frames:
        lines_by_file[rel].add(ln)

    # Expand failing test frames (plus inline Rust `#[cfg(test)]` & local C/C++ `#include` call sites) into impl callees!
    callee_queue: list[tuple[str, int, str]] = []
    test_spans_cache: dict[tuple[str, int], tuple[int, int]] = {}
    for rel, ln in frames:
        ext_rel = Path(rel).suffix.lower()
        if is_test_path(rel) or ext_rel == ".rs" or ext_rel in _CPP_EXTS:
            es_t, ee_t, _, _, _ = expand_span_ast_complete(root_dir, rel, ln, ln, max_lines=95, file_cache=file_cache)
            test_spans_cache[(rel, ln)] = (es_t, ee_t)
            for c_rel, c_ln, c_sym in _resolve_test_callees(root_dir, rel, es_t, ee_t, file_cache):
                if (c_rel, c_ln, c_sym) not in callee_queue:
                    callee_queue.append((c_rel, c_ln, c_sym))

    # Build ordered render list: (rel, ln, role_tag, is_callee)
    render_items: list[tuple[str, int, str, bool]] = []
    for rel, ln in frames:
        if not is_test_path(rel):
            render_items.append((rel, ln, f"impl:{ln}", False))
    for c_rel, c_ln, _c_sym in callee_queue:
        render_items.append((c_rel, c_ln, "callee-impl", True))
    for rel, ln in frames:
        if is_test_path(rel):
            render_items.append((rel, ln, f"test:{ln}", False))

    # Keep test slices tight around the failing assertion when many frames exist so ALL impl + test frames fit!
    test_max_lines = 28 if len(render_items) >= 5 else 60
    for rel, ln, role_tag, is_callee in render_items:
        if len(spliced_meta) >= max_frames or used >= budget_chars:
            break
        if any(er == rel and es <= ln <= ee for er, es, ee in emitted_spans):
            continue
        is_test_frame = (not is_callee) and is_test_path(rel)
        es, ee, sym, is_complete, file_lines = expand_span_ast_complete(
            root_dir, rel, ln, ln, max_lines=95, file_cache=file_cache
        )
        if not file_lines:
            continue
        if is_test_frame and (ee - es + 1) > test_max_lines:
            # Window tightly around the failing assertion line while keeping the test def header line!
            win_s = max(es, ln - (test_max_lines - 8))
            win_e = min(ee, ln + 7)
            es, ee, is_complete = win_s, win_e, False
        emitted_spans.append((rel, es, ee))
        marked_lines = set() if is_callee else lines_by_file[rel]
        body_rows = [
            f"{'>>> ' if i in marked_lines else '    '}{i}: {file_lines[i - 1]}"
            for i in range(es, ee + 1)
        ]
        body = "\n".join(body_rows)
        rem = budget_chars - used - 120
        if rem < 180:
            break
        if len(body) > rem:
            trimmed = body[:rem].rsplit("\n", 1)[0]
            shown = trimmed.count("\n") + 1
            body = trimmed + f"\n... [truncated; lines {es + shown}-{ee} omitted]"
            is_complete = False
        tag_parts = [p for p in (sym, "complete" if is_complete else "", role_tag) if p]
        hdr = f"=== {rel}:{es}-{ee} [{' | '.join(tag_parts)}] ==="
        frame_blocks.append(f"{hdr}\n{body}")
        spliced_meta.append({"path": rel, "line": ln, "start_line": es, "end_line": ee, "symbol": sym, "role": role_tag})
        used += len(hdr) + len(body) + 2

    parts = [
        f"FAIL [rc={rc} | {elapsed_s:.2f}s | {len(spliced_meta)} spliced frames | cmd={' '.join(command[:4])}]",
        "## ERRORS",
        compact_err,
    ]
    if frame_blocks:
        parts.append("## SPLICED FAILING CODE (>>> marks failing lines)")
        parts.extend(frame_blocks)
    if failed_ids:
        parts.append(f"## RERUN\npytest -q {' '.join(failed_ids[:8])}")

    text = "\n".join(parts)
    return {
        "passed": False,
        "returncode": rc,
        "elapsed_s": elapsed_s,
        "failed_ids": failed_ids,
        "frames": spliced_meta,
        "text": text,
    }


def _symbols_from_git_diff(root_dir: Path) -> list[str]:
    """Extract Python/code symbol names enclosing lines modified in `git diff` (staged + unstaged)."""
    changed: dict[str, set[int]] = defaultdict(set)
    # Keep the +++ b/... headers and hunk ranges stable across Git configurations.
    diff_args = [
        "git", "-c", "core.quotepath=false", "diff",
        "--no-ext-diff", "--no-color", "--src-prefix=a/", "--dst-prefix=b/", "--unified=0",
    ]
    for diff_cmd in (diff_args, [*diff_args, "--cached"]):
        p = subprocess.run(diff_cmd, cwd=str(root_dir), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        if p.returncode != 0:
            continue
        cur_file: str | None = None
        for ln in p.stdout.splitlines():
            mf = _DIFF_FILE_RE.match(ln)
            if mf:
                cur_file = mf.group(1).strip()
                continue
            mh = _DIFF_HUNK_RE.match(ln)
            if mh and cur_file:
                start = int(mh.group(1))
                cnt = int(mh.group(2)) if mh.group(2) is not None else 1
                for i in range(start, start + max(1, cnt)):
                    changed[cur_file].add(i)

    syms: list[str] = []
    file_cache: dict[str, tuple[list[str], list[tuple[int, int, str, bool]] | None]] = {}
    for rel, lns in changed.items():
        for ln in sorted(lns):
            _, _, sym, _, _ = expand_span_ast_complete(root_dir, rel, ln, ln, file_cache=file_cache)
            if sym and sym not in syms:
                syms.append(sym)
                if len(syms) >= 8:
                    return syms
    return syms


def _rg_word_matches(root_dir: Path, symbol: str, max_matches: int = 250) -> list[tuple[str, int, str]]:
    rg = shutil.which("rg")
    out: list[tuple[str, int, str]] = []
    if rg:
        cmd = [
            rg,
            "-n",
            "--no-heading",
            "--color=never",
            "-w",
            "--fixed-strings",
            symbol,
            ".",
        ]
        p = subprocess.run(cmd, cwd=str(root_dir), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, errors="replace")
        for line in p.stdout.splitlines():
            parts = line.split(":", 2)
            if len(parts) < 3:
                continue
            rel = parts[0].lstrip("./")
            if _has_skipped_dir_part(Path(rel).parts):
                continue
            try:
                ln = int(parts[1])
            except ValueError:
                continue
            out.append((rel, ln, parts[2]))
            if len(out) >= max_matches:
                break
        return out

    # Pure-Python fallback if rg is absent
    pat = re.compile(rf"\b{re.escape(symbol)}\b")
    for p in sorted(root_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = str(p.relative_to(root_dir))
        if _has_skipped_dir_part(Path(rel).parts):
            continue
        if p.stat().st_size > 1_000_000:
            continue
        try:
            for idx, ln in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                if pat.search(ln):
                    out.append((rel, idx, ln))
                    if len(out) >= max_matches:
                        return out
        except OSError:
            continue
    return out


def _enclosing_test_name(
    root_dir: Path,
    rel: str,
    ln: int,
    file_cache: dict[str, tuple[list[str], list[tuple[int, int, str, bool]] | None]],
) -> str:
    _, _, sym, _, _ = expand_span_ast_complete(root_dir, rel, ln, ln, max_lines=250, file_cache=file_cache)
    return sym


def _build_targeted_test_cmd(
    root_dir: Path,
    all_test_files: list[str],
    test_names_by_file: dict[str, list[str]],
) -> str:
    cmds: list[str] = []
    py_tests = [t for t in all_test_files if t.endswith(".py")]
    if py_tests:
        cmds.append(f"pytest -q {' '.join(py_tests[:12])}")

    ts_tests = [t for t in all_test_files if Path(t).suffix.lower() in _TS_JS_EXTS]
    if ts_tests:
        pkg_text = ""
        pkg_json = root_dir / "package.json"
        if pkg_json.is_file():
            try:
                pkg_text = pkg_json.read_text(encoding="utf-8", errors="ignore").lower()
            except OSError:
                pkg_text = ""
        if (root_dir / "bun.lock").is_file() or (root_dir / "bun.lockb").is_file() or '"bun test"' in pkg_text:
            cmds.append(f"bun test {' '.join(ts_tests[:12])}")
        elif any((root_dir / cfg).is_file() for cfg in ("vitest.config.ts", "vitest.config.js", "vitest.config.mts")) or '"vitest"' in pkg_text:
            cmds.append(f"npx vitest run {' '.join(ts_tests[:12])}")
        elif '"jest"' in pkg_text:
            cmds.append(f"npx jest {' '.join(ts_tests[:12])}")
        else:
            cmds.append(f"bun test {' '.join(ts_tests[:12])}")

    rs_tests = [t for t in all_test_files if t.endswith(".rs")]
    if rs_tests:
        rs_fns = list(dict.fromkeys(nm for t in rs_tests for nm in test_names_by_file.get(t, []) if nm))
        if rs_fns:
            cmds.append(f"cargo test {rs_fns[0]}")
        else:
            stem = Path(rs_tests[0]).stem
            cmds.append(f"cargo test --test {stem}" if rs_tests[0].startswith("tests/") else "cargo test")

    go_tests = [t for t in all_test_files if t.endswith("_test.go")]
    if go_tests:
        pkgs = sorted({f"./{Path(t).parent}" if str(Path(t).parent) != "." else "." for t in go_tests})
        go_fns = list(dict.fromkeys(nm for t in go_tests for nm in test_names_by_file.get(t, []) if nm.startswith("Test")))
        run_flag = f" -run '^({'|'.join(go_fns[:8])})$'" if go_fns else ""
        cmds.append(f"go test {' '.join(pkgs[:8])}{run_flag}")

    cpp_tests = [t for t in all_test_files if Path(t).suffix.lower() in _CPP_EXTS]
    if cpp_tests and (root_dir / "CMakeLists.txt").is_file():
        cmds.append(f"ctest --output-on-failure -R {Path(cpp_tests[0]).stem}")

    return "\n".join(cmds)


def run_impact(
    symbols: list[str],
    *,
    cwd: str | Path | None = None,
    from_diff: bool = False,
    budget_chars: int = 14_000,
    include_def: bool = True,
) -> dict[str, Any]:
    """Map blast radius for symbol(s): AST definition + every in-repo caller + exact covering test files."""
    t0 = time.perf_counter()
    root_dir = Path(cwd or os.getcwd()).expanduser().resolve()
    target_syms = [s.strip() for s in symbols if s.strip()]
    if from_diff:
        for s in _symbols_from_git_diff(root_dir):
            if s not in target_syms:
                target_syms.append(s)
    if not target_syms:
        raise ValueError("Provide at least one symbol name or pass --diff with uncommitted edits.")

    file_cache: dict[str, tuple[list[str], list[tuple[int, int, str, bool]] | None]] = {}
    all_test_files: list[str] = []
    test_names_by_file: dict[str, list[str]] = defaultdict(list)
    sections: list[str] = []
    sym_reports: list[dict[str, Any]] = []
    used = 0

    for sym in target_syms[:6]:
        matches = _rg_word_matches(root_dir, sym, max_matches=250)
        defs: list[tuple[str, int, str]] = []
        impl_callers: dict[str, list[tuple[int, str]]] = defaultdict(list)
        test_hits: dict[str, list[tuple[int, str]]] = defaultdict(list)

        for rel, ln, txt in matches:
            stripped = txt.strip()
            if rel.endswith((".md", ".txt", ".rst", ".json", ".yaml", ".yml", ".toml")):
                continue
            if is_test_path(rel):
                tname = _enclosing_test_name(root_dir, rel, ln, file_cache)
                test_hits[rel].append((ln, tname or stripped[:90]))
                if tname and tname not in test_names_by_file[rel]:
                    test_names_by_file[rel].append(tname)
                if rel not in all_test_files:
                    all_test_files.append(rel)
            elif _DEF_RE.match(txt) or _TS_CONST_FN_RE.match(txt) or _C_DEF_RE.match(txt):
                defs.append((rel, ln, stripped))
            elif not stripped.startswith(("#", "//", "/*", "*")):
                impl_callers[rel].append((ln, stripped[:110]))

        sec_lines = [f"## IMPACT: {sym} ({len(defs)} defs | {sum(len(v) for v in impl_callers.values())} callers across {len(impl_callers)} files | {len(test_hits)} test files)"]
        if include_def and defs and used < budget_chars - 600:
            d_rel, d_ln, _ = defs[0]
            es, ee, d_sym, is_complete, file_lines = expand_span_ast_complete(
                root_dir, d_rel, d_ln, d_ln, max_lines=80, file_cache=file_cache
            )
            if file_lines:
                body = "\n".join(f"{i}: {file_lines[i - 1]}" for i in range(es, ee + 1))
                max_def = min(3600, max(600, (budget_chars - used) // max(1, len(target_syms))))
                if len(body) > max_def:
                    trimmed = body[:max_def].rsplit("\n", 1)[0]
                    shown = trimmed.count("\n") + 1
                    body = trimmed + f"\n... [truncated; lines {es + shown}-{ee} omitted]"
                    is_complete = False
                tag = "complete" if is_complete else "def"
                sec_lines.append(f"=== DEF {d_rel}:{es}-{ee} [{d_sym or sym} | {tag}] ===\n{body}")

        if impl_callers:
            sec_lines.append("### Callers (update if signature/invariant changes)")
            for c_rel in sorted(impl_callers):
                for c_ln, c_txt in impl_callers[c_rel][:6]:
                    sec_lines.append(f"  {c_rel}:{c_ln}: {c_txt}")
                if len(impl_callers[c_rel]) > 6:
                    sec_lines.append(f"  ... (+{len(impl_callers[c_rel]) - 6} more in {c_rel})")

        if test_hits:
            sec_lines.append("### Covering Tests")
            for t_rel in sorted(test_hits):
                tnames = list(
                    dict.fromkeys(
                        nm
                        for _, nm in test_hits[t_rel]
                        if nm and (nm.startswith(("test_", "Test")) or t_rel.endswith(tuple(_TS_JS_EXTS)))
                    )
                )
                # Keep real test names (not raw source lines)
                clean_tnames = [nm for nm in tnames if nm in test_names_by_file.get(t_rel, [])]
                if clean_tnames:
                    sec_lines.append(f"  {t_rel}: {', '.join(clean_tnames[:8])}")
                else:
                    lns = ", ".join(str(ln) for ln, _ in test_hits[t_rel][:6])
                    sec_lines.append(f"  {t_rel}: L{lns}")

        block = "\n".join(sec_lines)
        sections.append(block)
        used += len(block) + 2
        sym_reports.append(
            {
                "symbol": sym,
                "definitions": [{"path": r, "line": ln} for r, ln, _ in defs],
                "caller_files": sorted(impl_callers),
                "caller_count": sum(len(v) for v in impl_callers.values()),
                "test_files": sorted(test_hits),
            }
        )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    header = f"# ane-semantic impact [{elapsed_ms}ms | {len(target_syms)} symbols | {len(all_test_files)} test files]"
    target_cmd = _build_targeted_test_cmd(root_dir, all_test_files, test_names_by_file)
    footer = f"\n## TARGETED TEST CMD\n{target_cmd}" if target_cmd else ""
    text = header + "\n" + "\n\n".join(sections) + footer
    return {
        "elapsed_ms": elapsed_ms,
        "symbols": sym_reports,
        "test_files": all_test_files,
        "text": text,
    }
