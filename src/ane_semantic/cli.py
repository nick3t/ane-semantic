"""Command-line interface for ane-semantic (context, mcp, daemon, add/roots/remove, maintain, schedule, probe, export, bench, index, search, ui)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import socket
import statistics
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from . import __version__

_BACKENDS = ("auto", "coreml_ane", "torch_cpu", "torch_gpu", "mock")


def _run_bench(rows: int, iters: int, backend: str, artifacts_dir: str | None) -> dict:
    import numpy as np

    from .ane_worker import AneEmbedderClient
    from .coreml_eg2 import resolve_backend
    from .metal_gallery import MetalInt8Gallery, cuda_available, metal_available, quantize_matrix_centered

    rng = np.random.default_rng(42)
    mat = rng.standard_normal((rows, 256), dtype=np.float32)
    q = rng.standard_normal((256,), dtype=np.float32)
    qi8, scales, mean256 = quantize_matrix_centered(mat)

    use_cuda_gallery = backend != "skip" and resolve_backend(backend) == "torch_gpu"
    gallery = MetalInt8Gallery("bench", qi8, scales, mean256, use_metal=True, use_cuda=use_cuda_gallery)
    try:
        gallery.scores_all_exact(q)
        gallery.search_centered(q, k=16)

        score_times: list[float] = []
        topk_times: list[float] = []
        for _ in range(iters):
            _, ms = gallery.scores_all_exact(q)
            score_times.append(ms)
            _, _, _, topk_ms = gallery.search_centered(q, k=16)
            topk_times.append(topk_ms)

        med_score = statistics.median(score_times)
        med_topk = statistics.median(topk_times)
        bytes_read = rows * 260
        gb_s = (bytes_read / (med_score / 1000.0)) / 1e9 if med_score > 0 else 0.0
        gallery_backend = gallery.backend_name
    finally:
        gallery.close()

    cpu_gallery = MetalInt8Gallery("cpu_ref", qi8[: min(rows, 4096)], scales[: min(rows, 4096)], mean256, use_metal=False)
    gpu_slice = MetalInt8Gallery(
        "gpu_ref",
        qi8[: min(rows, 4096)],
        scales[: min(rows, 4096)],
        mean256,
        use_metal=True,
        use_cuda=use_cuda_gallery,
    )
    try:
        s_cpu, _ = cpu_gallery.scores_all_exact(q)
        s_gpu, _ = gpu_slice.scores_all_exact(q)
        max_abs_diff = float(np.max(np.abs(s_cpu - s_gpu)))
    finally:
        gpu_slice.close()

    ane_report: dict = {"skipped": True}
    if backend != "skip":
        with AneEmbedderClient(backend=backend, artifacts_dir=artifacts_dir) as client:
            st = client.status()
            if st["ready"]:
                sample = "Zero-GPU Apple Neural Engine semantic embedding benchmark query."
                client.encode([sample], dim=768)
                enc_ms_list: list[float] = []
                ipc_ms_list: list[float] = []
                for _ in range(iters):
                    t0 = time.perf_counter()
                    _, meta = client.encode([sample], dim=768)
                    ipc_ms_list.append((time.perf_counter() - t0) * 1000.0)
                    enc_ms_list.append(float(meta["encode_ms"]))
                ane_report = {
                    "skipped": False,
                    "backend": st["active_backend"],
                    "compute_units": st["compute_units"],
                    "is_real_ane": st["is_real_ane"],
                    "metal_gpu_touched": st["metal_gpu_touched"],
                    "cuda_gpu_touched": st.get("cuda_gpu_touched", False),
                    "gpu_touched": st.get("gpu_touched", st["metal_gpu_touched"]),
                    "rss_mib": st["rss_mib"],
                    "encode_p50_ms": round(statistics.median(enc_ms_list), 3),
                    "ipc_p50_ms": round(statistics.median(ipc_ms_list), 3),
                }
                for extra_key in ("torch_dtype", "gpu_device", "gpu_name", "gpu_memory_mib", "cpu_threads"):
                    if extra_key in st:
                        ane_report[extra_key] = st[extra_key]
            else:
                ane_report = {"skipped": True, "reason": st["error"]}

    return {
        "metal_available": metal_available(),
        "cuda_available": cuda_available(),
        "gallery_backend": gallery_backend,
        "rows": rows,
        "iters": iters,
        "gallery_score_p50_ms": round(med_score, 4),
        "gallery_topk16_p50_ms": round(med_topk, 4),
        "effective_bandwidth_gb_s": round(gb_s, 2),
        "metal_vs_cpu_max_abs_diff": max_abs_diff,
        "gpu_vs_cpu_max_abs_diff": max_abs_diff,
        "ane_embedder": ane_report,
    }


def _parse_read_spec(spec: str) -> dict:
    """Parse 'path:start-end', 'path:line', or 'path' into a semantic_context read dict."""
    if ":" in spec:
        path_part, span = spec.rsplit(":", 1)
        if "-" in span:
            a, b = span.split("-", 1)
            if a.isdecimal() and b.isdecimal():
                return {"path": path_part, "start_line": int(a), "end_line": int(b)}
        elif span.isdecimal():
            ln = int(span)
            return {"path": path_part, "start_line": max(1, ln - 5), "end_line": ln + 35}
    return {"path": spec, "start_line": 1, "end_line": 100}


def _stdlib_daemon_socket_path(
    *,
    backend: str = "auto",
    artifacts_dir: str | None = None,
    compute_units: str = "CPU_AND_NE",
) -> Path:
    """Pure-stdlib duplicate of ane_worker.daemon_socket_path (zero numpy/coreml import overhead)."""
    cache_base = Path(os.getenv("ANE_SEMANTIC_CACHE_DIR", str(Path.home() / ".cache" / "ane-semantic"))).expanduser()
    art_key = str(Path(artifacts_dir).expanduser().resolve()) if artifacts_dir else "default"
    apple = sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64")
    norm_be = ("coreml_ane" if apple else "torch_cpu") if backend == "auto" else backend
    norm_cu = "CPU_ONLY" if norm_be == "torch_cpu" else ("GPU" if norm_be == "torch_gpu" else compute_units)
    gpu_dev = (os.getenv("ANE_SEMANTIC_GPU_DEVICE", "").strip() or "cuda:0") if norm_be == "torch_gpu" else ""
    key = f"{norm_be}|{norm_cu}|{art_key}|{cache_base}" + (f"|{gpu_dev}" if gpu_dev and gpu_dev != "cuda:0" else "")
    digest = hashlib.sha256(key.encode()).hexdigest()[:10]
    candidate = cache_base / "run" / f"ane-{norm_cu.lower()}-{digest}.sock"
    if len(str(candidate).encode("utf-8")) <= 94:
        return candidate
    uid = os.getuid() if hasattr(os, "getuid") else 0
    return Path("/tmp") / f"ane-sem-{uid}-{digest}.sock"


def _stdlib_unix_rpc(sock_path: Path, payload: dict[str, Any], timeout_s: float = 120.0) -> dict[str, Any]:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout_s)
        sock.connect(str(sock_path))
        sock.sendall((json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8"))
        sock.shutdown(socket.SHUT_WR)
        chunks: list[bytes] = []
        while True:
            buf = sock.recv(65536)
            if not buf:
                break
            chunks.append(buf)
    raw = b"".join(chunks).decode("utf-8").strip()
    if not raw:
        raise ConnectionError("Shared ANE daemon closed connection without reply")
    reply = json.loads(raw.splitlines()[0])
    if not reply.get("ok"):
        raise RuntimeError(reply.get("error", "Shared ANE daemon error"))
    return reply["result"]


def _add_context_args(p_ctx: argparse.ArgumentParser) -> None:
    p_ctx.add_argument("queries", nargs="*", help="One or more natural-language or symbol questions.")
    p_ctx.add_argument("--scope", default="auto", help="Registered root alias, 'auto' (match CWD, default), or 'all'.")
    p_ctx.add_argument("--repo", default=None, help="Optional repository path to pin without registering.")
    p_ctx.add_argument("-p", "--pattern", action="append", default=None, help="Repeatable explicit rg pattern.")
    p_ctx.add_argument("-s", "--symbol", action="append", default=None, help="Repeatable exact symbol lookup.")
    p_ctx.add_argument("-r", "--read", action="append", default=None, help="Repeatable 'path:start-end' slice.")
    p_ctx.add_argument("-n", "--namespace", choices=("all", "code", "doc", "image"), default="all")
    p_ctx.add_argument("-b", "--budget", type=int, default=None, help="Hard output character budget (default 12000; 18000 for 3+ queries).")
    p_ctx.add_argument("--callers", action="store_true", help="Include caller sites for symbol lookups.")
    p_ctx.add_argument("--backend", choices=_BACKENDS, default="auto")
    p_ctx.add_argument("--artifacts-dir", default=None)
    p_ctx.add_argument("--no-metal", "--no-gpu", dest="no_metal", action="store_true")
    p_ctx.add_argument("--json", action="store_true", help="Emit JSON metadata envelope instead of compact text.")


def _copy_to_clipboard(text: str) -> tuple[bool, str]:
    """Copy text to the system clipboard (macOS pbcopy, Linux wl-copy/xclip/xsel, Windows clip)."""
    candidates: list[list[str]] = []
    if sys.platform == "darwin":
        candidates.append(["pbcopy"])
    elif sys.platform.startswith("linux"):
        candidates.extend([["wl-copy"], ["xclip", "-selection", "clipboard"], ["xsel", "--clipboard", "--input"]])
    elif sys.platform == "win32":
        candidates.append(["clip"])
    for cmd in candidates:
        exe = shutil.which(cmd[0])
        if not exe:
            continue
        try:
            proc = subprocess.run([exe, *cmd[1:]], input=text.encode("utf-8"), capture_output=True, timeout=5.0)
            if proc.returncode == 0:
                return True, cmd[0]
        except (OSError, subprocess.SubprocessError):
            continue
    return False, "no clipboard tool found (pbcopy/wl-copy/xclip/xsel)"


def _emit_packet_output(res: dict[str, Any], *, as_json: bool, copy: bool) -> None:
    if copy:
        ok, tool_or_err = _copy_to_clipboard(str(res.get("text", "")))
        if as_json:
            res = dict(res)
            res.pop("_mcp_raw_text", None)
            res["copied"] = ok
            res["clipboard_tool"] = tool_or_err if ok else None
            print(json.dumps(res, indent=2))
            return
        if ok:
            chars = len(str(res.get("text", "")))
            approx_toks = max(1, round(chars / 4.0))
            first_line = str(res.get("text", "")).splitlines()[0] if res.get("text") else ""
            if first_line:
                print(first_line)
            print(f"Copied {chars:,} chars (~{approx_toks:,} tokens) to clipboard via {tool_or_err}.")
            return
        print(f"ane-semantic packet: --copy failed ({tool_or_err}); printing packet to stdout.", file=sys.stderr)
    if as_json:
        out = dict(res)
        out.pop("_mcp_raw_text", None)
        print(json.dumps(out, indent=2))
    else:
        print(res["text"])


def _add_packet_args(p_pkt: argparse.ArgumentParser) -> None:
    p_pkt.add_argument("queries", nargs="*", help="Task description or one or more sub-questions.")
    p_pkt.add_argument("--scope", default="auto", help="Registered root alias, 'auto' (match CWD, default), or 'all'.")
    p_pkt.add_argument("--repo", default=None, help="Optional repository path to pin without registering.")
    p_pkt.add_argument("-p", "--pattern", action="append", default=None, help="Repeatable explicit rg pattern.")
    p_pkt.add_argument("-s", "--symbol", action="append", default=None, help="Repeatable exact symbol anchor.")
    p_pkt.add_argument("-r", "--read", action="append", default=None, help="Repeatable 'path:start-end' full anchor.")
    p_pkt.add_argument("-n", "--namespace", choices=("all", "code", "doc", "image"), default="all")
    p_pkt.add_argument("-f", "--format", choices=("text", "xml"), default="text", help="Output format: 'text' (default) or RepoPrompt-style 'xml'.")
    p_pkt.add_argument("--copy", action="store_true", help="Copy rendered packet directly to clipboard (pbcopy/wl-copy/xclip).")
    p_pkt.add_argument("-b", "--budget", type=int, default=28_000, help="Hard output character budget (default 28000).")
    p_pkt.add_argument("--max-primary", type=int, default=6, help="Max full AST-complete primary spans (default 6).")
    p_pkt.add_argument("--max-deps", type=int, default=12, help="Max 1-hop dependency codemaps (default 12).")
    p_pkt.add_argument("--no-tree", action="store_true", help="Omit focused ASCII repo tree.")
    p_pkt.add_argument("--no-codemaps", action="store_true", help="Omit 1-hop dependency codemaps.")
    p_pkt.add_argument("--no-tests", action="store_true", help="Omit covering tests and verify command.")
    p_pkt.add_argument("--backend", choices=_BACKENDS, default="auto")
    p_pkt.add_argument("--artifacts-dir", default=None)
    p_pkt.add_argument("--no-metal", "--no-gpu", dest="no_metal", action="store_true")
    p_pkt.add_argument("--json", action="store_true", help="Emit JSON metadata envelope instead of compact text.")


def _try_daemon_context_fast_path(raw_argv: list[str]) -> tuple[int | None, bool]:
    """Zero-numpy pure-stdlib fast path hitting the warm shared Unix-socket daemon directly (~75-300ms).

    Handles both `context` and `packet`. Returns (exit_code_or_None, sandbox_eperm). When sandbox_eperm
    is True (strict read-only sandbox blocking AF_UNIX), callers fall straight into zero-retry local
    read-only lexical + AST context/packet.
    """
    if not raw_argv or raw_argv[0] not in ("context", "packet") or not hasattr(socket, "AF_UNIX"):
        return None, False
    op = raw_argv[0]
    if os.getenv("ANE_SEMANTIC_SHARED_DAEMON", "1").strip().lower() in ("0", "false", "no"):
        return None, False
    if any(flag in raw_argv[1:] for flag in ("-h", "--help")):
        return None, False

    parser = argparse.ArgumentParser(prog=f"ane-semantic {op}", add_help=False)
    if op == "packet":
        _add_packet_args(parser)
    else:
        _add_context_args(parser)
    try:
        args = parser.parse_args(raw_argv[1:])
    except SystemExit:
        return None, False

    if args.backend == "mock":
        return None, False

    sock_path = _stdlib_daemon_socket_path(
        backend=args.backend,
        artifacts_dir=args.artifacts_dir,
        compute_units="CPU_AND_NE",
    )
    if not sock_path.exists():
        return None, False

    reads = [_parse_read_spec(r) for r in (args.read or [])]
    rpc_args: dict[str, object] = {
        "queries": list(args.queries or []),
        "patterns": list(args.pattern or []),
        "symbols": list(args.symbol or []),
        "reads": reads,
        "scope": args.scope,
        "cwd": str(Path.cwd().resolve()),
        "namespace": args.namespace,
        "budget_chars": args.budget,
    }
    if op == "packet":
        rpc_args.update(
            {
                "format": args.format,
                "max_primary": args.max_primary,
                "max_deps": args.max_deps,
                "include_tree": not args.no_tree,
                "include_codemaps": not args.no_codemaps,
                "include_tests": not args.no_tests,
            }
        )
    else:
        rpc_args["include_callers"] = bool(args.callers)

    req = {
        "op": op,
        "repo_root": str(Path(args.repo).expanduser().resolve()) if args.repo else None,
        "use_metal": not args.no_metal,
        "args": rpc_args,
    }
    try:
        res = _stdlib_unix_rpc(sock_path, req, timeout_s=120.0)
    except RuntimeError as exc:
        # Older daemon without `context`/`packet` op -> fall back cleanly to local path
        if f"Unknown op: {op}" in str(exc):
            return None, False
        # Real validation/runtime error from daemon -> propagate cleanly
        raise
    except PermissionError:
        # Strict read-only sandbox blocks AF_UNIX connect -> zero-retry local read-only fallback
        return None, True
    except OSError:
        # Stale socket or transient disconnect -> fall back to local path
        return None, False

    if op == "packet":
        _emit_packet_output(res, as_json=bool(args.json), copy=bool(args.copy))
    elif args.json:
        print(json.dumps(res, indent=2))
    else:
        print(res["text"])
    return 0, False


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    fast_rc, sandbox_eperm = _try_daemon_context_fast_path(raw_argv)
    if fast_rc is not None:
        return fast_rc

    parser = argparse.ArgumentParser(prog="ane-semantic", description="Local semantic search on Apple Silicon and Linux.")
    parser.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_probe = sub.add_parser("probe", help="Inspect CPU, ANE and Metal readiness.")
    p_probe.add_argument("--artifacts-dir", default=None)

    p_exp = sub.add_parser(
        "export",
        help="Export google/embeddinggemma-2 (Apache-2.0, no HF login required) to Core ML CPU_AND_NE.",
    )
    p_exp.add_argument("--out-dir", default=str(Path.home() / ".cache" / "ane-semantic" / "artifacts"))
    p_exp.add_argument("--snapshot-dir", default=None)
    p_exp.add_argument("--seq-len", type=int, default=128)
    p_exp.add_argument("--no-download", action="store_true", help="Require an already-cached local HF snapshot.")
    p_exp.add_argument(
        "--prebuilt",
        nargs="?",
        const="misterbusy/embeddinggemma-2-ane-coreml",
        default=None,
        help="Download pre-exported Core ML CPU_AND_NE artifacts (~15s, no PyTorch; default: misterbusy/embeddinggemma-2-ane-coreml).",
    )

    p_bench = sub.add_parser("bench", help="Benchmark the INT8 gallery and text embedder.")
    p_bench.add_argument("--rows", type=int, default=100_000)
    p_bench.add_argument("--iters", type=int, default=10)
    p_bench.add_argument("--backend", choices=(*_BACKENDS, "skip"), default="auto")
    p_bench.add_argument("--artifacts-dir", default=None)

    p_add = sub.add_parser("add", help="Register one or more workspace folders (or --home for whole-home mode).")
    p_add.add_argument("paths", nargs="*", help="Directories to register.")
    p_add.add_argument("--name", default=None, help="Optional alias when adding a single directory.")
    p_add.add_argument("--home", action="store_true", help="Register $HOME (~) with platform and credential exclusions.")
    p_add.add_argument(
        "--include-logs",
        action="store_true",
        help="Opt-in O(1) append-only tail indexing for .jsonl / .ndjson chat & event logs inside this root.",
    )

    sub.add_parser("roots", help="List all registered workspace roots.")

    p_rm = sub.add_parser("remove", help="Remove a registered workspace root by alias or path.")
    p_rm.add_argument("target")

    p_idx = sub.add_parser("index", help="Build or incrementally sync a hybrid semantic index for a directory.")
    p_idx.add_argument("--source", required=True)
    p_idx.add_argument("--out", required=True)
    p_idx.add_argument("--backend", choices=_BACKENDS, default="auto")
    p_idx.add_argument("--artifacts-dir", default=None)
    p_idx.add_argument("--full", action="store_true", help="Force full rebuild instead of incremental mtime sync.")
    p_idx.add_argument(
        "--turbo",
        action="store_true",
        help="Opt-in Full-Silicon Turbo bulk indexing (MLX Metal GPU / Linux CUDA-ROCm GPU / Core ML ALL; evicts GPU RAM to 0 MiB when done).",
    )
    p_idx.add_argument(
        "--max-image-mb",
        type=int,
        default=10,
        help="Skip images larger than N MB (default: 10; set 0 to skip images entirely).",
    )
    p_idx.add_argument(
        "--include-logs",
        action="store_true",
        help="Opt-in O(1) append-only tail indexing for .jsonl / .ndjson chat & event logs.",
    )

    p_q = sub.add_parser("search", help="Run a hybrid semantic search query against a built index.")
    p_q.add_argument("--index", required=True)
    p_q.add_argument("--query", required=True)
    p_q.add_argument("-k", type=int, default=8)
    p_q.add_argument("--namespace", choices=("all", "code", "doc", "image"), default="all")
    p_q.add_argument("--backend", choices=_BACKENDS, default="auto")
    p_q.add_argument("--artifacts-dir", default=None)

    p_ctx = sub.add_parser(
        "context",
        help="1-call compound context gatherer (fuses rg + stale-symbol stemmer + AST + shared ANE daemon).",
    )
    _add_context_args(p_ctx)

    p_pkt = sub.add_parser(
        "packet",
        help="Zero-LLM RepoPrompt-style context packet: focused tree + full primary spans + 1-hop codemaps + tests.",
    )
    _add_packet_args(p_pkt)

    p_imp = sub.add_parser(
        "impact",
        help="Pre-edit blast-radius + targeted test mapper for symbols or current git diff (zero-numpy, <100ms).",
    )
    p_imp.add_argument("symbols", nargs="*", help="One or more symbol names to inspect.")
    p_imp.add_argument("--diff", action="store_true", help="Automatically extract modified symbols from git diff.")
    p_imp.add_argument("--cwd", default=None, help="Repository directory (default: current working directory).")
    p_imp.add_argument("--no-def", action="store_true", help="Omit definition body and print callers + tests only.")
    p_imp.add_argument("-b", "--budget", type=int, default=14_000, help="Hard output character budget.")
    p_imp.add_argument("--json", action="store_true", help="Emit JSON envelope instead of compact text.")

    p_ver = sub.add_parser(
        "verify",
        help="Run test/lint/build command: 1-line PASS on exit 0, or compact errors + AST-complete failing frames on FAIL.",
    )
    p_ver.add_argument("--cwd", default=None, help="Working directory (default: current working directory).")
    p_ver.add_argument("-b", "--budget", type=int, default=16_000, help="Hard output character budget on failure.")
    p_ver.add_argument("--max-frames", type=int, default=8, help="Max failing source frames to splice.")
    p_ver.add_argument("--raw-on-fail", action="store_true", help="Keep full raw command output above spliced frames.")
    p_ver.add_argument("--json", action="store_true", help="Emit JSON envelope instead of compact text.")
    p_ver.add_argument("command", nargs=argparse.REMAINDER, help="Command to execute (prefix with `--`).")

    p_maint = sub.add_parser("maintain", help="Incrementally sync and vacuum-compact all registered roots.")
    p_maint.add_argument("--backend", choices=_BACKENDS, default="auto")
    p_maint.add_argument("--artifacts-dir", default=None)
    p_maint.add_argument("--allow-battery", action="store_true", help="Run even when a MacBook is on battery power.")
    p_maint.add_argument("--no-compact", action="store_true", help="Only compact when tombstone ratio exceeds 15%%.")
    p_maint.add_argument(
        "--turbo",
        action="store_true",
        help="Opt-in Full-Silicon Turbo bulk indexing (MLX Metal GPU / Linux CUDA-ROCm GPU / Core ML ALL; evicts GPU RAM to 0 MiB when done).",
    )

    p_sched = sub.add_parser("schedule", help="Install, uninstall, or inspect nightly maintenance via launchd or systemd.")
    p_sched.add_argument("action", choices=("install", "uninstall", "status"))
    p_sched.add_argument("--hour", type=int, default=3)
    p_sched.add_argument("--minute", type=int, default=0)
    p_sched.add_argument("--backend", choices=_BACKENDS, default="auto")
    p_sched.add_argument("--allow-battery", action="store_true")

    p_watch = sub.add_parser(
        "watch",
        help="Watch registered roots and apply live SQLite index deltas.",
    )
    p_watch.add_argument("--scope", default="all", help="Registered root alias or 'all' (default).")
    p_watch.add_argument("--debounce", type=float, default=15.0, help="Seconds to coalesce edits before flushing delta (default: 15).")
    p_watch.add_argument("--backend", choices=_BACKENDS, default="auto")
    p_watch.add_argument("--artifacts-dir", default=None)
    p_watch.add_argument("--max-image-mb", type=int, default=10, help="Skip images larger than N MB (0 = skip images).")
    p_watch.add_argument("--vision-cpu-only", action="store_true", help="Run image encoding on CPU only.")

    p_daemon = sub.add_parser("daemon", help="Inspect, start, or stop the shared user-local embedding daemon.")
    p_daemon.add_argument("action", choices=("status", "start", "stop"))
    p_daemon.add_argument("--backend", choices=_BACKENDS, default="auto")
    p_daemon.add_argument("--compute-units", choices=("CPU_AND_NE", "ALL", "CPU_ONLY"), default="CPU_AND_NE")
    p_daemon.add_argument("--artifacts-dir", default=None)

    p_mcp = sub.add_parser("mcp", help="Run the universal stdio Model Context Protocol (MCP) server (zero flags required).")
    p_mcp.add_argument("--repo", default=None, help="Optional single repository root to pin.")
    p_mcp.add_argument("--root", action="append", default=None, help="Optional repeatable workspace roots to pin.")
    p_mcp.add_argument("--index-dir", default=None, help="Optional index directory (single-root mode).")
    p_mcp.add_argument("--backend", choices=_BACKENDS, default="auto")
    p_mcp.add_argument("--artifacts-dir", default=None)
    p_mcp.add_argument("--compute-policy", choices=("ane_first", "balanced", "ane_strict"), default="ane_first")
    p_mcp.add_argument("--gpu-cache-mb", type=int, default=256, help="Polite MLX GPU cache cap in MiB.")
    p_mcp.add_argument("--no-metal", "--no-gpu", dest="no_metal", action="store_true", help="Force pure-NumPy INT8 gallery on CPU.")
    p_mcp.add_argument("--auto-index", action="store_true", help="Build/load indexes eagerly before serving.")

    p_ui = sub.add_parser("ui", help="Launch the zero-dependency local web control panel (127.0.0.1).")
    p_ui.add_argument("--host", default="127.0.0.1")
    p_ui.add_argument("--port", type=int, default=8780)
    p_ui.add_argument("--backend", choices=_BACKENDS, default="auto")
    p_ui.add_argument("--artifacts-dir", default=None)
    p_ui.add_argument("--repo", default=None, help="Optional single repository root to pin.")
    p_ui.add_argument("--compute-policy", choices=("ane_first", "balanced", "ane_strict"), default=None)
    p_ui.add_argument("--gpu-cache-mb", type=int, default=None)
    p_ui.add_argument("--no-metal", "--no-gpu", dest="no_metal", action="store_true")
    p_ui.add_argument("--open", action="store_true", help="Open the control panel in your default browser.")

    args = parser.parse_args(raw_argv)
    if args.cmd == "ui":
        from .ui_server import serve_ui

        return serve_ui(
            host=args.host,
            port=args.port,
            backend=args.backend,
            artifacts_dir=args.artifacts_dir,
            repo_root=args.repo,
            use_metal=not args.no_metal,
            compute_policy=args.compute_policy,
            gpu_cache_limit_mb=args.gpu_cache_mb,
            open_browser=args.open,
        )
    if args.cmd == "mcp":
        from .mcp_server import serve_stdio

        return serve_stdio(
            repo_root=args.repo,
            repo_roots=args.root,
            index_dir=args.index_dir,
            backend=args.backend,
            artifacts_dir=args.artifacts_dir,
            use_metal=not args.no_metal,
            compute_policy=args.compute_policy,
            gpu_cache_limit_mb=args.gpu_cache_mb,
            auto_index=args.auto_index,
        )
    if args.cmd == "probe":
        from .coreml_eg2 import probe_environment
        from .metal_gallery import cuda_available, metal_available

        out: dict | list = {
            **probe_environment(args.artifacts_dir),
            "metal_available": metal_available(),
            "cuda_available": cuda_available(),
        }
    elif args.cmd == "export":
        from .coreml_eg2 import download_prebuilt_ane_artifacts, export_eg2_coreml_ane

        if args.prebuilt:
            out = download_prebuilt_ane_artifacts(
                args.prebuilt,
                args.out_dir,
                auto_download=not args.no_download,
            )
        else:
            out = export_eg2_coreml_ane(
                args.out_dir,
                snapshot_dir=args.snapshot_dir,
                seq_len=args.seq_len,
                auto_download=not args.no_download,
            )
    elif args.cmd == "bench":
        out = _run_bench(args.rows, args.iters, args.backend, args.artifacts_dir)
    elif args.cmd == "add":
        from .roots import add_home_root, add_root, list_roots

        added = []
        if args.home:
            added.append(asdict(add_home_root(name=args.name or "home", include_logs=args.include_logs)))
        for p in args.paths:
            alias = args.name if len(args.paths) == 1 and not args.home else None
            added.append(asdict(add_root(p, name=alias, include_logs=bool(args.include_logs))))
        if not added:
            parser.error("Provide at least one directory path or pass --home")
        out = {"added": added, "total_roots": len(list_roots())}
    elif args.cmd == "roots":
        from .roots import list_roots

        out = {"roots": [asdict(e) for e in list_roots()]}
    elif args.cmd == "remove":
        from .roots import remove_root

        out = {"removed": remove_root(args.target), "target": args.target}
    elif args.cmd == "index":
        from .engine import build_index, sync_index_incremental

        img_mb = max(0, int(args.max_image_mb))
        if args.full:
            out = build_index(
                args.source,
                args.out,
                backend=args.backend,
                artifacts_dir=args.artifacts_dir,
                include_images=(img_mb > 0),
                max_image_bytes=img_mb * 1_000_000,
                include_logs=bool(args.include_logs),
                turbo=bool(args.turbo),
            )
        else:
            out = sync_index_incremental(
                args.source,
                args.out,
                backend=args.backend,
                artifacts_dir=args.artifacts_dir,
                include_images=(img_mb > 0),
                max_image_bytes=img_mb * 1_000_000,
                include_logs=(True if args.include_logs else None),
                turbo=bool(args.turbo),
            )
    elif args.cmd == "search":
        from .engine import HybridSemanticEngine

        with HybridSemanticEngine(args.index, backend=args.backend, artifacts_dir=args.artifacts_dir) as engine:
            out = engine.search(args.query, k=args.k, namespace=args.namespace)
    elif args.cmd == "context":
        from .mcp_server import SemanticMCPServer

        reads = [_parse_read_spec(r) for r in (args.read or [])]
        srv = SemanticMCPServer(
            repo_root=args.repo,
            backend=args.backend,
            artifacts_dir=args.artifacts_dir,
            use_metal=not args.no_metal,
        )
        try:
            res = srv.tool_context(
                {
                    "queries": list(args.queries or []),
                    "patterns": list(args.pattern or []),
                    "symbols": list(args.symbol or []),
                    "reads": reads,
                    "scope": args.scope,
                    "cwd": str(Path.cwd().resolve()),
                    "namespace": args.namespace,
                    "budget_chars": args.budget,
                    "include_callers": bool(args.callers),
                    "readonly_hint": sandbox_eperm,
                }
            )
        finally:
            srv.close()
        if args.json:
            res.pop("_mcp_raw_text", None)
            print(json.dumps(res, indent=2))
        else:
            print(res["text"])
        return 0
    elif args.cmd == "packet":
        from .mcp_server import SemanticMCPServer

        reads = [_parse_read_spec(r) for r in (args.read or [])]
        srv = SemanticMCPServer(
            repo_root=args.repo,
            backend=args.backend,
            artifacts_dir=args.artifacts_dir,
            use_metal=not args.no_metal,
        )
        try:
            res = srv.tool_packet(
                {
                    "queries": list(args.queries or []),
                    "patterns": list(args.pattern or []),
                    "symbols": list(args.symbol or []),
                    "reads": reads,
                    "scope": args.scope,
                    "cwd": str(Path.cwd().resolve()),
                    "namespace": args.namespace,
                    "format": args.format,
                    "budget_chars": args.budget,
                    "max_primary": args.max_primary,
                    "max_deps": args.max_deps,
                    "include_tree": not args.no_tree,
                    "include_codemaps": not args.no_codemaps,
                    "include_tests": not args.no_tests,
                    "readonly_hint": sandbox_eperm,
                }
            )
        finally:
            srv.close()
        _emit_packet_output(res, as_json=bool(args.json), copy=bool(args.copy))
        return 0
    elif args.cmd == "impact":
        from .coding_loop import run_impact

        try:
            res = run_impact(
                list(args.symbols or []),
                cwd=args.cwd,
                from_diff=bool(args.diff),
                budget_chars=args.budget,
                include_def=not args.no_def,
            )
        except ValueError as exc:
            print(f"ane-semantic impact: {exc}", file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(res["text"])
        return 0
    elif args.cmd == "verify":
        from .coding_loop import run_verify

        cmd_tokens = list(args.command or [])
        if cmd_tokens and cmd_tokens[0] == "--":
            cmd_tokens = cmd_tokens[1:]
        if not cmd_tokens:
            parser.error("Provide a command after `verify -- <cmd...>`")
        res = run_verify(
            cmd_tokens,
            cwd=args.cwd,
            budget_chars=args.budget,
            max_frames=args.max_frames,
            raw_on_fail=bool(args.raw_on_fail),
        )
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(res["text"])
        return int(res["returncode"])
    elif args.cmd == "maintain":
        from .scheduler import maintain_all_roots

        out = maintain_all_roots(
            backend=args.backend,
            artifacts_dir=args.artifacts_dir,
            ac_only=not args.allow_battery,
            force_compact=not args.no_compact,
            turbo=bool(args.turbo),
        )
    elif args.cmd == "schedule":
        from .scheduler import install_schedule, schedule_status, uninstall_schedule

        if args.action == "install":
            out = install_schedule(
                hour=args.hour, minute=args.minute, backend=args.backend, ac_only=not args.allow_battery
            )
        elif args.action == "uninstall":
            out = uninstall_schedule()
        else:
            out = schedule_status()
    elif args.cmd == "watch":
        from .engine import default_index_dir
        from .roots import list_roots
        from .watcher import LiveIndexWatcher, WatchTarget, watcher_available

        if not watcher_available():
            print("No file watcher is available.", file=sys.stderr)
            return 2
        all_roots = list_roots()
        selected = all_roots if args.scope in ("", "all") else [r for r in all_roots if r.name == args.scope]
        if not selected:
            print(f"No registered roots match scope={args.scope!r}. Run `ane-semantic add <dir>` first.", file=sys.stderr)
            return 2
        targets = [
            WatchTarget(
                name=r.name,
                path=Path(r.path),
                index_dir=default_index_dir(r.path),
                is_home=bool(r.is_home),
                include_logs=bool(r.include_logs),
            )
            for r in selected
        ]

        def _print_delta(root_name: str, res: dict[str, Any]) -> None:
            print(
                json.dumps(
                    {
                        "event": "live_delta",
                        "root": root_name,
                        "mode": res.get("mode"),
                        "added_files": res.get("added_files", 0),
                        "modified_files": res.get("modified_files", 0),
                        "deleted_files": res.get("deleted_files", 0),
                        "new_chunks": res.get("new_chunks", 0),
                        "tombstoned_chunks": res.get("tombstoned_chunks", 0),
                        "elapsed_ms": res.get("elapsed_ms", 0.0),
                    }
                ),
                flush=True,
            )

        watcher = LiveIndexWatcher(
            backend=args.backend,
            artifacts_dir=args.artifacts_dir,
            debounce_s=max(0.2, float(args.debounce)),
            max_image_bytes=max(0, int(args.max_image_mb)) * 1_000_000,
            vision_cpu_only=bool(args.vision_cpu_only),
            on_delta=_print_delta,
        )
        if not watcher.start(targets):
            print("Failed to start file watcher.", file=sys.stderr)
            return 1
        print(
            f"Watching {len(targets)} root(s) via {watcher.status()['backend']} ({', '.join(t.name for t in targets)}; debounce={watcher.debounce_s}s, Ctrl+C to stop)",
            flush=True,
        )
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            pass
        finally:
            watcher.stop()
        return 0
    elif args.cmd == "daemon":
        from .ane_worker import AneEmbedderClient, daemon_status, stop_daemon

        if args.action == "status":
            out = daemon_status(
                backend=args.backend, artifacts_dir=args.artifacts_dir, compute_units=args.compute_units
            )
        elif args.action == "stop":
            out = stop_daemon(
                backend=args.backend, artifacts_dir=args.artifacts_dir, compute_units=args.compute_units
            )
        else:
            with AneEmbedderClient(
                backend=args.backend,
                artifacts_dir=args.artifacts_dir,
                compute_units=args.compute_units,
                shared=True,
            ) as client:
                st = client.status()
                out = {"started": bool(st.get("ready")), **st}
            print(json.dumps(out, indent=2))
            return 0 if out["started"] else 1
    else:
        return 2

    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
