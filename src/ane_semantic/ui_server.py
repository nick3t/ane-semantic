"""Zero-dependency local HTTP control panel server (`ane-semantic ui`).

Binds strictly to loopback (127.0.0.1) with:
  - Strict Host header allowlist (blocks DNS rebinding attacks)
  - Strict loopback Origin check on POST routes
  - Per-launch random session token (`X-ANE-Token`) injected into the served HTML and required on /api/*
"""

from __future__ import annotations

import json
import os
import queue
import secrets
import threading
import time
import webbrowser
from collections import Counter, deque
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .coreml_eg2 import resolve_backend
from .engine import compact_index, default_index_dir, sync_index_incremental
from .mcp_server import COMPUTE_POLICIES, SemanticMCPServer
from .roots import config_dir, roots_file
from .scheduler import (
    install_schedule,
    maintain_all_roots,
    schedule_status,
    uninstall_schedule,
)
from .turbo_embed import IndexingCancelled
from .watcher import LiveIndexWatcher, WatchTarget, watcher_available

_DASHBOARD_HTML = Path(__file__).with_name("static") / "dashboard.html"
_TOKEN_PLACEHOLDER = "__ANE_UI_SESSION_TOKEN__"


def _settings_file() -> Path:
    return config_dir() / "ui_settings.json"


def load_tuning_settings() -> dict[str, Any]:
    defaults = {
        "compute_policy": "ane_first",
        "turbo_indexing": False,
        "live_watch": True,
        "watch_debounce_s": 15,
        "gpu_cache_limit_mb": 256,
        "max_image_mb": 10,
        "compact_threshold_pct": 15,
        "max_loaded_roots": 16,
        "default_k": 8,
        "bench_rows": 100_000,
    }
    sf = _settings_file()
    if not sf.is_file():
        return defaults
    try:
        saved = json.loads(sf.read_text(encoding="utf-8"))
        if isinstance(saved, dict):
            defaults.update({k: saved[k] for k in defaults if k in saved})
            defaults["turbo_indexing"] = bool(defaults["turbo_indexing"])
            defaults["live_watch"] = bool(defaults["live_watch"])
            defaults["watch_debounce_s"] = max(1, min(300, int(defaults["watch_debounce_s"])))
            if defaults["compute_policy"] not in COMPUTE_POLICIES:
                defaults["compute_policy"] = "ane_first"
    except ValueError:
        pass
    return defaults


def save_tuning_settings(patch: dict[str, Any]) -> dict[str, Any]:
    cur = load_tuning_settings()
    if "compute_policy" in patch:
        pol = str(patch["compute_policy"])
        if pol not in COMPUTE_POLICIES:
            raise ValueError(f"compute_policy must be one of {COMPUTE_POLICIES}")
        cur["compute_policy"] = pol
    if "turbo_indexing" in patch:
        cur["turbo_indexing"] = bool(patch["turbo_indexing"])
    if "live_watch" in patch:
        cur["live_watch"] = bool(patch["live_watch"])
    if "watch_debounce_s" in patch:
        cur["watch_debounce_s"] = max(1, min(300, int(patch["watch_debounce_s"])))
    if "gpu_cache_limit_mb" in patch:
        cur["gpu_cache_limit_mb"] = max(32, min(2048, int(patch["gpu_cache_limit_mb"])))
    if "max_image_mb" in patch:
        cur["max_image_mb"] = max(0, min(50, int(patch["max_image_mb"])))
    if "compact_threshold_pct" in patch:
        cur["compact_threshold_pct"] = max(5, min(50, int(patch["compact_threshold_pct"])))
    if "max_loaded_roots" in patch:
        cur["max_loaded_roots"] = max(1, min(64, int(patch["max_loaded_roots"])))
    if "default_k" in patch:
        cur["default_k"] = max(1, min(50, int(patch["default_k"])))
    if "bench_rows" in patch:
        cur["bench_rows"] = max(10_000, min(1_000_000, int(patch["bench_rows"])))
    sf = _settings_file()
    sf.parent.mkdir(parents=True, exist_ok=True)
    tmp = sf.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cur, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, sf)
    return cur


def _dir_bytes(folder: Path) -> int:
    if not folder.is_dir():
        return 0
    total = 0
    for item in folder.iterdir():
        if item.is_file():
            try:
                total += item.stat().st_size
            except OSError:
                continue
    return total


def _is_loopback_host(host_header: str | None) -> bool:
    if not host_header:
        return False
    raw = host_header.strip().lower()
    if raw.startswith("[::1]"):
        rest = raw[5:]
        return rest == "" or (rest.startswith(":") and rest[1:].isdecimal())
    name = raw.split(":", 1)[0]
    return name in ("127.0.0.1", "localhost")


def _is_loopback_origin(origin: str | None) -> bool:
    if not origin:
        return True
    parsed = urlparse(origin)
    return parsed.scheme in ("http", "https") and parsed.hostname in ("127.0.0.1", "localhost", "::1")


def create_ui_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8780,
    backend: str = "auto",
    artifacts_dir: str | Path | None = None,
    repo_root: str | Path | None = None,
    use_metal: bool = True,
    compute_policy: str | None = None,
    gpu_cache_limit_mb: int | None = None,
    plist_dir: str | Path | None = None,
    load_launchd_agent: bool = True,
    enable_watcher: bool | None = None,
) -> tuple[ThreadingHTTPServer, SemanticMCPServer, str]:
    """Create a hardened ThreadingHTTPServer + SemanticMCPServer + per-launch auth token."""
    tuning = load_tuning_settings()
    policy = compute_policy if compute_policy in COMPUTE_POLICIES else str(tuning["compute_policy"])
    cap_mb = int(gpu_cache_limit_mb) if gpu_cache_limit_mb is not None else int(tuning["gpu_cache_limit_mb"])
    mcp = SemanticMCPServer(
        repo_root=repo_root,
        backend=backend,
        artifacts_dir=artifacts_dir,
        use_metal=use_metal,
        compute_policy=policy,
        gpu_cache_limit_mb=cap_mb,
        max_loaded_roots=int(tuning["max_loaded_roots"]),
    )
    lock = threading.Lock()
    session_token = secrets.token_urlsafe(24)
    html_text = _DASHBOARD_HTML.read_text(encoding="utf-8").replace(_TOKEN_PLACEHOLDER, session_token)
    html_bytes = html_text.encode("utf-8")

    usage_lock = threading.Lock()
    usage_counts: Counter[str] = Counter()
    root_hits: Counter[str] = Counter()
    latencies_ms: deque[float] = deque(maxlen=50)
    query_history: deque[dict[str, Any]] = deque(maxlen=50)
    recent_events: deque[dict[str, Any]] = deque(maxlen=30)
    event_seq = 0

    sync_jobs_lock = threading.Lock()
    sync_jobs: dict[str, dict[str, Any]] = {}
    sync_cancels: dict[str, threading.Event] = {}
    sync_errors: dict[str, str] = {}
    sync_queue: queue.Queue[tuple[str, str, bool, bool, bool, bool] | None] = queue.Queue()

    def _compute_overall_stage(job: dict[str, Any]) -> tuple[int, int, int]:
        """Compute strictly monotonic overall percentage + (stage_idx, stage_count) across pipeline phases."""
        ph = str(job.get("phase") or job.get("state") or "queued")
        done = int(job.get("done", 0) or 0)
        total = int(job.get("total", 0) or 0)
        images_total = int(job.get("images_total", 0) or 0)
        frac = min(1.0, max(0.0, done / total)) if total > 0 else 0.0
        has_vision = images_total > 0 or ph == "vision"
        stage_count = 3 if has_vision else 2
        if ph == "queued":
            stage_idx, raw_pct = 0, 0.0
        elif ph == "scanning":
            stage_idx, raw_pct = 1, 2.0
        elif ph == "chunking":
            stage_idx, raw_pct = 1, 2.0 + 13.0 * frac
        elif ph == "embedding":
            emb_end = 85.0 if has_vision else 96.0
            stage_idx, raw_pct = 2, 15.0 + (emb_end - 15.0) * frac
        elif ph == "checkpointing":
            stage_idx, raw_pct = 2, 85.0
        elif ph == "vision":
            stage_idx, raw_pct = 3, 85.0 + 11.0 * frac
        elif ph in ("writing", "compacting"):
            stage_idx, raw_pct = stage_count, 98.0
        else:
            stage_idx, raw_pct = 1, float(job.get("max_overall_pct", 0))
        overall = max(int(job.get("max_overall_pct", 0) or 0), min(99, int(round(raw_pct))))
        job["max_overall_pct"] = overall
        return overall, stage_idx, stage_count

    def _run_background_sync_worker() -> None:
        while True:
            item = sync_queue.get()
            if item is None:
                sync_queue.task_done()
                return
            r_name, r_path, r_is_home, r_include_logs, do_compact, use_turbo = item
            t_start = time.perf_counter()
            with sync_jobs_lock:
                cancel_ev = sync_cancels.get(r_name)
                if cancel_ev is None:
                    cancel_ev = threading.Event()
                    sync_cancels[r_name] = cancel_ev
                if cancel_ev.is_set():
                    sync_jobs.pop(r_name, None)
                    sync_cancels.pop(r_name, None)
                    sync_queue.task_done()
                    continue
                sync_jobs[r_name] = {
                    "state": "indexing",
                    "started_at": time.time(),
                    "compact": do_compact,
                    "turbo": bool(use_turbo),
                    "accelerator": "turbo_init" if use_turbo else resolve_backend(backend),
                    "phase": "scanning",
                    "done": 0,
                    "total": 0,
                    "chunks": 0,
                    "images_total": 0,
                    "chunks_per_s": 0.0,
                    "max_overall_pct": 1,
                }
                sync_errors.pop(r_name, None)

            def _on_progress(prog: dict[str, Any], root_key: str = r_name) -> None:
                with sync_jobs_lock:
                    job = sync_jobs.get(root_key)
                    if job is not None:
                        job["phase"] = str(prog.get("phase", job.get("phase", "indexing")))
                        if "done" in prog:
                            job["done"] = int(prog["done"])
                        if "total" in prog:
                            job["total"] = int(prog["total"])
                        if "chunks" in prog:
                            job["chunks"] = int(prog["chunks"])
                        if "images_total" in prog:
                            job["images_total"] = int(prog["images_total"])
                        if "chunks_per_s" in prog:
                            job["chunks_per_s"] = round(float(prog["chunks_per_s"]), 1)
                        if "turbo" in prog:
                            job["turbo"] = bool(prog["turbo"])
                        if "accelerator" in prog and prog["accelerator"]:
                            job["accelerator"] = str(prog["accelerator"])
                        _compute_overall_stage(job)

            try:
                cur_tuning = load_tuning_settings()
                cur_policy = str(cur_tuning.get("compute_policy", policy))
                cur_cap = int(cur_tuning.get("gpu_cache_limit_mb", cap_mb))
                cur_img_mb = int(cur_tuning.get("max_image_mb", 10))
                idx_dir = default_index_dir(r_path)
                sync_index_incremental(
                    Path(r_path),
                    idx_dir,
                    backend=backend,
                    artifacts_dir=artifacts_dir,
                    batch_size=8,
                    is_home=r_is_home,
                    include_logs=r_include_logs,
                    include_images=(cur_img_mb > 0),
                    max_image_bytes=cur_img_mb * 1_000_000,
                    gpu_cache_limit_mb=cur_cap,
                    vision_cpu_only=(cur_policy == "ane_strict" and not use_turbo),
                    turbo=bool(use_turbo),
                    progress_cb=_on_progress,
                    cancel_check=cancel_ev.is_set,
                )
                if do_compact:
                    _on_progress({"phase": "compacting"})
                    compact_index(idx_dir)
                with lock:
                    old_eng = mcp._engines.pop(r_name, None)
                    if old_eng is not None:
                        old_eng.close()
                el_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                mode_tag = "turbo" if use_turbo else ("compact" if do_compact else "indexed")
                record_event("sync", f"{r_name} ({mode_tag})", elapsed_ms=el_ms, roots=[r_name])
            except IndexingCancelled:
                record_event("sync_cancelled", f"{r_name} cancelled by user")
            except Exception as exc:
                with sync_jobs_lock:
                    sync_errors[r_name] = f"{type(exc).__name__}: {exc}"
                record_event("sync_error", f"{r_name}: {type(exc).__name__}")
            finally:
                with sync_jobs_lock:
                    sync_jobs.pop(r_name, None)
                    sync_cancels.pop(r_name, None)
                sync_queue.task_done()

    threading.Thread(target=_run_background_sync_worker, name="ane-ui-sync", daemon=True).start()

    watcher_allowed = (backend != "mock") if enable_watcher is None else bool(enable_watcher)

    def _is_root_sync_busy(root_name: str) -> bool:
        with sync_jobs_lock:
            return root_name in sync_jobs

    def _on_live_delta(root_name: str, res: dict[str, Any]) -> None:
        with lock:
            eng = mcp._engines.get(root_name)
            if eng is not None:
                if eng.refresh_delta():
                    sig = mcp._manifest_sig(eng.index_dir)
                    if sig is not None:
                        mcp._engine_mtimes[root_name] = sig
                else:
                    mcp._engines.pop(root_name, None)
                    mcp._engine_mtimes.pop(root_name, None)
                    eng.close()
        new_c = int(res.get("new_chunks", 0) or 0)
        tomb_c = int(res.get("tombstoned_chunks", 0) or 0)
        added_f = int(res.get("added_files", 0) or 0)
        mod_f = int(res.get("modified_files", 0) or 0)
        del_f = int(res.get("deleted_files", 0) or 0)
        f_total = added_f + mod_f + del_f
        record_event(
            "live_delta",
            f"{root_name}: +{new_c} / -{tomb_c} chunks ({f_total} file{'s' if f_total != 1 else ''})",
            elapsed_ms=float(res.get("elapsed_ms", 0.0)),
            roots=[root_name],
        )

    watcher = LiveIndexWatcher(
        backend=backend,
        artifacts_dir=artifacts_dir,
        debounce_s=float(tuning.get("watch_debounce_s", 15)),
        max_image_bytes=int(tuning.get("max_image_mb", 10)) * 1_000_000,
        vision_cpu_only=(policy == "ane_strict"),
        gpu_cache_limit_mb=cap_mb,
        is_root_busy=_is_root_sync_busy,
        on_delta=_on_live_delta,
    )

    def _sync_watcher_state() -> None:
        if not watcher_allowed:
            return
        cur_t = load_tuning_settings()
        watcher.configure(
            debounce_s=float(cur_t.get("watch_debounce_s", 15)),
            max_image_bytes=int(cur_t.get("max_image_mb", 10)) * 1_000_000,
            vision_cpu_only=(str(cur_t.get("compute_policy", policy)) == "ane_strict"),
            gpu_cache_limit_mb=int(cur_t.get("gpu_cache_limit_mb", cap_mb)),
        )
        if not cur_t.get("live_watch", True) or not watcher_available():
            watcher.stop()
            return
        with lock:
            active_entries = mcp._active_roots()
        targets = [
            WatchTarget(
                name=e.name,
                path=Path(e.path),
                index_dir=default_index_dir(e.path),
                is_home=bool(e.is_home),
                include_logs=bool(e.include_logs),
            )
            for e in active_entries
        ]
        watcher.update_roots(targets)

    _sync_watcher_state()

    def enqueue_sync_roots(scope: str, *, compact: bool = False, turbo: bool | None = None) -> list[str]:
        with lock:
            targets = mcp._select_roots(scope)
        use_turbo = bool(load_tuning_settings().get("turbo_indexing", False)) if turbo is None else bool(turbo)
        queued: list[str] = []
        with sync_jobs_lock:
            for entry in targets:
                if entry.name in sync_jobs:
                    continue
                sync_cancels[entry.name] = threading.Event()
                sync_jobs[entry.name] = {
                    "state": "queued",
                    "started_at": None,
                    "compact": compact,
                    "turbo": use_turbo,
                    "accelerator": "turbo_init" if use_turbo else resolve_backend(backend),
                    "phase": "queued",
                    "done": 0,
                    "total": 0,
                    "chunks": 0,
                    "images_total": 0,
                    "chunks_per_s": 0.0,
                    "max_overall_pct": 0,
                }
                sync_errors.pop(entry.name, None)
                sync_queue.put((entry.name, entry.path, bool(entry.is_home), bool(entry.include_logs), compact, use_turbo))
                queued.append(entry.name)
        return queued

    def cancel_sync_roots(scope: str = "all") -> list[str]:
        cancelled: list[str] = []
        with sync_jobs_lock:
            target_names = list(sync_jobs.keys()) if scope in ("", "all") else [scope]
            for name in target_names:
                ev = sync_cancels.get(name)
                if ev is not None:
                    ev.set()
                    if name in sync_jobs:
                        sync_jobs[name]["cancelling"] = True
                    cancelled.append(name)
        return cancelled

    def indexing_snapshot() -> dict[str, Any]:
        now = time.time()
        with sync_jobs_lock:
            active_map = {}
            for name, info in sync_jobs.items():
                done = int(info.get("done", 0) or 0)
                total = int(info.get("total", 0) or 0)
                phase_pct = int(round((done / total) * 100)) if total > 0 else None
                overall_pct, stage_idx, stage_count = _compute_overall_stage(info)
                cps = float(info.get("chunks_per_s", 0.0) or 0.0)
                eta_s = round((total - done) / cps, 1) if (cps > 0.1 and total > done) else None
                active_map[name] = {
                    "state": info["state"],
                    "phase": str(info.get("phase", info["state"])),
                    "done": done,
                    "total": total,
                    "pct": phase_pct,
                    "overall_pct": overall_pct,
                    "stage_idx": stage_idx,
                    "stage_count": stage_count,
                    "chunks": int(info.get("chunks", 0) or 0),
                    "images_total": int(info.get("images_total", 0) or 0),
                    "chunks_per_s": round(cps, 1),
                    "eta_s": eta_s,
                    "turbo": bool(info.get("turbo", False)),
                    "accelerator": str(info.get("accelerator", resolve_backend(backend))),
                    "cancelling": bool(info.get("cancelling", False)),
                    "compact": bool(info["compact"]),
                    "elapsed_s": round(max(0.0, now - float(info["started_at"])), 1) if info.get("started_at") else 0.0,
                }
            return {
                "busy": bool(active_map),
                "roots": active_map,
                "errors": dict(sync_errors),
            }

    def record_event(
        kind: str,
        detail: str,
        *,
        elapsed_ms: float | None = None,
        roots: list[str] | None = None,
        timings: dict[str, Any] | None = None,
        namespace: str | None = None,
        hits: int | None = None,
        hit_namespaces: dict[str, int] | None = None,
    ) -> None:
        nonlocal event_seq
        with usage_lock:
            event_seq += 1
            usage_counts[kind] += 1
            if elapsed_ms is not None and kind in ("search", "grep"):
                tm = timings or {"grep_ms": round(float(elapsed_ms), 3)}
                stage_ms = (
                    float(tm.get("encode_ms", 0.0))
                    + float(tm.get("gallery_ms", 0.0))
                    + float(tm.get("bm25_ms", 0.0))
                    + float(tm.get("rerank_ms", 0.0))
                    + float(tm.get("grep_ms", 0.0))
                )
                is_cold = kind == "search" and float(elapsed_ms) > max(250.0, stage_ms * 5.0) and stage_ms > 0.0
                metric_ms = stage_ms if is_cold else float(elapsed_ms)
                latencies_ms.append(metric_ms)
                query_history.appendleft(
                    {
                        "seq": event_seq,
                        "ts": int(time.time()),
                        "kind": kind,
                        "query": detail[:90],
                        "namespace": namespace or "all",
                        "hits": hits if hits is not None else 0,
                        "hit_namespaces": hit_namespaces or {},
                        "total_ms": round(float(elapsed_ms), 3),
                        "stage_ms": round(stage_ms, 3),
                        "cold_boot": is_cold,
                        "timings": tm,
                    }
                )
            if roots:
                for r in roots:
                    root_hits[r] += 1
            recent_events.appendleft(
                {
                    "seq": event_seq,
                    "ts": int(time.time()),
                    "kind": kind,
                    "detail": detail[:120],
                    "elapsed_ms": round(elapsed_ms, 2) if elapsed_ms is not None else None,
                }
            )

    def usage_snapshot() -> dict[str, Any]:
        with usage_lock:
            vals = sorted(latencies_ms)
            p50 = round(vals[len(vals) // 2], 2) if vals else None
            p95 = round(vals[min(len(vals) - 1, int(len(vals) * 0.95))], 2) if vals else None
            return {
                "seq": event_seq,
                "counts": dict(usage_counts),
                "root_hits": dict(root_hits.most_common(12)),
                "p50_ms": p50,
                "p95_ms": p95,
                "query_history": list(query_history),
                "recent": list(recent_events),
            }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(raw)

        def _check_host(self) -> bool:
            if not _is_loopback_host(self.headers.get("Host")):
                self._send_json({"ok": False, "error": "Forbidden Host header"}, HTTPStatus.FORBIDDEN)
                return False
            return True

        def _check_api_auth(self) -> bool:
            if not self._check_host():
                return False
            if not _is_loopback_origin(self.headers.get("Origin")):
                self._send_json({"ok": False, "error": "Forbidden cross-origin request"}, HTTPStatus.FORBIDDEN)
                return False
            token = self.headers.get("X-ANE-Token", "")
            if not secrets.compare_digest(token, session_token):
                self._send_json({"ok": False, "error": "Missing or invalid X-ANE-Token"}, HTTPStatus.FORBIDDEN)
                return False
            return True

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            if length > 2_000_000:
                raise ValueError("Request body too large")
            raw = self.rfile.read(length)
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("Expected JSON object body")
            return data

        def do_GET(self) -> None:  # noqa: N802
            if not self._check_host():
                return
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Referrer-Policy", "no-referrer")
                self.send_header("Set-Cookie", f"ane_session={session_token}; HttpOnly; SameSite=Strict; Path=/")
                self.end_headers()
                self.wfile.write(html_bytes)
                return

            if path == "/api/image":
                qs = parse_qs(urlparse(self.path).query)
                cookie_tok = ""
                raw_cookie = self.headers.get("Cookie", "")
                if raw_cookie:
                    jar: SimpleCookie = SimpleCookie()
                    try:
                        jar.load(raw_cookie)
                        if "ane_session" in jar:
                            cookie_tok = jar["ane_session"].value
                    except Exception:
                        cookie_tok = ""
                token = cookie_tok or self.headers.get("X-ANE-Token", "") or (qs.get("token") or [""])[0]
                if not secrets.compare_digest(token, session_token):
                    self._send_json({"ok": False, "error": "Missing or invalid token"}, HTTPStatus.FORBIDDEN)
                    return
                root_name = (qs.get("root") or [""])[0]
                rel_path = (qs.get("path") or [""])[0]
                try:
                    with lock:
                        img_path, _ = mcp.resolve_image_path(root_name, rel_path)
                    raw = img_path.read_bytes()
                    ext = img_path.suffix.lower()
                    mime = {
                        ".png": "image/png",
                        ".jpg": "image/jpeg",
                        ".jpeg": "image/jpeg",
                        ".webp": "image/webp",
                    }.get(ext, "application/octet-stream")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", mime)
                    self.send_header("Content-Length", str(len(raw)))
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("X-Content-Type-Options", "nosniff")
                    self.end_headers()
                    self.wfile.write(raw)
                except PermissionError as exc:
                    self._send_json({"ok": False, "error": f"PermissionError: {exc}"}, HTTPStatus.FORBIDDEN)
                except (ValueError, FileNotFoundError) as exc:
                    self._send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, HTTPStatus.NOT_FOUND)
                return

            if path == "/api/health":
                if not self._check_api_auth():
                    return
                try:
                    with lock:
                        health = mcp.tool_health({})
                    idx_snap = indexing_snapshot()
                    for r in health.get("roots", []):
                        idx_path = default_index_dir(r["path"])
                        r["index_dir"] = str(idx_path)
                        r["index_disk_bytes"] = _dir_bytes(idx_path)
                        r["indexing"] = idx_snap["roots"].get(r["name"])
                        r["index_error"] = idx_snap["errors"].get(r["name"])
                    health["indexing"] = idx_snap
                    health["watcher"] = watcher.status()
                    health["schedule"] = schedule_status(plist_dir=plist_dir)
                    health["tuning"] = load_tuning_settings()
                    health["usage"] = usage_snapshot()
                    health["config_paths"] = {
                        "roots_file": str(roots_file()),
                        "settings_file": str(_settings_file()),
                        "cache_dir": str(
                            Path(os.getenv("ANE_SEMANTIC_CACHE_DIR", str(Path.home() / ".cache" / "ane-semantic"))).expanduser()
                        ),
                    }
                    self._send_json({"ok": True, "data": health})
                except Exception as exc:
                    self._send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return

            self._send_json({"ok": False, "error": f"Not found: {path}"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            if not self._check_api_auth():
                return
            path = urlparse(self.path).path
            try:
                body = self._read_json()
                if path == "/api/search":
                    # Never block interactive UI searches behind an actively indexing (or unbuilt --home) root!
                    busy_names = set(indexing_snapshot()["roots"].keys())
                    with lock:
                        active_roots = mcp._select_roots(str(body.get("scope", "all")))
                    unbuilt_homes: list[str] = []
                    for entry in active_roots:
                        if entry.is_home:
                            idx_d = default_index_dir(entry.path)
                            if not (
                                (idx_d / "manifest.json").is_file()
                                and ((idx_d / "meta.sqlite").is_file() or (idx_d / "meta.jsonl.gz").is_file())
                            ):
                                busy_names.add(entry.name)
                                unbuilt_homes.append(entry.name)
                    for hn in unbuilt_homes:
                        enqueue_sync_roots(hn, compact=False)
                    search_args = {**body, "skip_unbuilt_roots": sorted(busy_names)}
                    with lock:
                        data = mcp.tool_search(search_args)
                    res_list = data.get("results", [])
                    hit_roots = [r.get("root", "") for r in res_list if r.get("root")]
                    hit_ns = Counter(str(r.get("namespace", "code")) for r in res_list)
                    timings = data.get("timings_ms") or {}
                    record_event(
                        "search",
                        str(body.get("query", "")),
                        elapsed_ms=float(timings.get("total_ms", 0.0)),
                        roots=hit_roots,
                        timings=timings,
                        namespace=str(body.get("namespace", "all")),
                        hits=len(res_list),
                        hit_namespaces=dict(hit_ns),
                    )
                elif path == "/api/grep":
                    with lock:
                        data = mcp.tool_grep(body)
                    matches = data.get("matches", [])
                    hit_roots = [m.get("root", "") for m in matches if m.get("root")]
                    el = float(data.get("elapsed_ms", 0.0))
                    record_event(
                        "grep",
                        str(body.get("pattern", "")),
                        elapsed_ms=el,
                        roots=hit_roots,
                        timings={"grep_ms": el},
                        namespace="grep",
                        hits=len(matches),
                    )
                elif path == "/api/read":
                    with lock:
                        data = mcp.tool_read(body)
                        data.pop("_mcp_image", None)
                    record_event("read", f"{data.get('root')}/{data.get('path')}:{data.get('start_line', 1)}-{data.get('end_line', 1)}")
                elif path == "/api/roots/add":
                    auto_sync = body.get("auto_sync", True) is not False
                    turbo_override = body["turbo"] if "turbo" in body else None
                    with lock:
                        data = mcp.tool_roots({"action": "add", **body})
                    added_name = str((data.get("added") or {}).get("name", ""))
                    queued = (
                        enqueue_sync_roots(added_name, compact=False, turbo=turbo_override)
                        if (auto_sync and added_name)
                        else []
                    )
                    data["indexing_queued"] = bool(queued)
                    data["indexing"] = indexing_snapshot()
                    _sync_watcher_state()
                    record_event("root_add", added_name)
                elif path == "/api/roots/remove":
                    with lock:
                        data = mcp.tool_roots({"action": "remove", **body})
                    _sync_watcher_state()
                    record_event("root_remove", str(body.get("name") or body.get("path") or ""))
                elif path == "/api/sync":
                    turbo_override = body["turbo"] if "turbo" in body else None
                    if body.get("async"):
                        scope = str(body.get("scope", "all"))
                        compact_flag = bool(body.get("compact", False))
                        queued = enqueue_sync_roots(scope, compact=compact_flag, turbo=turbo_override)
                        data = {"async": True, "queued": queued, "indexing": indexing_snapshot()}
                        record_event("sync_queued", f"scope={scope} queued={len(queued)}")
                    else:
                        sync_payload = dict(body)
                        if "turbo" not in sync_payload:
                            sync_payload["turbo"] = bool(load_tuning_settings().get("turbo_indexing", False))
                        with lock:
                            data = mcp.tool_sync(sync_payload)
                        record_event("sync", f"scope={body.get('scope', 'all')} compact={bool(body.get('compact', False))}")
                elif path == "/api/sync/cancel":
                    scope = str(body.get("root") or body.get("scope") or "all")
                    cancelled = cancel_sync_roots(scope)
                    data = {"cancelled": cancelled, "indexing": indexing_snapshot()}
                    record_event("sync_cancel", f"requested={scope} cancelled={len(cancelled)}")
                elif path == "/api/maintain":
                    cur_tuning = load_tuning_settings()
                    use_turbo = bool(body.get("turbo", cur_tuning.get("turbo_indexing", False)))
                    with lock:
                        for eng in mcp._engines.values():
                            eng.close()
                        mcp._engines.clear()
                        data = maintain_all_roots(
                            backend=backend,
                            artifacts_dir=artifacts_dir,
                            ac_only=not bool(body.get("allow_battery", True)),
                            force_compact=bool(body.get("compact", True)),
                            compact_threshold=float(cur_tuning["compact_threshold_pct"]) / 100.0,
                            turbo=use_turbo,
                        )
                    record_event(
                        "maintain",
                        f"{data.get('roots_processed', 0)} root(s)",
                        elapsed_ms=float(data.get("total_s", 0.0)) * 1000.0,
                    )
                elif path == "/api/schedule":
                    action = str(body.get("action", "status"))
                    if action == "install":
                        data = install_schedule(
                            hour=int(body.get("hour", 3)),
                            minute=int(body.get("minute", 0)),
                            backend=str(body.get("backend", resolve_backend(backend))),
                            ac_only=bool(body.get("ac_only", True)),
                            plist_dir=plist_dir,
                            load_agent=load_launchd_agent,
                        )
                        record_event("schedule", f"installed {data.get('schedule')}")
                    elif action == "uninstall":
                        data = uninstall_schedule(plist_dir=plist_dir, unload_agent=load_launchd_agent)
                        record_event("schedule", "disabled")
                    else:
                        data = schedule_status(plist_dir=plist_dir)
                elif path == "/api/tuning":
                    updated = save_tuning_settings(body)
                    with lock:
                        mcp.max_loaded_roots = int(updated["max_loaded_roots"])
                        mcp.set_compute_policy(
                            str(updated["compute_policy"]),
                            gpu_cache_limit_mb=int(updated["gpu_cache_limit_mb"]),
                        )
                    _sync_watcher_state()
                    data = updated
                    record_event(
                        "tuning",
                        f"policy={updated['compute_policy']} turbo={'on' if updated['turbo_indexing'] else 'off'} watch={'on' if updated['live_watch'] else 'off'} gpu<={updated['gpu_cache_limit_mb']}M",
                    )
                elif path == "/api/bench":
                    from .cli import _run_bench

                    rows = max(1_000, min(1_000_000, int(body.get("rows", 100_000))))
                    iters = max(1, min(20, int(body.get("iters", 5))))
                    bench_backend = str(body.get("backend", backend))
                    with lock:
                        data = _run_bench(rows, iters, bench_backend, mcp.artifacts_dir)
                    record_event("bench", f"{rows:,} rows ({data.get('gallery_score_p50_ms')} ms)")
                else:
                    self._send_json({"ok": False, "error": f"Not found: {path}"}, HTTPStatus.NOT_FOUND)
                    return
                self._send_json({"ok": True, "data": data})
            except PermissionError as exc:
                self._send_json({"ok": False, "error": f"PermissionError: {exc}"}, HTTPStatus.FORBIDDEN)
            except (ValueError, FileNotFoundError) as exc:
                self._send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, HTTPStatus.BAD_REQUEST)
            except Exception as exc:
                self._send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)

    class _AneHTTPServer(ThreadingHTTPServer):
        def server_close(self) -> None:
            watcher.stop()
            super().server_close()

    server = _AneHTTPServer((host, port), Handler)
    server.daemon_threads = True
    return server, mcp, session_token


def serve_ui(
    *,
    host: str = "127.0.0.1",
    port: int = 8780,
    backend: str = "auto",
    artifacts_dir: str | Path | None = None,
    repo_root: str | Path | None = None,
    use_metal: bool = True,
    compute_policy: str | None = None,
    gpu_cache_limit_mb: int | None = None,
    open_browser: bool = False,
) -> int:
    """Start the local ane-semantic control panel server."""
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("ane-semantic ui only binds to loopback addresses (127.0.0.1 / localhost) for security")
    server, mcp, _ = create_ui_server(
        host=host,
        port=port,
        backend=backend,
        artifacts_dir=artifacts_dir,
        repo_root=repo_root,
        use_metal=use_metal,
        compute_policy=compute_policy,
        gpu_cache_limit_mb=gpu_cache_limit_mb,
    )
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}"
    print(f"ane-semantic control panel running at {url} (backend={backend}, Ctrl+C to stop)", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        mcp.close()
    return 0
