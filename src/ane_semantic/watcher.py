"""Live index deltas via FSEvents, Linux inotify, or portable mtime polling.

Uses macOS `CoreServices` `FSEventStream` directly via `ctypes` (no watchdog, no Xcode,
no third-party packages) with:
  - Kernel-level journaled file events (zero directory polling, near-0% idle CPU)
  - Persisted `fsevent_id` replay across sleep/reboots
  - Immediate noisy-path filtering inside the callback (SKIP_DIRS, hidden dot-dirs,
    HOME_SKIP_TOP_DIRS, blocked secrets, and ane-semantic's own cache/config dirs)
  - Configurable debounce batching routed to `sync_paths_delta()` on isolated ANE `CPU_AND_NE`
"""

from __future__ import annotations

import ctypes
import ctypes.util
import errno
import os
import select
import struct
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .engine import CODE_EXTS, DOC_EXTS, IMAGE_EXTS, LOG_EXTS, SMALL_CONFIG_JSONS, sync_paths_delta
from .meta_store import read_manifest_header
from .roots import (
    HOME_SKIP_TOP_DIRS,
    config_dir,
    is_blocked_path,
    is_dataless_stub,
    is_skipped_dir,
    load_ignore_patterns,
    matches_ignore,
)
from .vision import MAX_IMAGE_BYTES

# macOS CoreServices FSEvents constants
_kCFStringEncodingUTF8 = 0x08000100
_kFSEventStreamEventIdSinceNow = 0xFFFFFFFFFFFFFFFF
_kFSEventStreamCreateFlagNoDefer = 0x00000002
_kFSEventStreamCreateFlagFileEvents = 0x00000010
_kFSEventStreamEventFlagMustScanSubDirs = 0x00000001
_kFSEventStreamEventFlagItemIsDir = 0x00020000

_WATCH_EXTS: frozenset[str] = frozenset(CODE_EXTS | DOC_EXTS | IMAGE_EXTS)
_MAX_DIR_EXPAND_FILES = 1500
_MAX_PENDING_PER_ROOT = 5000


@dataclass(frozen=True)
class WatchTarget:
    name: str
    path: Path
    index_dir: Path
    is_home: bool = False
    include_logs: bool = False


def _load_darwin_libs() -> tuple[ctypes.CDLL, ctypes.CDLL] | None:
    if sys.platform != "darwin":
        return None
    cf_path = ctypes.util.find_library("CoreFoundation")
    cs_path = ctypes.util.find_library("CoreServices")
    if not cf_path or not cs_path:
        return None
    try:
        cf = ctypes.CDLL(cf_path)
        cs = ctypes.CDLL(cs_path)
    except OSError:
        return None

    cf.CFStringCreateWithCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
    cf.CFStringCreateWithCString.restype = ctypes.c_void_p
    cf.CFArrayCreate.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_long,
        ctypes.c_void_p,
    ]
    cf.CFArrayCreate.restype = ctypes.c_void_p
    cf.CFRelease.argtypes = [ctypes.c_void_p]
    cf.CFRelease.restype = None
    cf.CFRunLoopGetCurrent.argtypes = []
    cf.CFRunLoopGetCurrent.restype = ctypes.c_void_p
    cf.CFRunLoopRunInMode.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_bool]
    cf.CFRunLoopRunInMode.restype = ctypes.c_int32
    cf.CFRunLoopStop.argtypes = [ctypes.c_void_p]
    cf.CFRunLoopStop.restype = None

    cs.FSEventsGetCurrentEventId.argtypes = []
    cs.FSEventsGetCurrentEventId.restype = ctypes.c_uint64
    cs.FSEventStreamCreate.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_double,
        ctypes.c_uint32,
    ]
    cs.FSEventStreamCreate.restype = ctypes.c_void_p
    cs.FSEventStreamScheduleWithRunLoop.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    cs.FSEventStreamScheduleWithRunLoop.restype = None
    cs.FSEventStreamStart.argtypes = [ctypes.c_void_p]
    cs.FSEventStreamStart.restype = ctypes.c_bool
    cs.FSEventStreamStop.argtypes = [ctypes.c_void_p]
    cs.FSEventStreamStop.restype = None
    cs.FSEventStreamInvalidate.argtypes = [ctypes.c_void_p]
    cs.FSEventStreamInvalidate.restype = None
    cs.FSEventStreamRelease.argtypes = [ctypes.c_void_p]
    cs.FSEventStreamRelease.restype = None
    return cf, cs


def fsevents_available() -> bool:
    """Return True if macOS CoreServices FSEvents is available in this environment."""
    return _load_darwin_libs() is not None


# Linux uapi/linux/inotify.h. IN_ONLYDIR also closes the directory-to-file race.
_IN_MODIFY = 0x0002
_IN_CLOSE_WRITE = 0x0008
_IN_MOVED_FROM = 0x0040
_IN_MOVED_TO = 0x0080
_IN_CREATE = 0x0100
_IN_DELETE = 0x0200
_IN_DELETE_SELF = 0x0400
_IN_MOVE_SELF = 0x0800
_IN_Q_OVERFLOW = 0x4000
_IN_IGNORED = 0x8000
_IN_ONLYDIR = 0x01000000
_IN_DONT_FOLLOW = 0x02000000
_IN_ISDIR = 0x40000000
_IN_MASK = (
    _IN_CLOSE_WRITE | _IN_MODIFY | _IN_MOVED_FROM | _IN_MOVED_TO | _IN_CREATE | _IN_DELETE
    | _IN_DELETE_SELF | _IN_MOVE_SELF | _IN_DONT_FOLLOW | _IN_ONLYDIR
)
_IN_EVENT = struct.Struct("iIII")


def _load_inotify() -> ctypes.CDLL | None:
    if sys.platform != "linux":
        return None
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.inotify_init1.argtypes = [ctypes.c_int]
        libc.inotify_add_watch.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32]
        libc.inotify_rm_watch.argtypes = [ctypes.c_int, ctypes.c_int]
        return libc
    except (AttributeError, OSError):
        return None


def inotify_available() -> bool:
    """Check both libc support and the ability to allocate an inotify instance."""
    libc = _load_inotify()
    if libc is None:
        return False
    fd = libc.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
    if fd < 0:
        return False
    os.close(fd)
    return True


def watcher_available() -> bool:
    """Portable polling requires only the standard directory iterator."""
    return fsevents_available() or inotify_available() or callable(os.scandir)


def _decode_inotify_events(data: bytes) -> Iterator[tuple[int, int, int, str]]:
    offset = 0
    while offset + _IN_EVENT.size <= len(data):
        wd, mask, cookie, length = _IN_EVENT.unpack_from(data, offset)
        offset += _IN_EVENT.size
        if offset + length > len(data):
            break
        name = data[offset : offset + length].partition(b"\0")[0]
        yield wd, mask, cookie, os.fsdecode(name)
        offset += length


def current_fsevent_id() -> int:
    """Return the current macOS kernel FSEvents journal cursor (0 on non-macOS)."""
    libs = _load_darwin_libs()
    if libs is None:
        return 0
    _, cs = libs
    try:
        return int(cs.FSEventsGetCurrentEventId())
    except Exception:
        return 0


def _cache_dir_resolved() -> str:
    return str(Path(os.getenv("ANE_SEMANTIC_CACHE_DIR", str(Path.home() / ".cache" / "ane-semantic"))).expanduser().resolve())


def _config_dir_resolved() -> str:
    return str(config_dir().expanduser().resolve())


def _is_eligible_event_rel(
    rel: str,
    *,
    is_home: bool,
    is_dir_event: bool,
    include_logs: bool = False,
) -> bool:
    """Fast pure-string filter run inside the FSEvents callback to drop OS churn immediately."""
    if not rel or rel == ".":
        return False
    parts = rel.split("/")
    if not parts:
        return False
    if is_home and parts[0] in HOME_SKIP_TOP_DIRS:
        return False
    for seg in parts[:-1]:
        if is_skipped_dir(seg):
            return False
    leaf = parts[-1]
    if not leaf or leaf.startswith("."):
        return False
    if is_dir_event:
        return not is_skipped_dir(leaf) and not is_blocked_path(rel)
    if is_blocked_path(rel):
        return False
    if leaf in SMALL_CONFIG_JSONS:
        return True
    dot = leaf.rfind(".")
    if dot <= 0:
        return False
    ext = leaf[dot:].lower()
    if ext in _WATCH_EXTS:
        return True
    return bool(include_logs and ext in LOG_EXTS)


def _expand_directory(
    root_path: Path,
    dir_path: Path,
    *,
    is_home: bool,
    include_logs: bool = False,
) -> list[Path]:
    """Bounded walk of an affected non-root subdirectory (e.g. after `mv dir_a dir_b`)."""
    if not dir_path.is_dir() or dir_path == root_path:
        return []
    ignore_patterns = load_ignore_patterns(root_path)
    out: list[Path] = []
    for cur, dirs, files in os.walk(dir_path, followlinks=False):
        cur_p = Path(cur)
        try:
            rel_cur = str(cur_p.relative_to(root_path))
        except ValueError:
            dirs[:] = []
            continue
        kept_dirs: list[str] = []
        for d in dirs:
            if is_skipped_dir(d):
                continue
            rel_d = f"{rel_cur}/{d}" if rel_cur != "." else d
            if is_home and rel_d.split("/", 1)[0] in HOME_SKIP_TOP_DIRS:
                continue
            if is_blocked_path(rel_d) or matches_ignore(rel_d, ignore_patterns):
                continue
            kept_dirs.append(d)
        dirs[:] = kept_dirs
        for f in files:
            if f.startswith("."):
                continue
            rel_f = f"{rel_cur}/{f}" if rel_cur != "." else f
            if not _is_eligible_event_rel(
                rel_f,
                is_home=is_home,
                is_dir_event=False,
                include_logs=include_logs,
            ):
                continue
            if matches_ignore(rel_f, ignore_patterns):
                continue
            out.append(cur_p / f)
            if len(out) >= _MAX_DIR_EXPAND_FILES:
                return out
    return out


class _WatchTree:
    """Share directory pruning and file eligibility between polling and inotify."""

    def __init__(self, target: WatchTarget) -> None:
        self.target = target
        self.excluded = (Path(_cache_dir_resolved()), Path(_config_dir_resolved()), target.index_dir)
        self.ignore = load_ignore_patterns(target.path)

    def accepts(self, path: Path, is_dir: bool) -> bool:
        if any(path.is_relative_to(base) for base in self.excluded):
            return False
        rel = str(path.relative_to(self.target.path))
        return _is_eligible_event_rel(
            rel, is_home=self.target.is_home, is_dir_event=is_dir, include_logs=self.target.include_logs
        ) and not matches_ignore(rel, self.ignore)

    def walk(
        self, start: Path, stop: threading.Event, register: Callable[[Path], None] | None = None
    ) -> dict[Path, tuple[int, int]]:
        """Register directories or collect file stamps, skipping symlinks in either mode."""
        stamps = {}
        stack = [start]
        while stack and not stop.is_set():
            directory = stack.pop()
            if directory.is_symlink() or any(directory.is_relative_to(base) for base in self.excluded):
                continue
            # Watch before enumerating children so concurrent creates are queued.
            if register is not None:
                register(directory)
            try:
                with os.scandir(directory) as entries:
                    for entry in entries:
                        if entry.is_symlink():
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            path = Path(entry.path)
                            if self.accepts(path, True):
                                stack.append(path)
                        elif register is None and entry.is_file(follow_symlinks=False):
                            path = Path(entry.path)
                            if self.accepts(path, False):
                                try:
                                    st = entry.stat(follow_symlinks=False)
                                except OSError:
                                    continue
                                if not is_dataless_stub(st):
                                    stamps[path] = (st.st_mtime_ns, st.st_size)
            except OSError:
                continue
        return stamps


class LiveIndexWatcher:
    """Debounce native or polled file events and apply targeted index deltas."""

    def __init__(
        self,
        *,
        backend: str = "auto",
        force_polling: bool = False,
        artifacts_dir: str | Path | None = None,
        debounce_s: float = 15.0,
        stream_latency_s: float = 0.4,
        max_image_bytes: int = MAX_IMAGE_BYTES,
        vision_cpu_only: bool = False,
        gpu_cache_limit_mb: int = 256,
        is_root_busy: Callable[[str], bool] | None = None,
        on_delta: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        self.backend = backend
        self._force_polling = force_polling
        self._watch_backend = self._select_backend()
        self._wake_write: int | None = None
        self.artifacts_dir = str(artifacts_dir) if artifacts_dir else None
        self.debounce_s = max(0.15, float(debounce_s))
        self.stream_latency_s = max(0.05, float(stream_latency_s))
        self.max_image_bytes = int(max_image_bytes)
        self.vision_cpu_only = bool(vision_cpu_only)
        self.gpu_cache_limit_mb = int(gpu_cache_limit_mb)
        self._is_root_busy = is_root_busy
        self._on_delta = on_delta

        self._lock = threading.Lock()
        self._targets: list[WatchTarget] = []
        self._target_prefixes: list[tuple[WatchTarget, str]] = []
        self._pending: dict[str, dict[str, Any]] = {}
        self._stop_ev = threading.Event()
        self._flush_wake = threading.Event()
        self._running = False
        self._stream_ready = threading.Event()
        self._run_loop_ref: int | None = None
        self._cf_lib: ctypes.CDLL | None = None
        self._cb_ref: Any = None  # Strong ref preventing GC while CFRunLoop runs!
        self._fse_thread: threading.Thread | None = None
        self._flush_thread: threading.Thread | None = None

        # Telemetry
        self._events_seen = 0
        self._events_dropped = 0
        self._deltas_applied = 0
        self._chunks_added = 0
        self._chunks_tombstoned = 0
        self._last_delta_at: int | None = None
        self._last_delta_ms: float | None = None
        self._last_delta_root: str | None = None
        self._last_error: str | None = None
        self._started_at: float | None = None

    def configure(
        self,
        *,
        debounce_s: float | None = None,
        max_image_bytes: int | None = None,
        vision_cpu_only: bool | None = None,
        gpu_cache_limit_mb: int | None = None,
    ) -> None:
        with self._lock:
            if debounce_s is not None:
                self.debounce_s = max(0.15, float(debounce_s))
            if max_image_bytes is not None:
                self.max_image_bytes = int(max_image_bytes)
            if vision_cpu_only is not None:
                self.vision_cpu_only = bool(vision_cpu_only)
            if gpu_cache_limit_mb is not None:
                self.gpu_cache_limit_mb = int(gpu_cache_limit_mb)

    def _compute_since_id(self, targets: list[WatchTarget]) -> int:
        ids: list[int] = []
        for t in targets:
            mpath = t.index_dir / "manifest.json"
            if not mpath.is_file():
                continue
            try:
                hdr = read_manifest_header(mpath)
                fid = int(hdr.get("fsevent_id") or 0)
                if fid > 0:
                    ids.append(fid)
            except Exception:
                continue
        if not ids:
            return _kFSEventStreamEventIdSinceNow
        cur = current_fsevent_id()
        # Guard against corrupted or wildly out-of-range IDs
        valid = [fid for fid in ids if cur == 0 or fid <= cur]
        return min(valid) if valid else _kFSEventStreamEventIdSinceNow

    def _set_targets_locked(self, targets: list[WatchTarget]) -> None:
        norm = [
            WatchTarget(
                name=t.name,
                path=Path(t.path).expanduser().resolve(),
                index_dir=Path(t.index_dir).expanduser().resolve(),
                is_home=bool(t.is_home),
                include_logs=bool(t.include_logs),
            )
            for t in targets
            if Path(t.path).expanduser().is_dir()
        ]
        # Longest paths first for clarity (all matching ancestor roots receive events)
        norm.sort(key=lambda t: len(str(t.path)), reverse=True)
        self._targets = norm
        self._target_prefixes = [(t, str(t.path).rstrip("/") + "/") for t in norm]

    def _select_backend(self) -> str:
        if not self._force_polling:
            if fsevents_available():
                return "macos_fsevents"
            if inotify_available():
                return "linux_inotify"
        return "polling"

    def start(self, targets: list[WatchTarget]) -> bool:
        """Start a native watcher when available, otherwise poll eligible files."""
        if not watcher_available():
            return False
        self.stop()
        with self._lock:
            self._set_targets_locked(targets)
            if not self._targets:
                return False
            self._stop_ev.clear()
            self._flush_wake.clear()
            self._stream_ready.clear()
            self._last_error = None
            self._running = True
            self._started_at = time.time()
            targets_copy = list(self._targets)
            self._watch_backend = self._select_backend()

        self._fse_thread = threading.Thread(
            target={
                "macos_fsevents": self._run_fsevents_loop,
                "linux_inotify": self._run_inotify_loop,
                "polling": self._run_polling_loop,
            }[self._watch_backend],
            args=(targets_copy,),
            name=f"ane-{self._watch_backend}",
            daemon=True,
        )
        self._flush_thread = threading.Thread(
            target=self._run_flusher_loop,
            name="ane-delta-flusher",
            daemon=True,
        )
        self._fse_thread.start()
        self._flush_thread.start()
        self._stream_ready.wait(timeout=3.0)
        return self._running

    def update_roots(self, targets: list[WatchTarget]) -> bool:
        """Restart the watcher only when the roots or their indexing options change."""
        norm_new = sorted(
            (t.name, str(Path(t.path).expanduser().resolve()), bool(t.is_home), bool(t.include_logs))
            for t in targets
            if Path(t.path).expanduser().is_dir()
        )
        with self._lock:
            norm_cur = sorted((t.name, str(t.path), bool(t.is_home), bool(t.include_logs)) for t in self._targets)
            was_running = self._running
        if norm_new == norm_cur and was_running:
            return True
        if not norm_new:
            self.stop()
            return False
        return self.start(targets)

    def stop(self) -> None:
        with self._lock:
            if not self._running and self._fse_thread is None and self._flush_thread is None:
                return
            self._running = False
            self._stop_ev.set()
            self._flush_wake.set()
            if self._wake_write is not None:
                try:
                    os.write(self._wake_write, b"x")
                except OSError:
                    pass
            rl = self._run_loop_ref
            cf = self._cf_lib
        if rl is not None and cf is not None:
            try:
                cf.CFRunLoopStop(ctypes.c_void_p(rl))
            except Exception:
                pass
        if self._fse_thread is not None and self._fse_thread.is_alive():
            self._fse_thread.join(timeout=3.0)
        if self._flush_thread is not None and self._flush_thread.is_alive():
            self._flush_thread.join(timeout=3.0)
        with self._lock:
            self._fse_thread = None
            self._flush_thread = None
            self._run_loop_ref = None
            self._cb_ref = None
            self._pending.clear()

    def _enqueue(self, target: WatchTarget, path: Path, *, is_dir: bool = False) -> None:
        with self._lock:
            self._events_seen += 1
            bucket = self._pending.setdefault(
                target.name, {"target": target, "files": set(), "dirs": set(), "max_fse_id": 0}
            )
            bucket["last_ev"] = time.monotonic()
            pending = bucket["dirs" if is_dir else "files"]
            limit = 256 if is_dir else _MAX_PENDING_PER_ROOT
            if len(pending) < limit:
                pending.add(str(path))
            else:
                self._events_dropped += 1
        self._flush_wake.set()

    def _run_polling_loop(self, targets: list[WatchTarget]) -> None:
        def snapshot() -> dict[tuple[WatchTarget, Path], tuple[int, int]]:
            result = {}
            for target in targets:
                stamps = _WatchTree(target).walk(target.path, self._stop_ev)
                result.update(((target, path), stamp) for path, stamp in stamps.items())
            return result

        try:
            with self._lock:
                self._watch_backend = "polling"
            previous = snapshot()
            self._stream_ready.set()
            # Avoid frequent whole-tree walks for the default overnight/home configuration.
            while not self._stop_ev.wait(max(0.2, self.stream_latency_s, min(self.debounce_s, 5.0))):
                current = snapshot()
                if self._stop_ev.is_set():
                    break
                for key, stamp in current.items():
                    if previous.get(key) != stamp:
                        self._enqueue(*key)
                for key in previous.keys() - current.keys():
                    self._enqueue(*key)
                previous = current
        finally:
            with self._lock:
                self._running = False
            self._stream_ready.set()

    def _run_inotify_loop(self, targets: list[WatchTarget]) -> None:
        try:
            libc = _load_inotify()
            if libc is not None:
                try:
                    with ExitStack() as stack:
                        fd = libc.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
                        if fd < 0:
                            raise OSError(ctypes.get_errno(), "inotify_init1 failed")
                        stack.callback(os.close, fd)
                        wake_r, wake_w = os.pipe()
                        stack.callback(os.close, wake_r)
                        stack.callback(os.close, wake_w)
                        with self._lock:
                            self._wake_write = wake_w
                        try:
                            self._consume_inotify(targets, libc, fd, wake_r)
                        finally:
                            with self._lock:
                                self._wake_write = None
                    return
                except (OSError, ValueError):
                    # Includes watch/descriptor limits and descriptors outside select's range.
                    # ExitStack releases every kernel watch before the polling baseline is taken.
                    pass
            if not self._stop_ev.is_set():
                self._run_polling_loop(targets)
        finally:
            with self._lock:
                self._running = False
            self._stream_ready.set()

    def _consume_inotify(
        self, targets: list[WatchTarget], libc: ctypes.CDLL, fd: int, wake_r: int
    ) -> None:
        trees = [_WatchTree(target) for target in targets]
        watches: dict[int, Path] = {}

        def register(directory: Path) -> None:
            wd = libc.inotify_add_watch(fd, os.fsencode(directory), _IN_MASK)
            if wd < 0:
                error = ctypes.get_errno()
                if error in (errno.ENOENT, errno.ENOTDIR, errno.EACCES, errno.ELOOP):
                    return  # Gone, replaced, or unreadable during traversal.
                raise OSError(error, os.strerror(error))
            watches[wd] = directory

        def remove_tree(path: Path) -> None:
            # A moved-out directory keeps its watches until explicitly removed.
            for wd, directory in list(watches.items()):
                if directory.is_relative_to(path):
                    watches.pop(wd)
                    libc.inotify_rm_watch(fd, wd)

        for tree in trees:
            tree.walk(tree.target.path, self._stop_ev, register)
        self._stream_ready.set()
        while not self._stop_ev.is_set():
            ready, _, _ = select.select([fd, wake_r], [], [], 0.25)
            if wake_r in ready:
                return
            if fd not in ready:
                continue
            try:
                data = os.read(fd, 65536)
            except BlockingIOError:
                continue
            for wd, mask, _, name in _decode_inotify_events(data):
                if mask & _IN_Q_OVERFLOW:
                    raise OSError(errno.ENOSPC, "inotify queue overflow")
                if mask & _IN_IGNORED:
                    watches.pop(wd, None)
                    continue
                parent = watches.get(wd)
                if parent is None:
                    continue
                path = parent / name if name else parent
                is_dir = bool(mask & (_IN_ISDIR | _IN_DELETE_SELF | _IN_MOVE_SELF))
                if is_dir and mask & (_IN_DELETE | _IN_MOVED_FROM | _IN_DELETE_SELF | _IN_MOVE_SELF):
                    remove_tree(path)
                for tree in trees:
                    if not path.is_relative_to(tree.target.path) or not tree.accepts(path, is_dir):
                        continue
                    self._enqueue(tree.target, path, is_dir=is_dir)
                    if is_dir and mask & (_IN_CREATE | _IN_MOVED_TO):
                        tree.walk(path, self._stop_ev, register)

    def _run_fsevents_loop(self, targets: list[WatchTarget]) -> None:
        libs = _load_darwin_libs()
        if libs is None:
            with self._lock:
                self._running = False
                self._last_error = "CoreServices FSEvents unavailable"
            self._stream_ready.set()
            return

        cf, cs = libs
        cache_prefix = _cache_dir_resolved().rstrip("/") + "/"
        config_prefix = _config_dir_resolved().rstrip("/") + "/"

        # Deduplicate watch paths: if root B is inside root A (e.g. ~/dev/foo inside ~),
        # watching only root A delivers kernel events for both with zero duplicate FSEvents!
        unique_paths: list[str] = []
        for t in sorted(targets, key=lambda x: len(str(x.path))):
            p_str = str(t.path)
            if any(p_str == u or p_str.startswith(u.rstrip("/") + "/") for u in unique_paths):
                continue
            unique_paths.append(p_str)

        cf_strings: list[Any] = []
        cf_array = None
        stream = None

        CB_TYPE = ctypes.CFUNCTYPE(
            None,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint64),
        )

        def _callback(
            _stream_ref: Any,
            _info: Any,
            num_events: int,
            event_paths: Any,
            event_flags: Any,
            event_ids: Any,
        ) -> None:
            now_mono = time.monotonic()
            with self._lock:
                prefixes = list(self._target_prefixes)
            matched_any = False
            for i in range(int(num_events)):
                raw_b = event_paths[i]
                if not raw_b:
                    continue
                ev_path = raw_b.decode("utf-8", errors="ignore")
                if ev_path.startswith(cache_prefix) or ev_path.startswith(config_prefix):
                    continue
                flags = int(event_flags[i])
                ev_id = int(event_ids[i])
                is_dir_ev = bool(flags & (_kFSEventStreamEventFlagItemIsDir | _kFSEventStreamEventFlagMustScanSubDirs))

                for target, prefix in prefixes:
                    if not ev_path.startswith(prefix):
                        continue
                    rel = ev_path[len(prefix) :].rstrip("/")
                    if not _is_eligible_event_rel(
                        rel,
                        is_home=target.is_home,
                        is_dir_event=is_dir_ev,
                        include_logs=target.include_logs,
                    ):
                        continue
                    with self._lock:
                        self._events_seen += 1
                        bucket = self._pending.get(target.name)
                        if bucket is None:
                            bucket = {
                                "target": target,
                                "files": set(),
                                "dirs": set(),
                                "last_ev": now_mono,
                                "max_fse_id": ev_id,
                            }
                            self._pending[target.name] = bucket
                        bucket["last_ev"] = now_mono
                        if ev_id > bucket["max_fse_id"]:
                            bucket["max_fse_id"] = ev_id
                        if is_dir_ev:
                            if len(bucket["dirs"]) < 256:
                                bucket["dirs"].add(ev_path)
                        elif len(bucket["files"]) < _MAX_PENDING_PER_ROOT:
                            bucket["files"].add(ev_path)
                        else:
                            self._events_dropped += 1
                    matched_any = True
            if matched_any:
                self._flush_wake.set()

        cb = CB_TYPE(_callback)
        try:
            for p_str in unique_paths:
                s_ref = cf.CFStringCreateWithCString(None, p_str.encode("utf-8"), _kCFStringEncodingUTF8)
                if s_ref:
                    cf_strings.append(s_ref)
            if not cf_strings:
                with self._lock:
                    self._running = False
                self._stream_ready.set()
                return

            arr_type = ctypes.c_void_p * len(cf_strings)
            c_arr = arr_type(*cf_strings)
            cf_array = cf.CFArrayCreate(None, c_arr, len(cf_strings), None)
            since_id = self._compute_since_id(targets)
            stream_flags = _kFSEventStreamCreateFlagFileEvents | _kFSEventStreamCreateFlagNoDefer
            stream = cs.FSEventStreamCreate(
                None,
                ctypes.cast(cb, ctypes.c_void_p),
                None,
                cf_array,
                since_id,
                float(self.stream_latency_s),
                stream_flags,
            )
            if not stream:
                with self._lock:
                    self._running = False
                    self._last_error = "FSEventStreamCreate returned NULL"
                self._stream_ready.set()
                return

            run_loop = cf.CFRunLoopGetCurrent()
            mode = ctypes.c_void_p.in_dll(cf, "kCFRunLoopDefaultMode")
            cs.FSEventStreamScheduleWithRunLoop(stream, run_loop, mode)
            started = bool(cs.FSEventStreamStart(stream))
            if not started:
                with self._lock:
                    self._running = False
                    self._last_error = "FSEventStreamStart failed"
                self._stream_ready.set()
                return

            with self._lock:
                self._cf_lib = cf
                self._cb_ref = cb
                self._run_loop_ref = int(run_loop)
            self._stream_ready.set()

            while not self._stop_ev.is_set():
                cf.CFRunLoopRunInMode(mode, 0.25, False)
        except Exception as exc:
            with self._lock:
                self._last_error = f"{type(exc).__name__}: {exc}"
                self._running = False
            self._stream_ready.set()
        finally:
            if stream:
                try:
                    cs.FSEventStreamStop(stream)
                    cs.FSEventStreamInvalidate(stream)
                    cs.FSEventStreamRelease(stream)
                except Exception:
                    pass
            if cf_array:
                try:
                    cf.CFRelease(cf_array)
                except Exception:
                    pass
            for s_ref in cf_strings:
                try:
                    cf.CFRelease(s_ref)
                except Exception:
                    pass
            with self._lock:
                self._run_loop_ref = None
                self._running = False

    def _run_flusher_loop(self) -> None:
        while not self._stop_ev.is_set():
            with self._lock:
                wait_s = min(0.25, max(0.05, self.debounce_s / 3.0))
            self._flush_wake.wait(timeout=wait_s)
            self._flush_wake.clear()
            if self._stop_ev.is_set():
                break

            ready_batches: list[tuple[WatchTarget, list[str], list[str], int]] = []
            now_mono = time.monotonic()
            with self._lock:
                debounce_s = self.debounce_s
                for r_name, bucket in list(self._pending.items()):
                    total_items = len(bucket["files"]) + len(bucket["dirs"])
                    if total_items == 0:
                        self._pending.pop(r_name, None)
                        continue
                    age = now_mono - float(bucket["last_ev"])
                    if age >= debounce_s or total_items >= 500:
                        if self._is_root_busy is not None and self._is_root_busy(r_name):
                            # Defer flush while an explicit background full/incremental sync owns this root
                            bucket["last_ev"] = now_mono
                            continue
                        ready_batches.append(
                            (
                                bucket["target"],
                                sorted(bucket["files"]),
                                sorted(bucket["dirs"]),
                                int(bucket["max_fse_id"]),
                            )
                        )
                        self._pending.pop(r_name, None)

            for target, files, dirs, max_fse_id in ready_batches:
                if self._stop_ev.is_set():
                    break
                self._flush_one(target, files, dirs, max_fse_id)

    def _flush_one(self, target: WatchTarget, files: list[str], dirs: list[str], max_fse_id: int) -> None:
        if not (target.index_dir / "manifest.json").is_file():
            return
        expanded: list[str | Path] = list(files)
        for d_str in dirs:
            dp = Path(d_str)
            if dp.is_dir():
                if self._watch_backend == "macos_fsevents":
                    expanded.extend(
                        _expand_directory(
                            target.path,
                            dp,
                            is_home=target.is_home,
                            include_logs=target.include_logs,
                        )
                    )
                else:
                    expanded.extend(_WatchTree(target).walk(dp, self._stop_ev))
            else:
                # Pass deleted/moved directory path so sync_paths_delta tombstones children via PK range scan
                expanded.append(dp)
        if not expanded:
            return
        with self._lock:
            max_img = self.max_image_bytes
            v_cpu = self.vision_cpu_only
            gpu_cap = self.gpu_cache_limit_mb
        try:
            res = sync_paths_delta(
                target.path,
                target.index_dir,
                expanded,
                backend=self.backend,
                artifacts_dir=self.artifacts_dir,
                is_home=target.is_home,
                include_logs=target.include_logs,
                include_images=(max_img > 0),
                max_image_bytes=max_img,
                gpu_cache_limit_mb=gpu_cap,
                vision_cpu_only=v_cpu,
                turbo=False,  # Keep live deltas on the configured worker.
                fsevent_id=max_fse_id or current_fsevent_id(),
            )
            mode = str(res.get("mode", "noop"))
            new_c = int(res.get("new_chunks", 0) or 0)
            tomb_c = int(res.get("tombstoned_chunks", 0) or 0)
            if mode in ("delta", "incremental") and (new_c > 0 or tomb_c > 0 or res.get("deleted_files")):
                with self._lock:
                    self._deltas_applied += 1
                    self._chunks_added += new_c
                    self._chunks_tombstoned += tomb_c
                    self._last_delta_at = int(time.time())
                    self._last_delta_ms = float(res.get("elapsed_ms", 0.0))
                    self._last_delta_root = target.name
                    self._last_error = None
                if self._on_delta is not None:
                    self._on_delta(target.name, res)
        except Exception as exc:
            with self._lock:
                self._last_error = f"{target.name}: {type(exc).__name__}: {exc}"

    def status(self) -> dict[str, Any]:
        with self._lock:
            pending_total = sum(len(b["files"]) + len(b["dirs"]) for b in self._pending.values())
            return {
                "available": watcher_available(),
                "running": self._running,
                "backend": self._watch_backend,
                "debounce_s": self.debounce_s,
                "watched_roots": [t.name for t in self._targets],
                "events_seen": self._events_seen,
                "events_dropped": self._events_dropped,
                "pending_paths": pending_total,
                "deltas_applied": self._deltas_applied,
                "chunks_added": self._chunks_added,
                "chunks_tombstoned": self._chunks_tombstoned,
                "last_delta_at": self._last_delta_at,
                "last_delta_ms": self._last_delta_ms,
                "last_delta_root": self._last_delta_root,
                "last_error": self._last_error,
            }
