"""Zero-dependency on-disk SQLite + FTS5 metadata, file_state, and O(1) append-only delta store.

Indexes under `SQLITE_META_THRESHOLD` (50,000 chunks) stay on the ultra-fast in-memory
C99 BM25 + dict path. Large indexes (e.g. multi-million-chunk `--home` builds) store chunk
metadata, `file_state`, `tombstones`, and a contentless FTS5 inverted index in WAL-mode
`meta.sqlite`, keeping `manifest.json` under ~1 KiB and appending daily edits into tiny
`delta_768_f16.bin` + `delta_chunks.jsonl` sidecars instead of rewriting multi-GB base files.
"""

from __future__ import annotations

import gzip
import json
import os
import re
import sqlite3
import threading
import time
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

SQLITE_META_THRESHOLD = 50_000
DELTA_EMB_FILE = "delta_768_f16.bin"
DELTA_CHUNKS_FILE = "delta_chunks.jsonl"
_EMB_ROW_BYTES = 768 * 2  # float16[768]

_FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9_]{2,}")
_FTS_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "from", "that", "this", "into", "have", "has",
        "are", "was", "were", "been", "being", "not", "but", "can", "all", "any",
        "how", "what", "when", "where", "which", "who", "why", "does", "use", "using",
        "file", "files", "code", "line", "lines", "function", "class", "method",
    }
)


def fts5_available() -> bool:
    """Return True if Python's built-in sqlite3 supports FTS5."""
    try:
        con = sqlite3.connect(":memory:")
        try:
            con.execute("CREATE VIRTUAL TABLE _t USING fts5(x)")
            return True
        finally:
            con.close()
    except sqlite3.Error:
        return False


def read_manifest_header(mpath: Path) -> dict[str, Any]:
    """Read manifest top-level metadata without parsing multi-hundred-MB `file_state` maps."""
    try:
        st = mpath.stat()
    except OSError:
        return {}
    try:
        if st.st_size > 262_144:
            with mpath.open("rb") as fh:
                head = fh.read(262_144).decode("utf-8", errors="ignore")
            marker = head.find('"file_state"')
            if marker > 0:
                prefix = head[:marker].rstrip().rstrip(",") + "\n}"
                try:
                    data = json.loads(prefix)
                    if isinstance(data, dict):
                        return data
                except ValueError:
                    pass
        data = json.loads(mpath.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _ensure_aux_tables(con: sqlite3.Connection) -> None:
    con.executescript(
        """
        CREATE TABLE IF NOT EXISTS file_state (
            path TEXT PRIMARY KEY,
            mtime_ns INTEGER NOT NULL,
            size INTEGER NOT NULL,
            chunk_ids TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS tombstones (
            id INTEGER PRIMARY KEY
        );
        CREATE TABLE IF NOT EXISTS index_meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS log_tail_state (
            path TEXT PRIMARY KEY,
            inode INTEGER NOT NULL,
            byte_offset INTEGER NOT NULL,
            line_count INTEGER NOT NULL,
            head_sha256 TEXT NOT NULL
        );
        """
    )


def write_sqlite_meta(
    out_path: Path,
    chunks: Iterable[dict[str, Any]],
    *,
    tombstoned_ids: set[int] | None = None,
    file_state: dict[str, dict[str, Any]] | None = None,
    index_meta: dict[str, Any] | None = None,
    log_tail_state: dict[str, dict[str, Any]] | None = None,
    batch_size: int = 50_000,
) -> int:
    """Atomically write WAL-mode `meta.sqlite` (chunks, contentless FTS5, file_state, tombstones)."""
    tomb = tombstoned_ids or set()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp")
    for suffix in ("", "-wal", "-shm"):
        p = Path(str(tmp_path) + suffix)
        if p.exists():
            p.unlink()

    con = sqlite3.connect(str(tmp_path))
    written = 0
    try:
        con.executescript(
            """
            PRAGMA page_size = 8192;
            PRAGMA journal_mode = OFF;
            PRAGMA synchronous = OFF;
            PRAGMA temp_store = MEMORY;
            PRAGMA cache_size = -262144;
            CREATE TABLE chunks (
                id INTEGER PRIMARY KEY,
                namespace TEXT NOT NULL,
                path TEXT NOT NULL,
                start_line INTEGER NOT NULL,
                end_line INTEGER NOT NULL,
                symbols TEXT NOT NULL,
                preview TEXT NOT NULL,
                width INTEGER,
                height INTEGER,
                format TEXT,
                size INTEGER
            );
            CREATE VIRTUAL TABLE chunks_fts USING fts5(
                path,
                symbols,
                text,
                content='',
                tokenize="unicode61 tokenchars '_'"
            );
            """
        )
        _ensure_aux_tables(con)

        meta_batch: list[tuple[Any, ...]] = []
        fts_batch: list[tuple[Any, ...]] = []

        def _flush() -> None:
            if not meta_batch:
                return
            with con:
                con.executemany(
                    "INSERT INTO chunks (id, namespace, path, start_line, end_line, symbols, preview, width, height, format, size) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    meta_batch,
                )
                con.executemany(
                    "INSERT INTO chunks_fts (rowid, path, symbols, text) VALUES (?, ?, ?, ?)",
                    fts_batch,
                )
            meta_batch.clear()
            fts_batch.clear()

        for row in chunks:
            cid = int(row["id"])
            if cid in tomb:
                continue
            syms = row.get("symbols") or []
            sym_json = json.dumps(syms, separators=(",", ":"))
            sym_str = " ".join(str(s) for s in syms)
            path_str = str(row["path"])
            meta_batch.append(
                (
                    cid,
                    str(row["namespace"]),
                    path_str,
                    int(row.get("start_line", 1)),
                    int(row.get("end_line", 1)),
                    sym_json,
                    str(row.get("preview", "")),
                    row.get("width"),
                    row.get("height"),
                    row.get("format"),
                    row.get("size"),
                )
            )
            fts_batch.append((cid, path_str, sym_str, str(row.get("text", ""))))
            written += 1
            if len(meta_batch) >= batch_size:
                _flush()
        _flush()

        if tomb:
            with con:
                con.executemany("INSERT OR IGNORE INTO tombstones (id) VALUES (?)", ((int(i),) for i in tomb))

        if file_state:
            fs_batch: list[tuple[str, int, int, str]] = []
            for rel, meta in file_state.items():
                fs_batch.append(
                    (
                        str(rel),
                        int(meta.get("mtime_ns", 0)),
                        int(meta.get("size", 0)),
                        json.dumps([int(x) for x in meta.get("chunk_ids", [])], separators=(",", ":")),
                    )
                )
                if len(fs_batch) >= batch_size:
                    with con:
                        con.executemany(
                            "INSERT OR REPLACE INTO file_state (path, mtime_ns, size, chunk_ids) VALUES (?, ?, ?, ?)",
                            fs_batch,
                        )
                    fs_batch.clear()
            if fs_batch:
                with con:
                    con.executemany(
                        "INSERT OR REPLACE INTO file_state (path, mtime_ns, size, chunk_ids) VALUES (?, ?, ?, ?)",
                        fs_batch,
                    )

        if log_tail_state:
            with con:
                con.executemany(
                    "INSERT OR REPLACE INTO log_tail_state (path, inode, byte_offset, line_count, head_sha256) "
                    "VALUES (?, ?, ?, ?, ?)",
                    [
                        (
                            str(rel),
                            int(meta.get("inode", 0)),
                            int(meta.get("byte_offset", 0)),
                            int(meta.get("line_count", 0)),
                            str(meta.get("head_sha256", "")),
                        )
                        for rel, meta in log_tail_state.items()
                    ],
                )

        if index_meta:
            with con:
                con.executemany(
                    "INSERT OR REPLACE INTO index_meta (key, value) VALUES (?, ?)",
                    ((str(k), json.dumps(v, separators=(",", ":"))) for k, v in index_meta.items()),
                )

        # Switch to WAL mode for concurrent reads during live append-only delta updates
        con.execute("PRAGMA journal_mode = WAL")
        con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        con.close()
        for suffix in ("-wal", "-shm"):
            p = Path(str(tmp_path) + suffix)
            if p.exists():
                p.unlink()
            dst_aux = Path(str(out_path) + suffix)
            if dst_aux.exists():
                dst_aux.unlink()
        os.replace(tmp_path, out_path)
    except Exception:
        try:
            con.close()
        except Exception:
            pass
        for suffix in ("", "-wal", "-shm"):
            p = Path(str(tmp_path) + suffix)
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass
        raise
    return written


def migrate_file_state_to_sqlite(index_dir: str | Path, *, fsevent_id: int | None = None) -> dict[str, Any]:
    """Move `file_state` and `tombstoned_ids` from a large `manifest.json` into `meta.sqlite` (zero re-embed).

    Shrinks multi-hundred-MB `manifest.json` down to <1 KiB and enables O(1) append-only delta updates.
    """
    t0 = time.perf_counter()
    idx = Path(index_dir).expanduser().resolve()
    db_path = idx / "meta.sqlite"
    mpath = idx / "manifest.json"
    if not db_path.is_file() or not mpath.is_file():
        raise FileNotFoundError(f"Expected meta.sqlite and manifest.json in {idx}")

    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    if manifest.get("file_state_in_sqlite"):
        return {"migrated": False, "already_migrated": True, "index_dir": str(idx)}

    file_state = manifest.get("file_state") or {}
    tomb_ids = [int(x) for x in manifest.get("tombstoned_ids", [])]
    base_rows = int(manifest.get("base_rows", manifest.get("total_chunks", 0)))
    delta_rows = int(manifest.get("delta_rows", 0))
    next_id = max(base_rows + delta_rows, int(manifest.get("total_chunks", 0)))

    con = sqlite3.connect(str(db_path), timeout=30.0)
    try:
        con.execute("PRAGMA journal_mode = WAL")
        con.execute("PRAGMA synchronous = NORMAL")
        con.execute("PRAGMA cache_size = -131072")
        _ensure_aux_tables(con)

        batch: list[tuple[str, int, int, str]] = []
        count_files = 0
        for rel, meta in file_state.items():
            batch.append(
                (
                    str(rel),
                    int(meta.get("mtime_ns", 0)),
                    int(meta.get("size", 0)),
                    json.dumps([int(x) for x in meta.get("chunk_ids", [])], separators=(",", ":")),
                )
            )
            count_files += 1
            if len(batch) >= 50_000:
                with con:
                    con.executemany(
                        "INSERT OR REPLACE INTO file_state (path, mtime_ns, size, chunk_ids) VALUES (?, ?, ?, ?)",
                        batch,
                    )
                batch.clear()
        if batch:
            with con:
                con.executemany(
                    "INSERT OR REPLACE INTO file_state (path, mtime_ns, size, chunk_ids) VALUES (?, ?, ?, ?)",
                    batch,
                )

        if tomb_ids:
            with con:
                con.executemany("INSERT OR IGNORE INTO tombstones (id) VALUES (?)", ((i,) for i in tomb_ids))

        meta_kv = {
            "base_rows": base_rows,
            "delta_rows": delta_rows,
            "next_id": next_id,
            "fsevent_id": int(fsevent_id or manifest.get("fsevent_id") or 0),
        }
        with con:
            con.executemany(
                "INSERT OR REPLACE INTO index_meta (key, value) VALUES (?, ?)",
                ((k, json.dumps(v)) for k, v in meta_kv.items()),
            )
        con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        con.close()

    slim_manifest = {
        "version": int(manifest.get("version", 3)),
        "source_dir": manifest["source_dir"],
        "is_home": bool(manifest.get("is_home", False)),
        "include_logs": bool(manifest.get("include_logs", False)),
        "file_state_in_sqlite": True,
        "base_rows": base_rows,
        "delta_rows": delta_rows,
        "total_chunks": next_id,
        "active_chunks": int(manifest.get("active_chunks", 0)),
        "tombstone_count": len(tomb_ids),
        "tombstoned_ids": [],
        "counts": manifest.get("counts") or {"code": 0, "doc": 0, "image": 0},
        "backend": manifest.get("backend", "coreml_ane"),
        "index_accelerator": manifest.get("index_accelerator", manifest.get("backend", "coreml_ane")),
        "encode_s": manifest.get("encode_s", 0.0),
        "total_s": manifest.get("total_s", 0.0),
        "updated_at": int(manifest.get("updated_at", time.time())),
        "fsevent_id": int(fsevent_id or manifest.get("fsevent_id") or 0),
    }
    tmp_m = mpath.with_name(f".manifest.{os.getpid()}.tmp")
    tmp_m.write_text(json.dumps(slim_manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_m, mpath)

    return {
        "migrated": True,
        "index_dir": str(idx),
        "files_migrated": count_files,
        "tombstones": len(tomb_ids),
        "manifest_bytes": mpath.stat().st_size,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def upgrade_index_to_sqlite(index_dir: str | Path, *, fsevent_id: int | None = None) -> dict[str, Any]:
    """Stream an existing `meta.jsonl.gz` into `meta.sqlite` + migrate `file_state` (zero re-embed)."""
    t0 = time.perf_counter()
    idx = Path(index_dir).expanduser().resolve()
    gz_path = idx / "meta.jsonl.gz"
    mpath = idx / "manifest.json"
    if not gz_path.is_file():
        raise FileNotFoundError(f"Missing meta.jsonl.gz in {idx}")
    manifest = json.loads(mpath.read_text(encoding="utf-8")) if mpath.is_file() else {}
    tomb = {int(x) for x in manifest.get("tombstoned_ids", [])}
    file_state = manifest.get("file_state") or {}
    base_rows = int(manifest.get("base_rows", manifest.get("total_chunks", 0)))

    def _iter_rows() -> Iterable[dict[str, Any]]:
        with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)

    out_db = idx / "meta.sqlite"
    rows = write_sqlite_meta(
        out_db,
        _iter_rows(),
        tombstoned_ids=tomb,
        file_state=file_state,
        index_meta={
            "base_rows": base_rows,
            "delta_rows": 0,
            "next_id": base_rows,
            "fsevent_id": int(fsevent_id or manifest.get("fsevent_id") or 0),
        },
    )
    if mpath.is_file() and not manifest.get("file_state_in_sqlite"):
        slim = {
            "version": int(manifest.get("version", 3)),
            "source_dir": manifest["source_dir"],
            "is_home": bool(manifest.get("is_home", False)),
            "file_state_in_sqlite": True,
            "base_rows": base_rows,
            "delta_rows": 0,
            "total_chunks": base_rows,
            "active_chunks": int(manifest.get("active_chunks", rows)),
            "tombstone_count": len(tomb),
            "tombstoned_ids": [],
            "counts": manifest.get("counts") or {"code": 0, "doc": 0, "image": 0},
            "backend": manifest.get("backend", "coreml_ane"),
            "index_accelerator": manifest.get("index_accelerator", manifest.get("backend", "coreml_ane")),
            "encode_s": manifest.get("encode_s", 0.0),
            "total_s": manifest.get("total_s", 0.0),
            "updated_at": int(manifest.get("updated_at", time.time())),
            "fsevent_id": int(fsevent_id or manifest.get("fsevent_id") or 0),
        }
        tmp_m = mpath.with_name(f".manifest.{os.getpid()}.tmp")
        tmp_m.write_text(json.dumps(slim, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_m, mpath)

    return {
        "index_dir": str(idx),
        "sqlite_path": str(out_db),
        "rows": rows,
        "sqlite_bytes": out_db.stat().st_size if out_db.is_file() else 0,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def load_delta_vectors(index_dir: Path, *, expected_rows: int | None = None) -> np.ndarray:
    """Load appended float16[delta_rows, 768] vectors from `delta_768_f16.bin` safely."""
    p = index_dir / DELTA_EMB_FILE
    if not p.is_file():
        return np.zeros((0, 768), dtype=np.float16)
    size = p.stat().st_size
    n_rows = size // _EMB_ROW_BYTES
    if expected_rows is not None:
        n_rows = min(n_rows, max(0, int(expected_rows)))
    if n_rows <= 0:
        return np.zeros((0, 768), dtype=np.float16)
    return np.fromfile(str(p), dtype=np.float16, count=n_rows * 768).reshape(n_rows, 768)


def load_delta_chunk_headers(index_dir: Path, *, start_row: int = 0, expected_rows: int | None = None) -> list[tuple[int, str]]:
    """Read `(chunk_id, namespace)` pairs from `delta_chunks.jsonl` starting at `start_row`."""
    p = index_dir / DELTA_CHUNKS_FILE
    if not p.is_file():
        return []
    out: list[tuple[int, str]] = []
    with p.open("rt", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            if expected_rows is not None and idx >= expected_rows:
                break
            if idx < start_row or not line.strip():
                continue
            row = json.loads(line)
            out.append((int(row["id"]), str(row["namespace"])))
    return out


def apply_sqlite_delta(
    index_dir: str | Path,
    *,
    deleted_paths: Sequence[str],
    updated_file_meta: dict[str, tuple[int, int]],
    new_chunks: list[dict[str, Any]],
    new_emb768: np.ndarray,
    backend_used: str | None = None,
    accelerator_used: str | None = None,
    fsevent_id: int | None = None,
    append_only_paths: set[str] | None = None,
    updated_tail_meta: dict[str, dict[str, Any]] | None = None,
    include_logs: bool | None = None,
) -> dict[str, Any]:
    """O(1) append-only delta update onto WAL `meta.sqlite` + `delta_768_f16.bin` + `delta_chunks.jsonl`.

    Never rewrites the multi-GB base `embeddings_768_f16.npy`, `*_256_i8.npy`, or `meta.jsonl.gz`.
    """
    t0 = time.perf_counter()
    idx = Path(index_dir).expanduser().resolve()
    db_path = idx / "meta.sqlite"
    mpath = idx / "manifest.json"
    if not db_path.is_file() or not mpath.is_file():
        raise FileNotFoundError(f"Expected WAL meta.sqlite and manifest.json in {idx}")

    manifest = read_manifest_header(mpath)
    if not manifest.get("file_state_in_sqlite"):
        migrate_file_state_to_sqlite(idx, fsevent_id=fsevent_id)
        manifest = read_manifest_header(mpath)

    base_rows = int(manifest.get("base_rows", manifest.get("total_chunks", 0)))
    prev_delta_rows = int(manifest.get("delta_rows", 0))
    next_id = base_rows + prev_delta_rows
    counts = dict(manifest.get("counts") or {"code": 0, "doc": 0, "image": 0})
    for ns in ("code", "doc", "image"):
        counts.setdefault(ns, 0)

    del_set = list(dict.fromkeys(str(p) for p in deleted_paths))
    upd_paths = list(updated_file_meta.keys())
    append_set = {str(p) for p in (append_only_paths or ())}
    replace_paths = list(dict.fromkeys([*del_set, *(p for p in upd_paths if p not in append_set)]))
    append_upd_paths = [p for p in upd_paths if p in append_set]

    con = sqlite3.connect(str(db_path), timeout=30.0)
    try:
        con.execute("PRAGMA journal_mode = WAL")
        con.execute("PRAGMA synchronous = NORMAL")
        _ensure_aux_tables(con)

        # 1) Look up superseded chunk IDs for deleted/replaced paths (append-only log tails keep prior IDs!)
        old_ids: list[int] = []
        if replace_paths:
            for s in range(0, len(replace_paths), 500):
                batch_p = replace_paths[s : s + 500]
                ph = ",".join("?" for _ in batch_p)
                for (cids_json,) in con.execute(f"SELECT chunk_ids FROM file_state WHERE path IN ({ph})", batch_p):
                    try:
                        for cid in json.loads(cids_json):
                            old_ids.append(int(cid))
                    except ValueError:
                        continue
        old_ids = list(dict.fromkeys(old_ids))

        # Preserve existing chunk IDs for true O(1) append-only tail updates
        existing_append_ids: dict[str, list[int]] = {}
        if append_upd_paths:
            for s in range(0, len(append_upd_paths), 500):
                batch_a = append_upd_paths[s : s + 500]
                ph = ",".join("?" for _ in batch_a)
                for path_str, cids_json in con.execute(
                    f"SELECT path, chunk_ids FROM file_state WHERE path IN ({ph})", batch_a
                ):
                    try:
                        existing_append_ids[str(path_str)] = [int(cid) for cid in json.loads(cids_json)]
                    except ValueError:
                        existing_append_ids[str(path_str)] = []

        # Count namespaces of old active chunks before deleting from `chunks`
        removed_by_ns: dict[str, int] = {"code": 0, "doc": 0, "image": 0}
        if old_ids:
            for s in range(0, len(old_ids), 500):
                batch_id = old_ids[s : s + 500]
                ph = ",".join("?" for _ in batch_id)
                for (ns,) in con.execute(f"SELECT namespace FROM chunks WHERE id IN ({ph})", batch_id):
                    if ns in removed_by_ns:
                        removed_by_ns[ns] += 1

        # 2) Assign contiguous IDs starting at base_rows + prev_delta_rows
        assigned_chunks: list[dict[str, Any]] = []
        chunks_by_path: dict[str, list[int]] = {p: [] for p in upd_paths}
        added_by_ns: dict[str, int] = {"code": 0, "doc": 0, "image": 0}
        for offset, ch in enumerate(new_chunks):
            cid = next_id + offset
            rec = dict(ch)
            rec["id"] = cid
            assigned_chunks.append(rec)
            rel = str(rec["path"])
            chunks_by_path.setdefault(rel, []).append(cid)
            ns = str(rec["namespace"])
            if ns in added_by_ns:
                added_by_ns[ns] += 1

        # 3) Crash-safe append to delta vector + delta chunk sidecars (truncate any uncommitted crash tail first!)
        delta_emb_path = idx / DELTA_EMB_FILE
        delta_chunks_path = idx / DELTA_CHUNKS_FILE
        if assigned_chunks:
            emb_f16 = np.ascontiguousarray(new_emb768, dtype=np.float16)
            if emb_f16.shape != (len(assigned_chunks), 768):
                raise ValueError(f"Expected delta embedding shape {(len(assigned_chunks), 768)}, got {emb_f16.shape}")

            # Trim any partial tail left by a prior hard power-cut beyond prev_delta_rows
            expected_bytes = prev_delta_rows * _EMB_ROW_BYTES
            with delta_emb_path.open("a+b") as fh:
                fh.seek(0, os.SEEK_END)
                if fh.tell() != expected_bytes:
                    fh.truncate(expected_bytes)
                    fh.seek(expected_bytes)
                fh.write(emb_f16.tobytes())
                fh.flush()
                os.fsync(fh.fileno())

            # Ensure delta_chunks.jsonl has exactly prev_delta_rows lines before appending
            if delta_chunks_path.is_file():
                existing_lines = delta_chunks_path.read_text(encoding="utf-8").splitlines()
                if len(existing_lines) != prev_delta_rows:
                    kept = existing_lines[:prev_delta_rows]
                    delta_chunks_path.write_text(("\n".join(kept) + "\n") if kept else "", encoding="utf-8")
            with delta_chunks_path.open("at", encoding="utf-8") as fh:
                for rec in assigned_chunks:
                    fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
                fh.flush()
                os.fsync(fh.fileno())

        # 4) Commit SQLite WAL transaction atomically
        new_delta_rows = prev_delta_rows + len(assigned_chunks)
        new_next_id = base_rows + new_delta_rows
        for ns in ("code", "doc", "image"):
            counts[ns] = max(0, int(counts.get(ns, 0)) - removed_by_ns[ns] + added_by_ns[ns])

        with con:
            if old_ids:
                con.executemany("INSERT OR IGNORE INTO tombstones (id) VALUES (?)", ((i,) for i in old_ids))
                for s in range(0, len(old_ids), 500):
                    batch_id = old_ids[s : s + 500]
                    ph = ",".join("?" for _ in batch_id)
                    con.execute(f"DELETE FROM chunks WHERE id IN ({ph})", batch_id)
            if del_set:
                for s in range(0, len(del_set), 500):
                    batch_d = del_set[s : s + 500]
                    ph = ",".join("?" for _ in batch_d)
                    con.execute(f"DELETE FROM file_state WHERE path IN ({ph})", batch_d)
                    con.execute(f"DELETE FROM log_tail_state WHERE path IN ({ph})", batch_d)
            if assigned_chunks:
                con.executemany(
                    "INSERT INTO chunks (id, namespace, path, start_line, end_line, symbols, preview, width, height, format, size) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [
                        (
                            int(r["id"]),
                            str(r["namespace"]),
                            str(r["path"]),
                            int(r.get("start_line", 1)),
                            int(r.get("end_line", 1)),
                            json.dumps(r.get("symbols") or [], separators=(",", ":")),
                            str(r.get("preview", "")),
                            r.get("width"),
                            r.get("height"),
                            r.get("format"),
                            r.get("size"),
                        )
                        for r in assigned_chunks
                    ],
                )
                con.executemany(
                    "INSERT INTO chunks_fts (rowid, path, symbols, text) VALUES (?, ?, ?, ?)",
                    [
                        (
                            int(r["id"]),
                            str(r["path"]),
                            " ".join(str(s) for s in (r.get("symbols") or [])),
                            str(r.get("text", "")),
                        )
                        for r in assigned_chunks
                    ],
                )
            if updated_file_meta:
                con.executemany(
                    "INSERT OR REPLACE INTO file_state (path, mtime_ns, size, chunk_ids) VALUES (?, ?, ?, ?)",
                    [
                        (
                            rel,
                            int(mtime_ns),
                            int(sz),
                            json.dumps(
                                (existing_append_ids.get(rel, []) + chunks_by_path.get(rel, []))
                                if rel in append_set
                                else chunks_by_path.get(rel, []),
                                separators=(",", ":"),
                            ),
                        )
                        for rel, (mtime_ns, sz) in updated_file_meta.items()
                    ],
                )
            if updated_tail_meta:
                con.executemany(
                    "INSERT OR REPLACE INTO log_tail_state (path, inode, byte_offset, line_count, head_sha256) "
                    "VALUES (?, ?, ?, ?, ?)",
                    [
                        (
                            str(rel),
                            int(meta.get("inode", 0)),
                            int(meta.get("byte_offset", 0)),
                            int(meta.get("line_count", 0)),
                            str(meta.get("head_sha256", "")),
                        )
                        for rel, meta in updated_tail_meta.items()
                    ],
                )

            tomb_total = int(con.execute("SELECT COUNT(*) FROM tombstones").fetchone()[0])
            eff_fse = int(fsevent_id) if fsevent_id is not None else int(manifest.get("fsevent_id") or 0)
            con.executemany(
                "INSERT OR REPLACE INTO index_meta (key, value) VALUES (?, ?)",
                [
                    ("base_rows", json.dumps(base_rows)),
                    ("delta_rows", json.dumps(new_delta_rows)),
                    ("next_id", json.dumps(new_next_id)),
                    ("fsevent_id", json.dumps(eff_fse)),
                ],
            )
    finally:
        con.close()

    # 5) Atomically commit tiny <1 KiB manifest.json
    eff_include_logs = bool(manifest.get("include_logs", False) if include_logs is None else include_logs)
    updated_manifest = {
        "version": int(manifest.get("version", 3)),
        "source_dir": manifest["source_dir"],
        "is_home": bool(manifest.get("is_home", False)),
        "include_logs": eff_include_logs,
        "file_state_in_sqlite": True,
        "base_rows": base_rows,
        "delta_rows": new_delta_rows,
        "total_chunks": new_next_id,
        "active_chunks": sum(counts.values()),
        "tombstone_count": tomb_total,
        "tombstoned_ids": [],
        "counts": counts,
        "backend": backend_used or manifest.get("backend", "coreml_ane"),
        "index_accelerator": accelerator_used or manifest.get("index_accelerator", manifest.get("backend", "coreml_ane")),
        "encode_s": manifest.get("encode_s", 0.0),
        "total_s": manifest.get("total_s", 0.0),
        "updated_at": int(time.time()),
        "fsevent_id": eff_fse,
    }
    tmp_m = mpath.with_name(f".manifest.{os.getpid()}.tmp")
    tmp_m.write_text(json.dumps(updated_manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_m, mpath)

    return {
        "mode": "delta",
        "deleted_files": len(del_set),
        "updated_files": len(upd_paths),
        "new_chunks": len(assigned_chunks),
        "tombstoned_chunks": len(old_ids),
        "delta_rows": new_delta_rows,
        "tombstone_count": tomb_total,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "manifest": updated_manifest,
    }


def _fts_tokens(query: str) -> list[str]:
    seen: list[str] = []
    for raw in _FTS_TOKEN_RE.findall(query.lower()):
        if raw not in seen:
            seen.append(raw)
    filtered = [t for t in seen if t not in _FTS_STOPWORDS]
    chosen = filtered if filtered else seen
    return chosen[:10]


class SqliteMetaStore:
    """Thread-safe read-only on-disk chunk metadata, file_state & FTS5 BM25 store (`0 MB` Python dict overhead)."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._lock = threading.Lock()
        # Use normal connection + PRAGMA query_only=ON so concurrent WAL writers work cleanly on macOS
        self._con = sqlite3.connect(str(db_path), timeout=10.0, check_same_thread=False)
        self._con.execute("PRAGMA query_only = ON")
        self._con.execute("PRAGMA mmap_size = 268435456")
        self._con.execute("PRAGMA cache_size = -65536")
        self._con.execute("PRAGMA temp_store = MEMORY")

    def get_tombstones(self) -> set[int]:
        with self._lock:
            try:
                rows = self._con.execute("SELECT id FROM tombstones").fetchall()
                return {int(r[0]) for r in rows}
            except sqlite3.Error:
                return set()

    def get_file_state_for_paths(self, rel_paths: Sequence[str]) -> dict[str, dict[str, Any]]:
        if not rel_paths:
            return {}
        unique = list(dict.fromkeys(str(p) for p in rel_paths))
        out: dict[str, dict[str, Any]] = {}
        with self._lock:
            try:
                for s in range(0, len(unique), 500):
                    batch = unique[s : s + 500]
                    ph = ",".join("?" for _ in batch)
                    for path, mtime_ns, size, cids in self._con.execute(
                        f"SELECT path, mtime_ns, size, chunk_ids FROM file_state WHERE path IN ({ph})",
                        batch,
                    ):
                        out[str(path)] = {
                            "mtime_ns": int(mtime_ns),
                            "size": int(size),
                            "chunk_ids": json.loads(cids) if cids else [],
                        }
            except sqlite3.Error:
                return {}
        return out

    def get_file_state_under_prefix(self, dir_prefix: str) -> list[str]:
        """Return all tracked relative paths strictly inside `dir_prefix` via O(log N + k) PK range scan."""
        clean = dir_prefix.strip("/")
        if not clean:
            return []
        lo = clean + "/"
        # ASCII '/' is 47, '0' is 48 -> exact half-open B-tree range [clean/, clean0)
        hi = clean + "0"
        with self._lock:
            try:
                rows = self._con.execute(
                    "SELECT path FROM file_state WHERE path >= ? AND path < ?",
                    (lo, hi),
                ).fetchall()
                return [str(r[0]) for r in rows]
            except sqlite3.Error:
                return []

    def get_all_file_state(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        with self._lock:
            try:
                for path, mtime_ns, size, cids in self._con.execute(
                    "SELECT path, mtime_ns, size, chunk_ids FROM file_state"
                ):
                    out[str(path)] = {
                        "mtime_ns": int(mtime_ns),
                        "size": int(size),
                        "chunk_ids": json.loads(cids) if cids else [],
                    }
            except sqlite3.Error:
                return {}
        return out

    def get_log_tail_state_for_paths(self, rel_paths: Sequence[str]) -> dict[str, dict[str, Any]]:
        if not rel_paths:
            return {}
        unique = list(dict.fromkeys(str(p) for p in rel_paths))
        out: dict[str, dict[str, Any]] = {}
        with self._lock:
            try:
                for s in range(0, len(unique), 500):
                    batch = unique[s : s + 500]
                    ph = ",".join("?" for _ in batch)
                    for path, inode, byte_offset, line_count, head_sha256 in self._con.execute(
                        f"SELECT path, inode, byte_offset, line_count, head_sha256 FROM log_tail_state WHERE path IN ({ph})",
                        batch,
                    ):
                        out[str(path)] = {
                            "inode": int(inode),
                            "byte_offset": int(byte_offset),
                            "line_count": int(line_count),
                            "head_sha256": str(head_sha256),
                        }
            except sqlite3.Error:
                return {}
        return out

    def get_all_log_tail_state(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        with self._lock:
            try:
                for path, inode, byte_offset, line_count, head_sha256 in self._con.execute(
                    "SELECT path, inode, byte_offset, line_count, head_sha256 FROM log_tail_state"
                ):
                    out[str(path)] = {
                        "inode": int(inode),
                        "byte_offset": int(byte_offset),
                        "line_count": int(line_count),
                        "head_sha256": str(head_sha256),
                    }
            except sqlite3.Error:
                return {}
        return out

    def get_many(self, ids: Sequence[int]) -> dict[int, dict[str, Any]]:
        if not ids:
            return {}
        unique_ids = list(dict.fromkeys(int(i) for i in ids))
        placeholders = ",".join("?" for _ in unique_ids)
        sql = (
            "SELECT id, namespace, path, start_line, end_line, symbols, preview, width, height, format, size "
            f"FROM chunks WHERE id IN ({placeholders})"
        )
        with self._lock:
            rows = self._con.execute(sql, unique_ids).fetchall()
        out: dict[int, dict[str, Any]] = {}
        for cid, ns, path, s_ln, e_ln, syms_json, preview, width, height, fmt, size in rows:
            try:
                syms = json.loads(syms_json) if syms_json else []
            except ValueError:
                syms = []
            rec: dict[str, Any] = {
                "id": int(cid),
                "namespace": str(ns),
                "path": str(path),
                "start_line": int(s_ln),
                "end_line": int(e_ln),
                "symbols": syms,
                "preview": str(preview),
            }
            if width is not None:
                rec["width"] = int(width)
            if height is not None:
                rec["height"] = int(height)
            if fmt is not None:
                rec["format"] = str(fmt)
            if size is not None:
                rec["size"] = int(size)
            out[int(cid)] = rec
        return out

    def _run_fts(self, match_expr: str, *, limit: int, namespace: str) -> list[tuple[int, float]]:
        if namespace == "all":
            sql = (
                "SELECT f.rowid, bm25(chunks_fts, 2.0, 1.5, 1.0) AS sc "
                "FROM chunks_fts f JOIN chunks c ON c.id = f.rowid "
                "WHERE chunks_fts MATCH ? ORDER BY sc ASC LIMIT ?"
            )
            params: tuple[Any, ...] = (match_expr, limit)
        else:
            sql = (
                "SELECT f.rowid, bm25(chunks_fts, 2.0, 1.5, 1.0) AS sc "
                "FROM chunks_fts f JOIN chunks c ON c.id = f.rowid "
                "WHERE chunks_fts MATCH ? AND c.namespace = ? ORDER BY sc ASC LIMIT ?"
            )
            params = (match_expr, namespace, limit)
        with self._lock:
            rows = self._con.execute(sql, params).fetchall()
        return [(int(rid), max(0.0, -float(sc))) for rid, sc in rows]

    def search_bm25(self, query: str, *, k: int = 32, namespace: str = "all") -> list[tuple[int, float]]:
        toks = _fts_tokens(query)
        if not toks:
            return []
        quoted = [f'"{t}"' for t in toks]
        try:
            if len(quoted) == 1:
                return self._run_fts(quoted[0], limit=k, namespace=namespace)
            # Prefer high-precision AND first (fast even on 4.7M rows); supplement with OR only if sparse.
            and_expr = " AND ".join(quoted[:6])
            hits = self._run_fts(and_expr, limit=k, namespace=namespace)
            if len(hits) >= k:
                return hits
            or_expr = " OR ".join(quoted[:6])
            seen = {cid for cid, _ in hits}
            for cid, sc in self._run_fts(or_expr, limit=k, namespace=namespace):
                if cid not in seen:
                    hits.append((cid, sc * 0.5))
                    seen.add(cid)
                    if len(hits) >= k:
                        break
            return hits
        except sqlite3.Error:
            return []

    def close(self) -> None:
        with self._lock:
            try:
                self._con.close()
            except Exception:
                pass
