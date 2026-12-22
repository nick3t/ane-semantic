"""Verification suite for ane-semantic (unit, Metal parity, incremental sync, universal MCP, scheduler)."""

from __future__ import annotations

import json
import os
import plistlib
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from ane_semantic import (
    AneEmbedderClient,
    FastBM25Index,
    HybridSemanticEngine,
    MetalInt8Gallery,
    MultiSlotGallery,
    SimHashDeduplicator,
    add_root,
    build_index,
    compact_index,
    create_ui_server,
    install_launchd_schedule,
    list_roots,
    maintain_all_roots,
    metal_available,
    quantize_matrix_centered,
    remove_root,
    scan_directory,
    schedule_status,
    sync_index_incremental,
    uninstall_launchd_schedule,
)


def test_metal_vs_cpu_int8_gallery_parity() -> None:
    rng = np.random.default_rng(7)
    mat = rng.standard_normal((512, 256), dtype=np.float32)
    query = rng.standard_normal((256,), dtype=np.float32)
    qi8, scales, mean256 = quantize_matrix_centered(mat)

    cpu = MetalInt8Gallery("cpu", qi8, scales, mean256, use_metal=False)
    gpu = MetalInt8Gallery("gpu", qi8, scales, mean256, use_metal=True)

    s_cpu, _ = cpu.scores_all_exact(query)
    s_gpu, _ = gpu.scores_all_exact(query)
    assert np.allclose(s_cpu, s_gpu, atol=1e-6), f"max diff={np.max(np.abs(s_cpu - s_gpu))}"

    ids_cpu, sc_cpu, _, _ = cpu.search_centered(query, k=16)
    ids_gpu, sc_gpu, _, _ = gpu.search_centered(query, k=16)
    assert ids_cpu == ids_gpu
    assert np.allclose(sc_cpu, sc_gpu, atol=1e-6)


def test_gallery_live_append_and_tombstone() -> None:
    rng = np.random.default_rng(19)
    mat = rng.standard_normal((64, 256), dtype=np.float32)
    gallery = MetalInt8Gallery.from_float32(mat, name="code", use_metal=metal_available())

    needle = rng.standard_normal((256,), dtype=np.float32)
    us = gallery.append_centered(needle, global_id=999)
    assert us >= 0.0
    ids, _, _, _ = gallery.search_centered(needle, k=5)
    assert ids[0] == 999

    removed = gallery.tombstone([999])
    assert removed == 1
    ids_after, _, _, _ = gallery.search_centered(needle, k=5)
    assert 999 not in ids_after


def test_multislot_gallery_dynamic_namespaces() -> None:
    rng = np.random.default_rng(23)
    mg = MultiSlotGallery(namespaces=("code", "doc"), use_metal=False)
    v = rng.standard_normal((256,), dtype=np.float32)
    mg.append("notes", v, global_id=42)
    res = mg.search("notes", v, k=3)
    assert res["ids"] == [42]
    assert mg.stats()["counts"]["notes"] == 1


def test_bm25_and_simhash_dedupe() -> None:
    idx = FastBM25Index()
    idx.add(1, "Apple Silicon Metal char4 SIMD exact cosine kernel")
    idx.add(2, "PostgreSQL vacuum tuning and index maintenance")
    idx.add(3, "Core ML Neural Engine static tensor compilation")

    hits = idx.search("Metal SIMD cosine", k=3)
    assert hits and hits[0][0] == 1

    dedupe = SimHashDeduplicator()
    d1 = dedupe.check("Apple Silicon Metal SIMD cosine kernel", doc_id=1)
    d2 = dedupe.check("Apple Silicon Metal SIMD cosine kernel", doc_id=2)
    assert d1.is_unique is True
    assert d2.is_unique is False
    assert d2.reason == "exact_duplicate"


def test_home_mode_guardrails_and_aneignore(tmp_path: Path) -> None:
    fake_home = tmp_path / "fake_home"
    (fake_home / "Library" / "Caches").mkdir(parents=True)
    (fake_home / "Movies").mkdir()
    (fake_home / ".ssh").mkdir()
    (fake_home / ".aws").mkdir()
    (fake_home / "Documents").mkdir()
    (fake_home / "archive").mkdir()

    (fake_home / "Library" / "Caches" / "junk.txt").write_text("should skip macOS Library cache contents" * 3)
    (fake_home / "Movies" / "notes.md").write_text("# Movie script that should be skipped in home mode")
    (fake_home / ".ssh" / "id_ed25519").write_text("-----BEGIN OPENSSH PRIVATE KEY-----\nsecretkeydata")
    (fake_home / ".aws" / "credentials").write_text("[default]\naws_secret_access_key = supersecretvalue")
    (fake_home / ".aneignore").write_text("archive/\n*.draft.md\n")
    (fake_home / "archive" / "old.md").write_text("# Archived note ignored via .aneignore rules cleanly")
    (fake_home / "Documents" / "scratch.draft.md").write_text("# Draft note ignored via glob pattern in aneignore")
    (fake_home / "Documents" / "real_note.md").write_text(
        "# Architecture Notes\n\nLocal semantic search across documents without cloud APIs.\n"
    )

    chunks = scan_directory(fake_home, is_home=True)
    paths = [c["path"] for c in chunks]
    assert paths == ["Documents/real_note.md"]


def test_incremental_mtime_sync_and_zero_reembed_compaction(tmp_path: Path) -> None:
    src = tmp_path / "proj"
    src.mkdir()
    f1 = src / "alpha.py"
    f2 = src / "beta.py"
    f1.write_text("def compute_alpha(x):\n    '''First alpha helper function for vector math.'''\n    return x * 2\n")
    f2.write_text("def compute_beta(y):\n    '''Second beta helper function for sparse search.'''\n    return y + 1\n")

    idx = tmp_path / "idx"
    first = sync_index_incremental(src, idx, backend="mock")
    assert first["mode"] == "full_build"
    assert first["manifest"]["active_chunks"] == 2

    # Unchanged files -> fast noop
    noop = sync_index_incremental(src, idx, backend="mock")
    assert noop["mode"] == "noop"
    assert noop["unchanged_files"] == 2

    # Modify alpha, delete beta, add gamma
    time.sleep(0.02)
    f1.write_text(
        "def compute_alpha(x):\n    '''Updated alpha helper with SIMD char4 acceleration.'''\n    return x * 4\n"
    )
    f2.unlink()
    (src / "gamma.md").write_text("# Gamma Design\n\nNotes on incremental index updates and tombstones.\n")

    inc = sync_index_incremental(src, idx, backend="mock")
    assert inc["mode"] == "incremental"
    assert inc["added_files"] == 1
    assert inc["modified_files"] == 1
    assert inc["deleted_files"] == 1
    assert inc["tombstoned_chunks"] == 2
    assert inc["manifest"]["active_chunks"] == 2

    # Compaction vacuums tombstones cleanly without re-embedding
    comp = compact_index(idx)
    assert comp["compacted"] is True
    assert comp["removed_tombstones"] == 2
    assert comp["active_chunks"] == 2
    assert comp["manifest"]["tombstoned_ids"] == []
    assert comp["manifest"]["encode_s"] == 0.0

    with HybridSemanticEngine(idx, backend="mock", use_metal=metal_available()) as engine:
        res = engine.search("SIMD char4 acceleration", k=3)
        assert res["results"] and res["results"][0]["path"] == "alpha.py"


def test_isolated_worker_and_hybrid_search_e2e(tmp_path: Path) -> None:
    src = tmp_path / "sample_repo"
    src.mkdir()
    (src / "metal_kernel.py").write_text(
        "def launch_metal_cosine_kernel(gallery, query):\n"
        "    '''Run 8-lane SIMD char4 INT8 exact cosine dot product on Apple Silicon.'''\n"
        "    return gallery @ query\n",
        encoding="utf-8",
    )
    (src / "README.md").write_text(
        "# Weather Station Notes\n\nBarometric pressure readings collected every hour on a Raspberry Pi.\n",
        encoding="utf-8",
    )

    idx_dir = tmp_path / "idx"
    manifest = build_index(src, idx_dir, backend="mock")
    assert manifest["total_chunks"] == 2
    assert manifest["counts"] == {"code": 1, "doc": 1, "image": 0}

    with HybridSemanticEngine(idx_dir, backend="mock", use_metal=metal_available()) as engine:
        res = engine.search("SIMD char4 INT8 cosine kernel", k=2)
        assert res["results"]
        assert res["results"][0]["path"] == "metal_kernel.py"


def test_isolated_worker_status_mock() -> None:
    with AneEmbedderClient(backend="mock") as client:
        st = client.status()
        assert st["ready"] is True
        assert st["metal_gpu_touched"] is False
        vecs, meta = client.encode(["hello apple silicon", "vector search"], dim=256)
        assert vecs.shape == (2, 256)
        assert meta["dim"] == 256


def test_universal_zero_flag_multi_root_mcp_e2e(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "cfg"
    cache_dir = tmp_path / "cache"
    repo_a = tmp_path / "app_code"
    repo_b = tmp_path / "notes_vault"
    repo_a.mkdir()
    repo_b.mkdir()
    (repo_a / "vector_ops.py").write_text(
        "def exact_int8_cosine(matrix, query):\n"
        "    '''Compute 8-lane Metal SIMD char4 cosine similarity.'''\n"
        "    return matrix @ query\n",
        encoding="utf-8",
    )
    (repo_a / ".env").write_text("API_SECRET=should_never_be_read\n", encoding="utf-8")
    (repo_b / "espresso.md").write_text(
        "# Morning Espresso Calibration\n\nGrind 18g medium-fine beans for a 36g yield in 28 seconds.\n",
        encoding="utf-8",
    )

    src_root = str(Path(__file__).resolve().parents[1] / "src")
    env = {
        **os.environ,
        "PYTHONPATH": src_root,
        "ANE_SEMANTIC_CONFIG_DIR": str(cfg_dir),
        "ANE_SEMANTIC_CACHE_DIR": str(cache_dir),
    }
    # Zero --repo flag! Universal mode discovers roots dynamically via semantic_roots / roots.json.
    proc = subprocess.Popen(
        [sys.executable, "-u", "-m", "ane_semantic.cli", "mcp", "--backend", "mock"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    assert proc.stdin is not None and proc.stdout is not None

    def rpc(req: dict) -> dict:
        proc.stdin.write(json.dumps(req) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        assert line, f"MCP server closed early: {proc.stderr.read() if proc.stderr else ''}"
        return json.loads(line)

    try:
        init = rpc(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "pytest"}},
            }
        )
        assert init["result"]["serverInfo"]["name"] == "ane-semantic"

        proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
        proc.stdin.flush()

        tools = rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        assert [t["name"] for t in tools["result"]["tools"]] == [
            "semantic_packet",
            "semantic_context",
            "semantic_search",
            "semantic_grep",
            "semantic_read",
            "semantic_symbols",
            "semantic_sync",
            "semantic_roots",
            "semantic_health",
        ]

        # Register both workspaces dynamically via MCP tool
        add_a = rpc(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "semantic_roots", "arguments": {"action": "add", "path": str(repo_a), "name": "code"}},
            }
        )
        assert add_a["result"]["isError"] is False
        add_b = rpc(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "semantic_roots", "arguments": {"action": "add", "path": str(repo_b), "name": "notes"}},
            }
        )
        assert add_b["result"]["isError"] is False

        # Cross-workspace universal search (scope='all', single encode)
        s_code = json.loads(
            rpc(
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "tools/call",
                    "params": {"name": "semantic_search", "arguments": {"query": "Metal SIMD char4 cosine", "k": 3}},
                }
            )["result"]["content"][0]["text"]
        )
        assert sorted(s_code["roots_searched"]) == ["code", "notes"]
        assert s_code["results"][0]["root"] == "code"
        assert s_code["results"][0]["path"] == "vector_ops.py"

        s_notes = json.loads(
            rpc(
                {
                    "jsonrpc": "2.0",
                    "id": 6,
                    "method": "tools/call",
                    "params": {"name": "semantic_search", "arguments": {"query": "espresso grind 18g yield", "k": 3}},
                }
            )["result"]["content"][0]["text"]
        )
        assert s_notes["results"][0]["root"] == "notes"
        assert s_notes["results"][0]["path"] == "espresso.md"

        # Scoped grep + root-qualified read
        grep = json.loads(
            rpc(
                {
                    "jsonrpc": "2.0",
                    "id": 7,
                    "method": "tools/call",
                    "params": {"name": "semantic_grep", "arguments": {"pattern": "exact_int8_cosine", "scope": "code"}},
                }
            )["result"]["content"][0]["text"]
        )
        assert grep["count"] == 1 and grep["matches"][0]["root"] == "code"

        read_ok = rpc(
            {
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {"name": "semantic_read", "arguments": {"path": "notes/espresso.md", "start_line": 1, "end_line": 3}},
            }
        )
        assert read_ok["result"]["isError"] is False
        assert "18g" in json.loads(read_ok["result"]["content"][0]["text"])["content"]

        # Security checks: traversal and .env blocked
        read_escape = rpc(
            {
                "jsonrpc": "2.0",
                "id": 9,
                "method": "tools/call",
                "params": {"name": "semantic_read", "arguments": {"root": "code", "path": "../outside.txt"}},
            }
        )
        assert read_escape["result"]["isError"] is True
        read_secret = rpc(
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {"name": "semantic_read", "arguments": {"root": "code", "path": ".env"}},
            }
        )
        assert read_secret["result"]["isError"] is True

        # Incremental sync + compact + health
        sync_res = json.loads(
            rpc(
                {
                    "jsonrpc": "2.0",
                    "id": 11,
                    "method": "tools/call",
                    "params": {"name": "semantic_sync", "arguments": {"scope": "all", "compact": True}},
                }
            )["result"]["content"][0]["text"]
        )
        assert sync_res["synced"] is True
        assert sorted(sync_res["roots"].keys()) == ["code", "notes"]

        health = json.loads(
            rpc({"jsonrpc": "2.0", "id": 12, "method": "tools/call", "params": {"name": "semantic_health", "arguments": {}}})[
                "result"
            ]["content"][0]["text"]
        )
        assert health["mode"] == "universal"
        assert health["worker_status"]["metal_gpu_touched"] is False
        assert len(health["roots"]) == 2
    finally:
        proc.stdin.close()
        proc.wait(timeout=10)
        assert proc.returncode == 0


def test_overnight_maintenance_and_launchd_schedule(tmp_path: Path, monkeypatch) -> None:
    cfg_dir = tmp_path / "cfg"
    cache_dir = tmp_path / "cache"
    plist_dir = tmp_path / "LaunchAgents"
    repo = tmp_path / "docs_repo"
    repo.mkdir()
    (repo / "guide.md").write_text("# Nightly Index\n\nAutomatic background compaction keeps mean vectors fresh.\n")

    monkeypatch.setenv("ANE_SEMANTIC_CONFIG_DIR", str(cfg_dir))
    monkeypatch.setenv("ANE_SEMANTIC_CACHE_DIR", str(cache_dir))

    entry = add_root(repo, name="docs")
    assert len(list_roots()) == 1 and entry.name == "docs"

    rep = maintain_all_roots(backend="mock", ac_only=False, force_compact=True)
    assert rep["skipped"] is False
    assert rep["roots_processed"] == 1
    assert rep["roots"]["docs"]["active_chunks"] == 1
    assert rep["roots"]["docs"]["compaction"]["compacted"] is True

    sched = install_launchd_schedule(hour=3, minute=15, backend="coreml_ane", plist_dir=plist_dir, load_agent=False)
    assert sched["installed"] is True
    plist_path = Path(sched["plist_path"])
    assert plist_path.is_file()
    parsed = plistlib.loads(plist_path.read_bytes())
    assert parsed["LowPriorityIO"] is True
    assert parsed["Nice"] == 15
    assert parsed["StartCalendarInterval"] == {"Hour": 3, "Minute": 15}

    st = schedule_status(plist_dir=plist_dir)
    assert st["installed"] is True
    assert st["schedule"] == "03:15 daily"
    assert st["last_report"]["roots_processed"] == 1

    un = uninstall_launchd_schedule(plist_dir=plist_dir, unload_agent=False)
    assert un["uninstalled"] is True
    assert not plist_path.exists()
    assert remove_root("docs") is True


def test_ui_server_security_and_control_plane_apis(tmp_path: Path, monkeypatch) -> None:
    import http.client
    import threading

    cfg_dir = tmp_path / "cfg"
    cache_dir = tmp_path / "cache"
    plist_dir = tmp_path / "LaunchAgents"
    repo = tmp_path / "ui_demo"
    repo.mkdir()
    (repo / "kernel.py").write_text(
        "def simd_char4_dot(a, b):\n"
        "    '''Apple Silicon Metal char4 exact cosine dot product.'''\n"
        "    return a @ b\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("ANE_SEMANTIC_CONFIG_DIR", str(cfg_dir))
    monkeypatch.setenv("ANE_SEMANTIC_CACHE_DIR", str(cache_dir))
    add_root(repo, name="ui_demo")

    server, mcp, token = create_ui_server(
        host="127.0.0.1",
        port=0,
        backend="mock",
        use_metal=False,
        plist_dir=plist_dir,
        load_launchd_agent=False,
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def req(method: str, path: str, body: dict | None = None, headers: dict[str, str] | None = None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        hdrs = dict(headers or {})
        raw = None
        if body is not None:
            raw = json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=raw, headers=hdrs)
        resp = conn.getresponse()
        data = resp.read().decode("utf-8")
        conn.close()
        return resp.status, data

    try:
        # 1) HTML includes injected per-launch token
        st, html = req("GET", "/")
        assert st == 200 and token in html and "ane-semantic" in html

        # 2) Security: missing token, bad Host (DNS rebinding), and cross-origin POST all blocked with 403
        assert req("GET", "/api/health")[0] == 403
        assert req("GET", "/", headers={"Host": "rebind.evil.example:8780"})[0] == 403
        assert (
            req(
                "POST",
                "/api/search",
                {"query": "metal"},
                headers={"X-ANE-Token": token, "Origin": "https://evil.example"},
            )[0]
            == 403
        )

        # 3) Authenticated health + search + grep + read + tuning + schedule
        auth = {"X-ANE-Token": token}
        st, h_raw = req("GET", "/api/health", headers=auth)
        assert st == 200
        health = json.loads(h_raw)["data"]
        assert health["worker_status"] is None  # unknown before first query!

        st, s_raw = req("POST", "/api/search", {"query": "Metal char4 cosine"}, headers=auth)
        assert st == 200
        s_data = json.loads(s_raw)["data"]
        assert s_data["results"][0]["path"] == "kernel.py"

        st, g_raw = req("POST", "/api/grep", {"pattern": "simd_char4_dot"}, headers=auth)
        assert st == 200
        g_data = json.loads(g_raw)["data"]
        assert g_data["count"] == 1 and g_data["elapsed_ms"] >= 0.0

        st, r_raw = req("POST", "/api/read", {"root": "ui_demo", "path": "kernel.py", "start_line": 1, "end_line": 3}, headers=auth)
        assert st == 200 and "simd_char4_dot" in json.loads(r_raw)["data"]["content"]

        st, t_raw = req("POST", "/api/tuning", {"compact_threshold_pct": 20, "max_loaded_roots": 12}, headers=auth)
        assert st == 200 and json.loads(t_raw)["data"]["compact_threshold_pct"] == 20

        st, sc_raw = req("POST", "/api/schedule", {"action": "install", "hour": 4, "minute": 30}, headers=auth)
        assert st == 200 and json.loads(sc_raw)["data"]["schedule"] == "04:30 daily"

        # 4) Adding a new root via /api/roots/add auto-queues non-blocking background indexing
        extra_repo = tmp_path / "extra_auto_idx"
        extra_repo.mkdir()
        (extra_repo / "app.py").write_text("def auto_indexed_fn():\n    return 'ready'\n", encoding="utf-8")
        st, add_raw = req("POST", "/api/roots/add", {"path": str(extra_repo), "name": "extra"}, headers=auth)
        assert st == 200
        add_data = json.loads(add_raw)["data"]
        assert add_data["indexing_queued"] is True
        deadline = time.time() + 10.0
        indexed_ok = False
        while time.time() < deadline:
            st_h, h2_raw = req("GET", "/api/health", headers=auth)
            assert st_h == 200
            h2 = json.loads(h2_raw)["data"]
            extra_row = next((r for r in h2["roots"] if r["name"] == "extra"), None)
            if extra_row and extra_row.get("manifest") and extra_row["manifest"].get("active_chunks", 0) >= 1:
                indexed_ok = True
                break
            time.sleep(0.05)
        assert indexed_ok is True

        # 5) Live search skips roots explicitly marked unbuilt/indexing instead of blocking synchronously
        from ane_semantic.engine import default_index_dir

        cold_repo = tmp_path / "cold_unbuilt"
        cold_repo.mkdir()
        (cold_repo / "slow.py").write_text("def unbuilt_marker():\n    return 1\n", encoding="utf-8")
        add_root(cold_repo, name="cold_unbuilt")
        sr = mcp.tool_search({"query": "Metal char4 cosine", "scope": "all", "skip_unbuilt_roots": ["cold_unbuilt"]})
        assert "cold_unbuilt" in sr.get("skipped_indexing_roots", [])
        assert "ui_demo" in sr["roots_searched"]
        assert not (default_index_dir(cold_repo) / "manifest.json").is_file()
    finally:
        server.shutdown()
        server.server_close()
        mcp.close()


def test_multimodal_images_and_compute_policies(tmp_path: Path, monkeypatch) -> None:
    import http.client
    import threading
    from urllib.parse import urlencode

    Image = pytest.importorskip("PIL.Image")

    cfg_dir = tmp_path / "cfg"
    cache_dir = tmp_path / "cache"
    repo = tmp_path / "mm_demo"
    repo.mkdir()
    (repo / "notes.md").write_text("# Multimodal Search\n\nShared 768D vector space for code, docs, and images.\n")
    (repo / "helper.py").write_text("def alpha():\n    return 42\n")

    # Create one indexable 128x128 PNG (>2 KiB) and one tiny 32x32 icon (must be skipped)
    big_img = repo / "architecture_diagram.png"
    rng = np.random.default_rng(7)
    pixels = rng.integers(0, 255, size=(128, 128, 3), dtype=np.uint8)
    Image.fromarray(pixels, mode="RGB").save(big_img, format="PNG")
    assert big_img.stat().st_size >= 2048

    tiny_icon = repo / "favicon_tiny.png"
    Image.new("RGB", (32, 32), color=(10, 20, 30)).save(tiny_icon, format="PNG")

    monkeypatch.setenv("ANE_SEMANTIC_CONFIG_DIR", str(cfg_dir))
    monkeypatch.setenv("ANE_SEMANTIC_CACHE_DIR", str(cache_dir))
    add_root(repo, name="mm")

    server, mcp, token = create_ui_server(
        host="127.0.0.1",
        port=0,
        backend="mock",
        use_metal=False,
        load_launchd_agent=False,
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def req_raw(method: str, path: str, body: dict | None = None, headers: dict[str, str] | None = None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        hdrs = dict(headers or {})
        raw = None
        if body is not None:
            raw = json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=raw, headers=hdrs)
        resp = conn.getresponse()
        data = resp.read()
        ct = resp.getheader("Content-Type", "")
        conn.close()
        return resp.status, ct, data

    try:
        auth = {"X-ANE-Token": token}
        # Image-filtered search indexes big_img (skips tiny_icon) and returns dimensions + format
        st, _, raw = req_raw("POST", "/api/search", {"query": "architecture diagram", "namespace": "image", "k": 5}, headers=auth)
        assert st == 200
        hits = json.loads(raw.decode())["data"]["results"]
        assert len(hits) == 1
        assert hits[0]["namespace"] == "image"
        assert hits[0]["path"] == "architecture_diagram.png"
        assert hits[0]["width"] == 128 and hits[0]["height"] == 128 and hits[0]["format"] == "PNG"

        # /api/image requires valid token, rejects non-image extensions, rejects traversal, serves valid PNG
        q_ok = urlencode({"root": "mm", "path": "architecture_diagram.png", "token": token})
        st, ct, img_bytes = req_raw("GET", f"/api/image?{q_ok}")
        assert st == 200 and ct == "image/png" and img_bytes.startswith(b"\x89PNG")

        q_notok = urlencode({"root": "mm", "path": "architecture_diagram.png"})
        assert req_raw("GET", f"/api/image?{q_notok}")[0] == 403

        q_py = urlencode({"root": "mm", "path": "helper.py", "token": token})
        assert req_raw("GET", f"/api/image?{q_py}")[0] == 403

        q_esc = urlencode({"root": "mm", "path": "../outside.png", "token": token})
        assert req_raw("GET", f"/api/image?{q_esc}")[0] == 403

        # Live compute policy switching (polite ane_first -> elastic balanced -> zero-GPU ane_strict)
        for pol, cap in [("balanced", 512), ("ane_strict", 128), ("ane_first", 256)]:
            st, _, t_raw = req_raw(
                "POST",
                "/api/tuning",
                {"compute_policy": pol, "gpu_cache_limit_mb": cap},
                headers=auth,
            )
            assert st == 200
            tdata = json.loads(t_raw.decode())["data"]
            assert tdata["compute_policy"] == pol and tdata["gpu_cache_limit_mb"] == cap

            st, _, h_raw = req_raw("GET", "/api/health", headers=auth)
            hdata = json.loads(h_raw.decode())["data"]
            assert hdata["compute_policy"] == pol
            assert hdata["gpu_cache_limit_mb"] == cap
            assert hdata["roots"][0]["manifest"]["counts"]["image"] == 1
    finally:
        server.shutdown()
        server.server_close()
        mcp.close()


def test_v031_implementation_first_ranking_prewarm_and_mcp_image_read(tmp_path: Path, monkeypatch) -> None:
    import base64
    import time

    Image = pytest.importorskip("PIL.Image")

    from ane_semantic.mcp_server import SemanticMCPServer

    cfg_dir = tmp_path / "cfg"
    cache_dir = tmp_path / "cache"
    repo = tmp_path / "rank_demo"
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)

    # Identical relevant text in both implementation and test file -> implementation MUST win!
    shared_text = (
        "def enforce_gpu_cache_eviction_policy(limit_mb):\n"
        "    '''Polite GPU cache limit eviction compute policy for Apple Silicon.'''\n"
        "    return limit_mb\n"
    )
    (repo / "src" / "policy.py").write_text(shared_text, encoding="utf-8")
    (repo / "tests" / "test_policy.py").write_text(shared_text, encoding="utf-8")

    img_path = repo / "m4_memory_diagram.png"
    rng = np.random.default_rng(11)
    Image.fromarray(rng.integers(0, 255, size=(120, 160, 3), dtype=np.uint8), mode="RGB").save(img_path, format="PNG")

    monkeypatch.setenv("ANE_SEMANTIC_CONFIG_DIR", str(cfg_dir))
    monkeypatch.setenv("ANE_SEMANTIC_CACHE_DIR", str(cache_dir))
    add_root(repo, name="rank_demo")

    srv = SemanticMCPServer(backend="mock", use_metal=False)
    try:
        # 1) Implementation-first ranking (non-test query ranks src/policy.py above tests/test_policy.py)
        res = srv.tool_search({"query": "polite GPU cache limit eviction compute policy", "namespace": "code", "k": 4})
        paths = [r["path"] for r in res["results"]]
        assert paths[0] == "src/policy.py"
        assert "worker_boot_ms" in res["timings_ms"] and "index_load_ms" in res["timings_ms"]

        # 2) exclude_tests=True removes test files completely
        no_tests = srv.tool_search(
            {"query": "polite GPU cache limit eviction compute policy", "namespace": "code", "k": 4, "exclude_tests": True}
        )
        assert all(not r["path"].startswith("tests/") for r in no_tests["results"])

        # 3) Native MCP inline image block in semantic_read (including <root>/ prefix in single-root mode!)
        reply = srv.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 42,
                "method": "tools/call",
                "params": {"name": "semantic_read", "arguments": {"path": "rank_demo/m4_memory_diagram.png"}},
            }
        )
        assert reply is not None and reply["result"]["isError"] is False
        blocks = reply["result"]["content"]
        assert len(blocks) == 2
        assert blocks[0]["type"] == "text"
        meta = json.loads(blocks[0]["text"])
        assert meta["kind"] == "image" and meta["width"] == 160 and meta["height"] == 120
        assert meta["format"] == "PNG" and meta["preview_mime_type"] == "image/png"
        assert blocks[1]["type"] == "image" and blocks[1]["mimeType"] == "image/png"
        decoded = base64.b64decode(blocks[1]["data"])
        assert decoded.startswith(b"\x89PNG")  # lossless PNG preview preserved!

        # 4) Background prewarm reaches ready cleanly without blocking
        srv.start_background_prewarm()
        deadline = time.time() + 10.0
        while time.time() < deadline and srv.tool_health({})["prewarm_state"] != "ready":
            time.sleep(0.05)
        assert srv.tool_health({})["prewarm_state"] == "ready"
    finally:
        srv.close()


def test_v040_noop_sync_symbol_chunking_symbols_tool_and_shared_daemon(tmp_path: Path, monkeypatch) -> None:
    import http.client
    import threading
    from urllib.parse import urlencode

    Image = pytest.importorskip("PIL.Image")

    from ane_semantic.ane_worker import daemon_status, stop_daemon
    from ane_semantic.mcp_server import SemanticMCPServer

    # A short relative cache keeps the Unix socket and lock inside the test directory.
    monkeypatch.chdir(tmp_path)
    cfg_dir = tmp_path / "cfg"
    cache_dir = Path("cache")
    repo = tmp_path / "v040_demo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "__init__.py").write_text("# tiny\n", encoding="utf-8")  # 0-chunk file!
    tiny_png = repo / "src" / "tiny_icon.png"
    rng = np.random.default_rng(5)
    Image.fromarray(rng.integers(0, 255, size=(32, 32, 3), dtype=np.uint8), mode="RGB").save(tiny_png, format="PNG")

    (repo / "src" / "budget.py").write_text(
        "class MemoryPlanner:\n"
        "    def __init__(self, total_gb: int) -> None:\n"
        "        self.total_gb = total_gb\n\n"
        "    def compute_budget(self, vectors: int) -> float:\n"
        "        '''Calculate INT8 memory footprint in MiB.'''\n"
        "        return (vectors * 260) / (1024 * 1024)\n\n"
        "def run_check() -> float:\n"
        "    planner = MemoryPlanner(16)\n"
        "    return planner.compute_budget(100_000)\n",
        encoding="utf-8",
    )
    valid_png = repo / "diagram.png"
    Image.fromarray(rng.integers(0, 255, size=(100, 120, 3), dtype=np.uint8), mode="RGB").save(valid_png, format="PNG")

    monkeypatch.setenv("ANE_SEMANTIC_CONFIG_DIR", str(cfg_dir))
    monkeypatch.setenv("ANE_SEMANTIC_CACHE_DIR", str(cache_dir))

    # 1) Zero-chunk files MUST hit mode='noop' on consecutive syncs AND after compaction!
    idx_dir = tmp_path / "idx"
    build_index(repo, idx_dir, backend="mock")
    s1 = sync_index_incremental(repo, idx_dir, backend="mock")
    assert s1["mode"] == "noop" and s1["added_files"] == 0 and s1["new_chunks"] == 0
    compact_index(idx_dir)
    s2 = sync_index_incremental(repo, idx_dir, backend="mock")
    assert s2["mode"] == "noop" and s2["added_files"] == 0

    # 2) Symbol-aware chunking + semantic_symbols (definitions + references + file outline)
    add_root(repo, name="v040_demo")
    srv = SemanticMCPServer(backend="mock", use_metal=False)
    try:
        sym_lookup = srv.tool_symbols({"name": "compute_budget", "include_references": True})
        assert sym_lookup["definition_count"] == 1
        assert sym_lookup["definitions"][0]["name"] == "MemoryPlanner.compute_budget"
        assert sym_lookup["definitions"][0]["kind"] == "method"
        assert sym_lookup["reference_count"] >= 1
        assert any("run_check" in r["text"] or "compute_budget" in r["text"] for r in sym_lookup["references"])

        outline = srv.tool_symbols({"path": "v040_demo/src/budget.py"})
        assert outline["mode"] == "outline"
        names = [s["name"] for s in outline["symbols"]]
        assert "MemoryPlanner" in names and "MemoryPlanner.compute_budget" in names and "run_check" in names
    finally:
        srv.close()

    # 3) Shared Unix-socket daemon reused across 2 separate clients (same worker_pid)
    try:
        with (
            AneEmbedderClient(backend="mock", shared=True, idle_timeout_s=60.0) as c1,
            AneEmbedderClient(backend="mock", shared=True, idle_timeout_s=60.0) as c2,
        ):
            st1 = c1.status()
            st2 = c2.status()
            assert st1["shared_daemon"] is True and st2["shared_daemon"] is True
            assert st1["worker_pid"] == st2["worker_pid"]
            _, m1 = c1.encode(["first shared query"], dim=256)
            _, m2 = c2.encode(["second shared query"], dim=256)
            assert m1["client_spawned_worker"] is False and m2["client_spawned_worker"] is False
            dst = daemon_status(backend="mock")
            assert dst["running"] is True and dst["requests_served"] >= 2
    finally:
        stopped = stop_daemon(backend="mock")
        assert stopped["stopped"] is True

    # 4) HttpOnly SameSite=Strict cookie authenticates /api/image without ?token= in URL!
    server, mcp, _ = create_ui_server(host="127.0.0.1", port=0, backend="mock", use_metal=False, load_launchd_agent=False)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("GET", "/")
        resp = conn.getresponse()
        resp.read()
        set_cookie = resp.getheader("Set-Cookie", "")
        assert "ane_session=" in set_cookie and "HttpOnly" in set_cookie and "SameSite=Strict" in set_cookie
        cookie_pair = set_cookie.split(";", 1)[0]

        q_img = urlencode({"root": "v040_demo", "path": "diagram.png"})
        conn.request("GET", f"/api/image?{q_img}", headers={"Cookie": cookie_pair})
        r2 = conn.getresponse()
        body2 = r2.read()
        assert r2.status == 200 and r2.getheader("Content-Type") == "image/png" and body2.startswith(b"\x89PNG")
        conn.close()
    finally:
        server.shutdown()
        server.server_close()
        mcp.close()


def test_v050_compound_semantic_context_rg_stem_and_batch_reads(tmp_path: Path, monkeypatch) -> None:
    from ane_semantic.mcp_server import SemanticMCPServer

    cfg_dir = tmp_path / "cfg"
    cache_dir = tmp_path / "cache"
    repo = tmp_path / "ctx_demo"
    (repo / "include").mkdir(parents=True)
    (repo / "src" / "metal").mkdir(parents=True)
    (repo / "docs").mkdir(parents=True)

    (repo / "include" / "api.h").write_text(
        "// Public memory API\n"
        "bool cache_memory_seq_rm(void * mem, int seq_id, int p0, int p1);\n",
        encoding="utf-8",
    )
    (repo / "src" / "context.cpp").write_text(
        "bool cache_memory_seq_rm(void * mem, int seq_id, int p0, int p1) {\n"
        "    return mem != nullptr && p1 >= p0;\n"
        "}\n"
        "void reset_slot(void * mem) {\n"
        "    cache_memory_seq_rm(mem, 0, 0, -1);\n"
        "}\n",
        encoding="utf-8",
    )
    (repo / "src" / "metal" / "metal_attn.m").write_text(
        "// Apple Metal flash attention check\n"
        "bool metal_supports_flash_attn(int head_dim) {\n"
        "    return head_dim == 64 || head_dim == 128;\n"
        "}\n",
        encoding="utf-8",
    )
    (repo / "docs" / "opencl.md").write_text(
        "# OpenCL Flash Attention\n\nOpenCL backend head dimension notes for flash attention.\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("ANE_SEMANTIC_CONFIG_DIR", str(cfg_dir))
    monkeypatch.setenv("ANE_SEMANTIC_CACHE_DIR", str(cache_dir))
    add_root(repo, name="ctx_demo")

    srv = SemanticMCPServer(backend="mock", use_metal=False)
    try:
        # 1) Batched queries + stale refactored identifier (old_kv_cache_seq_rm -> cache_memory_seq_rm) + batched read
        reply = srv.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 99,
                "method": "tools/call",
                "params": {
                    "name": "semantic_context",
                    "arguments": {
                        "scope": "ctx_demo",
                        "queries": [
                            "Find the API that replaced old_kv_cache_seq_rm and cite call sites",
                            "Where does metal check flash attention head_dim support?",
                        ],
                        "reads": [{"path": "docs/opencl.md", "start_line": 1, "end_line": 3}],
                        "budget_chars": 8000,
                    },
                },
            }
        )
        assert reply is not None and reply["result"]["isError"] is False
        text = reply["result"]["content"][0]["text"]
        assert text.startswith("# ane-semantic context [")
        assert "cache_memory_seq_rm" in text
        assert "include/api.h:" in text
        assert "src/context.cpp:" in text
        assert "caller: src/context.cpp:" in text
        assert "src/metal/metal_attn.m:" in text
        assert "docs/opencl.md:1-3" in text
    finally:
        srv.close()

    # 2) CLI `ane-semantic context` emits compact text directly with zero MCP schema overhead
    import io
    from contextlib import redirect_stdout

    from ane_semantic.cli import main as cli_main

    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = cli_main(
            [
                "context",
                "Find the API that replaced old_kv_cache_seq_rm",
                "--scope",
                "ctx_demo",
                "--read",
                "docs/opencl.md:1-2",
                "--backend",
                "mock",
                "--no-metal",
            ]
        )
    assert rc == 0
    cli_out = buf.getvalue()
    assert cli_out.startswith("# ane-semantic context [")
    assert "cache_memory_seq_rm" in cli_out
    assert "docs/opencl.md:1-2" in cli_out


def test_daemon_context_rpc_auto_scope_and_hot_reload(tmp_path: Path, monkeypatch) -> None:
    import socket as _socket

    if not hasattr(_socket, "AF_UNIX"):
        return

    from ane_semantic.ane_worker import AneEmbedderClient, _unix_rpc, daemon_socket_path, stop_daemon
    from ane_semantic.engine import default_index_dir, sync_index_incremental

    monkeypatch.chdir(tmp_path)
    cfg_dir = tmp_path / "cfg"
    cache_dir = Path("cache")
    repo_a = tmp_path / "alpha_repo"
    repo_b = tmp_path / "beta_repo"
    (repo_a / "sub").mkdir(parents=True)
    repo_b.mkdir(parents=True)
    (repo_a / "sub" / "engine.py").write_text(
        "def compute_alpha_threshold(score: float) -> bool:\n    return score > 0.25\n",
        encoding="utf-8",
    )
    (repo_b / "other.py").write_text(
        "def unrelated_beta_fn() -> int:\n    return 99\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("ANE_SEMANTIC_CONFIG_DIR", str(cfg_dir))
    monkeypatch.setenv("ANE_SEMANTIC_CACHE_DIR", str(cache_dir))
    add_root(repo_a, name="alpha")
    add_root(repo_b, name="beta")

    # Start a shared Unix-socket daemon on mock backend and call op='context' directly
    sock = daemon_socket_path(backend="mock", compute_units="CPU_AND_NE")
    with AneEmbedderClient(backend="mock", shared=True, idle_timeout_s=30.0) as client:
        st = client.status()
        assert st["ready"] is True
        assert st["supports_context"] is True
        assert st["daemon_version"] == "0.6.4"

        # 1) scope='auto' with cwd inside repo_a/sub resolves cleanly to root 'alpha'
        res1 = _unix_rpc(
            sock,
            {
                "op": "context",
                "repo_root": None,
                "use_metal": False,
                "args": {
                    "queries": ["Where is compute_alpha_threshold implemented?"],
                    "scope": "auto",
                    "cwd": str(repo_a / "sub"),
                    "budget_chars": 4000,
                },
            },
        )
        assert res1["via_daemon"] is True
        assert "scope=alpha" in res1["text"]
        assert "compute_alpha_threshold" in res1["text"]
        assert "unrelated_beta_fn" not in res1["text"]

        # 2) Warm status now reports 'alpha' cached in daemon RAM
        st2 = client.status()
        assert "alpha" in st2["cached_roots"]

        # 3) External index update triggers automatic manifest mtime hot-reload in daemon
        (repo_a / "sub" / "new_feature.py").write_text(
            "def hot_reloaded_sentinel_fn() -> str:\n    return 'fresh_from_disk'\n",
            encoding="utf-8",
        )
        sync_index_incremental(repo_a, default_index_dir(repo_a), backend="mock")
        res2 = _unix_rpc(
            sock,
            {
                "op": "context",
                "repo_root": None,
                "use_metal": False,
                "args": {
                    "queries": ["hot_reloaded_sentinel_fn fresh_from_disk"],
                    "scope": "alpha",
                    "budget_chars": 4000,
                },
            },
        )
        assert "hot_reloaded_sentinel_fn" in res2["text"]
    stop_daemon(backend="mock", compute_units="CPU_AND_NE")


def test_ast_complete_slicing_and_readonly_lexical_fallback(tmp_path: Path, monkeypatch) -> None:
    from ane_semantic.engine import default_index_dir, sync_index_incremental
    from ane_semantic.mcp_server import SemanticMCPServer

    cfg_dir = tmp_path / "cfg"
    cache_dir = tmp_path / "cache"
    repo = tmp_path / "ast_demo"
    repo.mkdir()
    # Build a 55-line Python function (> previous 28-line chop limit) with a distinctive return line at the bottom
    body_lines = [f"    step_{i} = val + {i}" for i in range(1, 50)]
    long_fn = (
        "DEFAULT_LIMIT = 42\n\n"
        "def verify_complete_policy_decision(val: int) -> int:\n"
        + "\n".join(body_lines)
        + "\n    return step_49 + DEFAULT_LIMIT  # TAIL_SENTINEL_99\n"
    )
    (repo / "policy.py").write_text(long_fn, encoding="utf-8")

    monkeypatch.setenv("ANE_SEMANTIC_CONFIG_DIR", str(cfg_dir))
    monkeypatch.setenv("ANE_SEMANTIC_CACHE_DIR", str(cache_dir))
    add_root(repo, name="ast_demo")
    sync_index_incremental(repo, default_index_dir(repo), backend="mock")

    # 1) AST-complete slicing returns the ENTIRE 55-line function unbroken (including tail line!)
    srv = SemanticMCPServer(backend="mock", use_metal=False)
    try:
        res = srv.tool_context(
            {
                "scope": "ast_demo",
                "queries": [
                    "verify_complete_policy_decision",
                    "second query to trigger multi-query mode",
                    "third query to trigger multi-query mode",
                ],
                "budget_chars": 18_000,
            }
        )
        assert "TAIL_SENTINEL_99" in res["text"]
        assert "| complete |" in res["text"]
    finally:
        srv.close()

    # 2) Strict read-only PermissionError on embedder degrades cleanly to mode=readonly-lexical (zero crash!)
    class _DeniedEmbedder:
        def encode(self, *args, **kwargs):
            raise PermissionError("AF_UNIX blocked by read-only sandbox")

        def close(self) -> None:
            pass

    srv_ro = SemanticMCPServer(backend="mock", use_metal=False, embedder=_DeniedEmbedder())
    try:
        res_ro = srv_ro.tool_context(
            {
                "scope": "ast_demo",
                "queries": ["verify_complete_policy_decision DEFAULT_LIMIT"],
                "budget_chars": 12_000,
            }
        )
        assert "mode=readonly-lexical" in res_ro["text"]
        assert "TAIL_SENTINEL_99" in res_ro["text"]
        assert "| complete |" in res_ro["text"]
    finally:
        srv_ro.close()


def test_verify_failure_ast_splicer_and_impact_blast_radius(tmp_path: Path) -> None:
    import io
    from contextlib import redirect_stdout

    from ane_semantic.cli import main as cli_main

    repo = tmp_path / "loop_demo"
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "src" / "calc.py").write_text(
        "TAX_RATE = 0.1\n\n"
        "def compute_total(subtotal: float, discount: float = 0.0) -> float:\n"
        "    if subtotal < 0:\n"
        "        raise ValueError('negative subtotal')\n"
        "    net = subtotal - discount\n"
        "    return round(net * (1.0 + TAX_RATE), 2)\n",
        encoding="utf-8",
    )
    (repo / "src" / "invoice.py").write_text(
        "from src.calc import compute_total\n\n"
        "def render_invoice(amount: float) -> str:\n"
        "    total = compute_total(amount, discount=5.0)\n"
        "    return f'TOTAL={total}'\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_calc.py").write_text(
        "from src.calc import compute_total\n\n"
        "def test_compute_total_basic():\n"
        "    assert compute_total(100.0) == 110.0\n\n"
        "def test_compute_total_fails():\n"
        "    assert compute_total(100.0, discount=10.0) == 999.0\n",
        encoding="utf-8",
    )

    # 1) `impact` maps definition + caller (`src/invoice.py`) + covering test (`tests/test_calc.py`)
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = cli_main(["impact", "compute_total", "--cwd", str(repo)])
    assert rc == 0
    imp_out = buf.getvalue()
    assert "IMPACT: compute_total" in imp_out
    assert "src/invoice.py:4:" in imp_out
    assert "tests/test_calc.py: test_compute_total_basic, test_compute_total_fails" in imp_out
    assert "pytest -q tests/test_calc.py" in imp_out

    # 2) `verify` emits 1-line PASS on exit 0
    buf_pass = io.StringIO()
    with redirect_stdout(buf_pass):
        rc_pass = cli_main(
            ["verify", "--cwd", str(repo), "--", sys.executable, "-m", "pytest", "-q", "tests/test_calc.py", "-k", "basic"]
        )
    assert rc_pass == 0
    pass_out = buf_pass.getvalue().strip()
    assert pass_out.startswith("PASS [") and "1 passed" in pass_out
    assert "\n" not in pass_out

    # 3) `verify` on failure preserves non-zero rc AND splices complete AST failing test + rerun command
    buf_fail = io.StringIO()
    with redirect_stdout(buf_fail):
        rc_fail = cli_main(["verify", "--cwd", str(repo), "--", sys.executable, "-m", "pytest", "-q", "tests/test_calc.py"])
    assert rc_fail != 0
    fail_out = buf_fail.getvalue()
    assert fail_out.startswith("FAIL [rc=")
    assert "SPLICED FAILING CODE" in fail_out
    assert "src/calc.py:" in fail_out and "callee-impl" in fail_out
    assert ">>> 7:     assert compute_total(100.0, discount=10.0) == 999.0" in fail_out
    assert "complete" in fail_out
    assert "pytest -q tests/test_calc.py::test_compute_total_fails" in fail_out

    # 4) `impact --diff` automatically picks up edited symbol from uncommitted git diff
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)
    (repo / "src" / "calc.py").write_text(
        (repo / "src" / "calc.py").read_text(encoding="utf-8").replace("net = subtotal - discount", "net = max(0.0, subtotal - discount)"),
        encoding="utf-8",
    )
    buf_diff = io.StringIO()
    with redirect_stdout(buf_diff):
        rc_diff = cli_main(["impact", "--diff", "--no-def", "--cwd", str(repo)])
    assert rc_diff == 0
    assert "IMPACT: compute_total" in buf_diff.getvalue()
    assert "src/invoice.py:4:" in buf_diff.getvalue()


@pytest.mark.parametrize("staged", [False, True], ids=["unstaged", "staged"])
def test_impact_diff_ignores_user_git_diff_config(tmp_path: Path, staged: bool) -> None:
    from ane_semantic.coding_loop import run_impact

    repo = tmp_path

    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=repo, check=True)

    git("init", "-q")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test")
    source = repo / "café.py"
    source.write_text("def compute_total():\n    return 1\n", encoding="utf-8")
    git("add", source.name)
    git("commit", "-q", "--no-gpg-sign", "-m", "init")

    git("config", "diff.mnemonicPrefix", "true")
    git("config", "diff.noprefix", "true")
    git("config", "color.diff", "always")
    git("config", "core.quotePath", "true")
    git("config", "diff.external", "false")
    source.write_text("def compute_total():\n    return 2\n", encoding="utf-8")
    if staged:
        git("add", source.name)

    impact = run_impact([], cwd=repo, from_diff=True)
    assert [entry["symbol"] for entry in impact["symbols"]] == ["compute_total"]


def test_multilang_brace_walker_verify_callees_and_impact_cmds(tmp_path: Path) -> None:
    from ane_semantic.coding_loop import expand_span_ast_complete, run_impact, run_verify

    # 1) Comment/string-aware outward brace walker handles long functions + decoy braces in comments/strings
    cpp_repo = tmp_path / "cpp_demo"
    (cpp_repo / "include").mkdir(parents=True)
    (cpp_repo / "src").mkdir(parents=True)
    (cpp_repo / "include" / "math_ops.h").write_text(
        "int compute_clamped_scale(int x, int limit);\n",
        encoding="utf-8",
    )
    (cpp_repo / "src" / "math_ops.cpp").write_text(
        '#include "math_ops.h"\n\n'
        "int compute_clamped_scale(int x, int limit) {\n"
        '    const char *decoy = "} fake closing brace in string { ";\n'
        "    // decoy comment { with unmatched brace\n"
        + "".join(f"    int pad_{i} = x + {i};\n" for i in range(1, 22))
        + "    if (x > limit) {\n"
        "        return limit;\n"
        "    }\n"
        "    return x + pad_21; // TARGET_INNER_LINE\n"
        "}\n",
        encoding="utf-8",
    )
    (cpp_repo / "src" / "caller.cpp").write_text(
        '#include "math_ops.h"\n\n'
        "int run_caller() {\n"
        "    return compute_clamped_scale(10);\n"
        "}\n",
        encoding="utf-8",
    )
    target_ln = next(
        i
        for i, ln in enumerate((cpp_repo / "src" / "math_ops.cpp").read_text().splitlines(), 1)
        if "TARGET_INNER_LINE" in ln
    )
    es, ee, sym, is_complete, _ = expand_span_ast_complete(cpp_repo, "src/math_ops.cpp", target_ln, target_ln)
    assert is_complete is True
    assert sym == "compute_clamped_scale"
    assert es == 3 and ee == target_ln + 1

    # C++ compile-error verify auto-splices callee from local #include "math_ops.h" / math_ops.cpp
    cpp_err_cmd = [
        sys.executable,
        "-c",
        'import sys; print("src/caller.cpp:4:12: error: too few arguments to function compute_clamped_scale"); sys.exit(1)',
    ]
    v_cpp = run_verify(cpp_err_cmd, cwd=cpp_repo)
    assert v_cpp["passed"] is False
    assert "src/caller.cpp:" in v_cpp["text"]
    assert "src/math_ops.cpp:" in v_cpp["text"] and "callee-impl" in v_cpp["text"]

    # 2) TypeScript / Bun: barrel index.ts re-export, tsc (line,col) frame, and `bun test` targeted command
    ts_repo = tmp_path / "ts_demo"
    (ts_repo / "src" / "core").mkdir(parents=True)
    (ts_repo / "tests").mkdir(parents=True)
    (ts_repo / "bun.lock").write_text("", encoding="utf-8")
    (ts_repo / "src" / "core" / "scorer.ts").write_text(
        "export function computeRiskScore(raw: number): number {\n"
        "  if (raw < 0) {\n"
        "    return 0;\n"
        "  }\n"
        "  return raw * 2;\n"
        "}\n",
        encoding="utf-8",
    )
    (ts_repo / "src" / "core" / "index.ts").write_text(
        'export { computeRiskScore } from "./scorer";\n',
        encoding="utf-8",
    )
    (ts_repo / "tests" / "scorer.test.ts").write_text(
        'import { expect, test } from "bun:test";\n'
        'import { computeRiskScore } from "../src/core";\n\n'
        'test("doubles positive score", () => {\n'
        "  expect(computeRiskScore(5)).toBe(99);\n"
        "});\n",
        encoding="utf-8",
    )
    v_ts = run_verify(
        [
            sys.executable,
            "-c",
            'import sys; print("(fail) doubles positive score\\nExpected: 99\\nReceived: 10\\n    at tests/scorer.test.ts:5:31"); sys.exit(1)',
        ],
        cwd=ts_repo,
    )
    assert v_ts["passed"] is False
    assert "src/core/scorer.ts:" in v_ts["text"] and "callee-impl" in v_ts["text"]
    assert "return raw * 2;" in v_ts["text"]

    # tsc `file.ts(line,col): error TS2345` extraction
    v_tsc = run_verify(
        [
            sys.executable,
            "-c",
            'import sys; print("tests/scorer.test.ts(5,27): error TS2345: Argument of type string is not assignable."); sys.exit(1)',
        ],
        cwd=ts_repo,
    )
    assert "tests/scorer.test.ts:" in v_tsc["text"] and "src/core/scorer.ts:" in v_tsc["text"]

    imp_ts = run_impact(["computeRiskScore"], cwd=ts_repo, include_def=True)
    assert "bun test tests/scorer.test.ts" in imp_ts["text"]
    assert "doubles positive score" in imp_ts["text"]

    # 3) Rust inline `#[cfg(test)] mod tests` same-file callee auto-splicing + `cargo test` cmd
    rs_repo = tmp_path / "rs_demo"
    (rs_repo / "src").mkdir(parents=True)
    (rs_repo / "tests").mkdir(parents=True)
    (rs_repo / "src" / "lib.rs").write_text(
        "pub fn clamp_latency(ms: u32) -> u32 {\n"
        "    if ms > 100 {\n"
        "        return 100;\n"
        "    }\n"
        "    ms\n"
        "}\n\n"
        "#[cfg(test)]\n"
        "mod tests {\n"
        "    use super::*;\n\n"
        "    #[test]\n"
        "    fn test_clamp_high() {\n"
        "        assert_eq!(clamp_latency(250), 999);\n"
        "    }\n"
        "}\n",
        encoding="utf-8",
    )
    (rs_repo / "tests" / "integration_test.rs").write_text(
        "#[test]\nfn test_clamp_integration() {\n    assert_eq!(clamp_latency(50), 50);\n}\n",
        encoding="utf-8",
    )
    v_rs = run_verify(
        [
            sys.executable,
            "-c",
            'import sys; print("thread tests::test_clamp_high panicked at src/lib.rs:14:9:\\nassertion left == right failed"); sys.exit(1)',
        ],
        cwd=rs_repo,
    )
    assert "src/lib.rs:1-6" in v_rs["text"] and "callee-impl" in v_rs["text"]
    imp_rs = run_impact(["clamp_latency"], cwd=rs_repo, include_def=False)
    assert "cargo test test_clamp_integration" in imp_rs["text"]

    # 4) Go sibling package `_test.go` -> `.go` callee auto-splicing (including real basename-only `go test ./...` output!)
    go_repo = tmp_path / "go_demo"
    (go_repo / "billing").mkdir(parents=True)
    (go_repo / "billing" / "tax.go").write_text(
        "package billing\n\n"
        "func ApplyTax(cents int) int {\n"
        "    return cents + cents/10\n"
        "}\n",
        encoding="utf-8",
    )
    (go_repo / "billing" / "tax_test.go").write_text(
        'package billing\n\nimport "testing"\n\n'
        "func TestApplyTax(t *testing.T) {\n"
        "    if got := ApplyTax(100); got != 999 {\n"
        '        t.Fatalf("got %d", got)\n'
        "    }\n"
        "}\n",
        encoding="utf-8",
    )
    v_go = run_verify(
        [
            sys.executable,
            "-c",
            'import sys; print("--- FAIL: TestApplyTax (0.00s)\\n    tax_test.go:7: got 110\\nFAIL\\nFAIL\\texample.com/app/billing\\t0.01s"); sys.exit(1)',
        ],
        cwd=go_repo,
    )
    assert "billing/tax.go:" in v_go["text"] and "callee-impl" in v_go["text"]
    assert "billing/tax_test.go:" in v_go["text"]
    imp_go = run_impact(["ApplyTax"], cwd=go_repo, include_def=False)
    assert "go test ./billing -run '^TestApplyTax$'" in imp_go["text"] or "go test ./billing -run '^(TestApplyTax)$'" in imp_go["text"]

    # 5) Multi-suite cargo test PASS aggregates unit tests + empty doc-tests (not just last 0-passed block)
    v_cargo_pass = run_verify(
        [
            sys.executable,
            "-c",
            'print("test result: ok. 4 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out\\ntest result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out")',
        ],
        cwd=rs_repo,
    )
    assert v_cargo_pass["passed"] is True
    assert "cargo ok: 4 passed; 0 failed; 1 ignored" in v_cargo_pass["text"]


def test_eg2_snapshot_offline_guard_and_auto_download(tmp_path: Path, monkeypatch) -> None:
    import types

    import pytest

    from ane_semantic.coreml_eg2 import download_prebuilt_ane_artifacts, ensure_eg2_snapshot

    monkeypatch.delenv("EG2_SNAPSHOT_DIR", raising=False)
    monkeypatch.delenv("EG2_SNAP", raising=False)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "empty_hf_cache"))
    monkeypatch.setenv("ANE_SEMANTIC_OFFLINE", "1")

    with pytest.raises(FileNotFoundError):
        ensure_eg2_snapshot("model.safetensors", "config.json", auto_download=True)

    # Simulate anonymous auto-download via huggingface_hub.snapshot_download
    monkeypatch.delenv("ANE_SEMANTIC_OFFLINE", raising=False)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    fake_snap = tmp_path / "downloaded_eg2"
    fake_snap.mkdir()
    (fake_snap / "config.json").write_text('{"text_config": {}}', encoding="utf-8")
    (fake_snap / "model.safetensors").write_bytes(b"stub")
    (fake_snap / "tokenizer.json").write_text("{}", encoding="utf-8")

    calls: list[dict[str, object]] = []

    def fake_snapshot_download(**kwargs):
        calls.append(kwargs)
        local_dir = kwargs.get("local_dir")
        if local_dir:
            ld = Path(local_dir)
            pkg = ld / "eg2_text_ane_b1_s128.mlpackage" / "Data" / "com.apple.CoreML"
            (pkg / "weights").mkdir(parents=True, exist_ok=True)
            (ld / "eg2_text_ane_b1_s128.mlpackage" / "Manifest.json").write_text("{}", encoding="utf-8")
            (pkg / "model.mlmodel").write_bytes(b"ml")
            (pkg / "weights" / "weight.bin").write_bytes(b"wb")
            (ld / "eg2_embed_tokens_scaled_f16.npy").write_bytes(b"npy")
            (ld / "tokenizer.json").write_text("{}", encoding="utf-8")
            return str(ld)
        return str(fake_snap)

    fake_hub = types.SimpleNamespace(snapshot_download=fake_snapshot_download)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    got = ensure_eg2_snapshot("model.safetensors", "config.json")
    assert got == fake_snap.resolve()
    assert calls[0]["repo_id"] == "google/embeddinggemma-2"

    pre_out = tmp_path / "prebuilt_art"
    res = download_prebuilt_ane_artifacts("example/eg2-coreml-ane", out_dir=pre_out)
    assert res["source_repo"] == "example/eg2-coreml-ane"
    assert Path(res["b1_mlpackage"]).is_dir()

    # CLI `export --prebuilt` (no arg) defaults cleanly to misterbusy/embeddinggemma-2-ane-coreml
    import io
    from contextlib import redirect_stdout

    from ane_semantic.cli import main as cli_main

    pre_def_out = tmp_path / "prebuilt_default"
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc_pre = cli_main(["export", "--prebuilt", "--out-dir", str(pre_def_out)])
    assert rc_pre == 0
    assert "misterbusy/embeddinggemma-2-ane-coreml" in buf.getvalue()
    assert calls[-1]["token"] is False

    # Prebuilt download rejects --no-download / auto_download=False
    with pytest.raises(RuntimeError):
        download_prebuilt_ane_artifacts("example/eg2-coreml-ane", out_dir=tmp_path / "blocked", auto_download=False)

    # Empty download into out_dir must NOT falsely succeed by falling back to another artifact dir
    def empty_download(**kwargs):
        return str(kwargs["local_dir"])

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=empty_download))
    with pytest.raises(FileNotFoundError):
        download_prebuilt_ane_artifacts("example/empty", out_dir=tmp_path / "empty_dest")

    # Tampered SHA256SUMS.txt triggers ValueError
    bad_dir = tmp_path / "tampered"
    bad_dir.mkdir()
    (bad_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (bad_dir / "SHA256SUMS.txt").write_text("0" * 64 + "  tokenizer.json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        download_prebuilt_ane_artifacts("example/bad", out_dir=bad_dir)

    # Runtime vision snapshot lookup stays strictly offline by default (no network call)
    from ane_semantic.vision import resolve_eg2_snapshot

    with pytest.raises(FileNotFoundError):
        resolve_eg2_snapshot()


def test_prepublish_regressions_multilang_and_skill_yaml(tmp_path: Path) -> None:
    import io
    from contextlib import redirect_stderr

    from ane_semantic.cli import main as cli_main
    from ane_semantic.coding_loop import expand_span_ast_complete, run_verify

    # 1) Rust lifetime `'a` + C++ multi-line `/* } */` block comment do not corrupt brace walking
    repo = tmp_path / "edge_repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "lt.rs").write_text(
        "pub fn trim_slice<'a>(s: &'a str) -> &'a str {\n"
        "    let out = s.trim();\n"
        "    out\n"
        "}\n",
        encoding="utf-8",
    )
    es, ee, sym, ok, _ = expand_span_ast_complete(repo, "src/lt.rs", 2, 2)
    assert ok is True and sym == "trim_slice" and (es, ee) == (1, 4)

    (repo / "src" / "block.cpp").write_text(
        "int safe_add(int a, int b) {\n"
        "    /* multiline comment with decoy brace\n"
        "       } still inside comment\n"
        "    */\n"
        "    return a + b;\n"
        "}\n",
        encoding="utf-8",
    )
    es_c, ee_c, sym_c, ok_c, _ = expand_span_ast_complete(repo, "src/block.cpp", 5, 5)
    assert ok_c is True and sym_c == "safe_add" and (es_c, ee_c) == (1, 6)

    # 2) Go receiver methods + two packages with identically named test files stay distinct
    for pkg, mult in (("pkg_a", 2), ("pkg_b", 3)):
        (repo / pkg).mkdir()
        (repo / pkg / "svc.go").write_text(
            f"package {pkg}\n\ntype Svc struct{{}}\n\nfunc (s *Svc) Scale(x int) int {{\n    return x * {mult}\n}}\n",
            encoding="utf-8",
        )
        (repo / pkg / "svc_test.go").write_text(
            f'package {pkg}\n\nimport "testing"\n\nfunc TestScale(t *testing.T) {{\n    var s Svc\n    if s.Scale(5) != 99 {{ t.Fatal("bad") }}\n}}\n',
            encoding="utf-8",
        )
    v_go2 = run_verify(
        [
            sys.executable,
            "-c",
            (
                'import sys; print('
                '"--- FAIL: TestScale (0.00s)\\n    svc_test.go:7: bad\\nFAIL\\nFAIL\\texample.com/m/pkg_a\\t0.01s\\n'
                '--- FAIL: TestScale (0.00s)\\n    svc_test.go:7: bad\\nFAIL\\nFAIL\\texample.com/m/pkg_b\\t0.01s"'
                "); sys.exit(1)"
            ),
        ],
        cwd=repo,
    )
    assert "pkg_a/svc.go:" in v_go2["text"] and "pkg_b/svc.go:" in v_go2["text"]
    assert "pkg_a/svc_test.go:" in v_go2["text"] and "pkg_b/svc_test.go:" in v_go2["text"]

    # 3) TypeScript barrel alias `export { internalScore as publicScore } from "./scorer"`
    (repo / "ts_alias" / "tests").mkdir(parents=True)
    (repo / "ts_alias" / "src").mkdir(parents=True)
    (repo / "ts_alias" / "src" / "scorer.ts").write_text(
        "export function internalScore(x: number): number {\n  return x + 1;\n}\n",
        encoding="utf-8",
    )
    (repo / "ts_alias" / "src" / "index.ts").write_text(
        'export { internalScore as publicScore } from "./scorer";\n',
        encoding="utf-8",
    )
    (repo / "ts_alias" / "tests" / "alias.test.ts").write_text(
        'import { publicScore } from "../src";\n'
        'test("alias", () => {\n  expect(publicScore(1)).toBe(99);\n});\n',
        encoding="utf-8",
    )
    v_alias = run_verify(
        [
            sys.executable,
            "-c",
            'import sys; print("at tests/alias.test.ts:3:25"); sys.exit(1)',
        ],
        cwd=repo / "ts_alias",
    )
    assert "src/scorer.ts:" in v_alias["text"] and "callee-impl" in v_alias["text"]

    # 4) Clean-tree `impact --diff` returns clean exit code 2 without uncaught traceback
    err_buf = io.StringIO()
    with redirect_stderr(err_buf):
        rc_clean = cli_main(["impact", "--diff", "--cwd", str(repo)])
    assert rc_clean == 2
    assert "ane-semantic impact:" in err_buf.getvalue()


def test_turbo_indexing_settings_monotonic_stage_and_cancel(tmp_path: Path, monkeypatch) -> None:
    import threading
    import urllib.request

    import pytest

    from ane_semantic.cli import main as cli_main
    from ane_semantic.engine import build_index
    from ane_semantic.turbo_embed import IndexingCancelled
    from ane_semantic.ui_server import create_ui_server, load_tuning_settings, save_tuning_settings

    cfg_dir = tmp_path / "cfg"
    cache_dir = tmp_path / "cache"
    repo = tmp_path / "turbo_repo"
    repo.mkdir()
    for i in range(6):
        (repo / f"mod_{i}.py").write_text(
            f"def compute_metric_{i}(val: float) -> float:\n    return val * {i + 1}.5\n",
            encoding="utf-8",
        )

    monkeypatch.setenv("ANE_SEMANTIC_CONFIG_DIR", str(cfg_dir))
    monkeypatch.setenv("ANE_SEMANTIC_CACHE_DIR", str(cache_dir))

    # 1) Tuning persistence for turbo_indexing
    assert load_tuning_settings()["turbo_indexing"] is False
    saved = save_tuning_settings({"turbo_indexing": True})
    assert saved["turbo_indexing"] is True
    assert load_tuning_settings()["turbo_indexing"] is True

    # 2) Cooperative cancellation aborts cleanly without leaving partial manifest.json
    cancelled_out = tmp_path / "cancelled_idx"
    with pytest.raises(IndexingCancelled):
        build_index(repo, cancelled_out, backend="mock", turbo=True, cancel_check=lambda: True)
    assert not (cancelled_out / "manifest.json").exists()

    # 3) CLI index --turbo works cleanly and records index_accelerator in manifest
    idx_out = tmp_path / "cli_idx"
    assert cli_main(["index", "--source", str(repo), "--out", str(idx_out), "--backend", "mock", "--turbo"]) == 0
    manifest = json.loads((idx_out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["active_chunks"] >= 6
    assert "index_accelerator" in manifest

    # 4) UI server /api/tuning turbo toggle, /api/sync async+turbo, /api/sync/cancel, and HTML switch+progress controls
    server, mcp, token = create_ui_server(host="127.0.0.1", port=0, backend="mock", use_metal=False)
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        base = f"http://127.0.0.1:{port}"
        html = urllib.request.urlopen(f"{base}/").read().decode("utf-8")
        assert 'id="idx-turbo-switch" type="checkbox" switch' in html
        assert "progress.idx-progress" in html

        def req(method: str, path: str, body: dict | None = None) -> dict:
            data = json.dumps(body).encode("utf-8") if body is not None else None
            r = urllib.request.Request(
                f"{base}{path}",
                data=data,
                method=method,
                headers={"X-ANE-Token": token, "Content-Type": "application/json"},
            )
            return json.loads(urllib.request.urlopen(r).read().decode("utf-8"))

        h0 = req("GET", "/api/health")["data"]
        assert "turbo_probe" in h0
        assert h0["tuning"]["turbo_indexing"] is True

        t_off = req("POST", "/api/tuning", {"turbo_indexing": False})["data"]
        assert t_off["turbo_indexing"] is False
        t_on = req("POST", "/api/tuning", {"turbo_indexing": True})["data"]
        assert t_on["turbo_indexing"] is True

        added = req("POST", "/api/roots/add", {"path": str(repo), "name": "turbo_ws", "auto_sync": False})["data"]
        assert added["added"]["name"] == "turbo_ws"

        sync_q = req("POST", "/api/sync", {"scope": "turbo_ws", "async": True, "turbo": True})["data"]
        assert sync_q["async"] is True
        assert sync_q["queued"] == ["turbo_ws"]

        # Wait briefly for background mock sync to finish and verify cancel endpoint returns cleanly
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            snap = req("GET", "/api/health")["data"]["indexing"]
            if not snap["busy"]:
                break
            time.sleep(0.05)
        assert req("GET", "/api/health")["data"]["indexing"]["busy"] is False

        cancel_res = req("POST", "/api/sync/cancel", {"root": "turbo_ws"})["data"]
        assert cancel_res["cancelled"] == []
    finally:
        server.shutdown()
        server.server_close()
        mcp.close()


def test_vision_bomb_resilience_and_stage2_checkpoint_resume(tmp_path: Path) -> None:
    import struct
    import zlib

    import pytest

    from ane_semantic.engine import HybridSemanticEngine, build_index, sync_index_incremental
    from ane_semantic.turbo_embed import IndexingCancelled
    from ane_semantic.vision import inspect_image_header

    def _make_png(path: Path, width: int, height: int, *, pad_bytes: int = 2600) -> None:
        # Minimal valid PNG header (with optional padding chunk so st_size >= MIN_IMAGE_BYTES)
        sig = b"\x89PNG\r\n\x1a\n"

        def _chunk(ctype: bytes, data: bytes) -> bytes:
            return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", zlib.crc32(ctype + data) & 0xFFFFFFFF)

        ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
        raw_row = b"\x00" + b"\x80\x80\x80" * min(width, 64)
        idat = zlib.compress(raw_row * min(height, 64))
        extra = _chunk(b"tEXt", b"pad\x00" + b"a" * pad_bytes)
        path.write_bytes(sig + _chunk(b"IHDR", ihdr) + extra + _chunk(b"IDAT", idat) + _chunk(b"IEND", b""))

    repo = tmp_path / "ckpt_repo"
    repo.mkdir()
    (repo / "alpha.py").write_text("def alpha_engine_stage(x: int) -> int:\n    return x * 42\n", encoding="utf-8")
    (repo / "notes.md").write_text("# Architecture\n\nStage-2 checkpointing preserves text vectors before vision.\n", encoding="utf-8")

    # 1) Giant 20000x20000 (400MP) decompression-bomb PNG must be rejected by inspect_image_header (never raw fallback!)
    bomb_png = repo / "bomb.png"
    _make_png(bomb_png, 20_000, 20_000)
    assert inspect_image_header(bomb_png) is None

    # 2) Valid small 128x128 PNG passes header inspection
    good_png = repo / "diagram.png"
    _make_png(good_png, 128, 128)
    hdr = inspect_image_header(good_png)
    assert hdr is not None and hdr[:2] == (128, 128)

    # 3) Cancel right as Stage 3 (vision) starts -> Stage-2 text checkpoint MUST already be committed & searchable!
    idx_dir = tmp_path / "ckpt_idx"
    cancel_flag = {"stop": False}
    seen_phases: list[str] = []

    def _on_prog(p: dict) -> None:
        ph = str(p.get("phase", ""))
        seen_phases.append(ph)
        if ph == "vision":
            cancel_flag["stop"] = True

    with pytest.raises(IndexingCancelled):
        build_index(
            repo,
            idx_dir,
            backend="mock",
            include_images=True,
            checkpoint_before_vision=True,
            progress_cb=_on_prog,
            cancel_check=lambda: cancel_flag["stop"],
        )

    assert "checkpointing" in seen_phases
    assert (idx_dir / "manifest.json").is_file()
    ckpt_manifest = json.loads((idx_dir / "manifest.json").read_text(encoding="utf-8"))
    assert ckpt_manifest["counts"]["code"] == 1
    assert ckpt_manifest["counts"]["doc"] == 1
    assert ckpt_manifest["counts"]["image"] == 0
    assert "diagram.png" not in ckpt_manifest["file_state"]

    # Text checkpoint is already live searchable immediately!
    with HybridSemanticEngine(idx_dir, backend="mock", use_metal=False) as eng:
        hits = eng.search("alpha_engine_stage", k=3)["results"]
        assert any(h["path"] == "alpha.py" for h in hits)

    # 4) Incremental sync resumes seamlessly with 0 text re-embedding and indexes ONLY diagram.png!
    resumed = sync_index_incremental(repo, idx_dir, backend="mock", include_images=True)
    assert resumed["mode"] == "incremental"
    assert resumed["added_files"] == 1  # only diagram.png (bomb.png was already recorded in zero_chunk_state)
    assert resumed["unchanged_files"] == 3  # alpha.py, notes.md, bomb.png
    assert resumed["manifest"]["counts"]["image"] == 1
    assert resumed["manifest"]["counts"]["code"] == 1
    assert resumed["manifest"]["counts"]["doc"] == 1

    # 5) Next incremental sync is a clean noop (bomb.png is not retried)
    noop = sync_index_incremental(repo, idx_dir, backend="mock", include_images=True)
    assert noop["mode"] == "noop"

    # 6) max_image_bytes size ceiling skips images exceeding the configured ceiling
    heavy_png = repo / "heavy.png"
    _make_png(heavy_png, 128, 128, pad_bytes=50_000)
    capped_dir = tmp_path / "capped_idx"
    m_cap = build_index(repo, capped_dir, backend="mock", include_images=True, max_image_bytes=20_000)
    assert m_cap["counts"]["image"] == 1  # diagram.png included; heavy.png (>20 KB) skipped!


def test_sqlite_fts5_meta_store_large_index_path(tmp_path: Path, monkeypatch) -> None:
    from ane_semantic.engine import HybridSemanticEngine, build_index
    from ane_semantic.meta_store import upgrade_index_to_sqlite

    repo = tmp_path / "sq_repo"
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "src" / "router.py").write_text(
        "def dispatch_neural_packet(topic_id: int, payload: bytes) -> int:\n"
        "    return len(payload) + topic_id\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_router.py").write_text(
        "def test_dispatch_neural_packet() -> None:\n"
        "    assert dispatch_neural_packet(1, b'abc') == 4\n",
        encoding="utf-8",
    )
    (repo / "README.md").write_text(
        "# Neural Packet Router\n\nSub-millisecond dispatch across Apple Silicon workspaces.\n",
        encoding="utf-8",
    )

    # 1) Build with low SQLITE threshold -> writes meta.sqlite directly
    monkeypatch.setenv("ANE_SEMANTIC_SQLITE_THRESHOLD", "2")
    idx_sq = tmp_path / "idx_sq"
    build_index(repo, idx_sq, backend="mock", include_images=False)
    assert (idx_sq / "meta.sqlite").is_file()

    with HybridSemanticEngine(idx_sq, backend="mock", use_metal=False) as eng:
        assert eng.meta_store is not None
        assert eng.chunks == {}
        assert eng.bm25 is None

        res = eng.search("dispatch_neural_packet", k=3)
        assert res["results"] and res["results"][0]["path"] == "src/router.py"

        res_notest = eng.search("dispatch_neural_packet", k=3, exclude_tests=True)
        assert all("tests/" not in r["path"] for r in res_notest["results"])

        res_doc = eng.search("sub-millisecond dispatch", k=3, namespace="doc")
        assert res_doc["results"] and res_doc["results"][0]["path"] == "README.md"

        # Punctuation / FTS5 operators in query must never throw sqlite3.OperationalError
        res_weird = eng.search('C++ foo:bar OR "dispatch_neural_packet" (a-b)*', k=3)
        assert isinstance(res_weird["results"], list)

        lex = eng.search_lexical("dispatch_neural_packet", k=3)
        assert lex["results"] and lex["results"][0]["path"] == "src/router.py"

    # 2) Legacy jsonl.gz-only index upgrades cleanly via upgrade_index_to_sqlite with zero re-embedding
    monkeypatch.setenv("ANE_SEMANTIC_SQLITE_THRESHOLD", "999999")
    idx_legacy = tmp_path / "idx_legacy"
    build_index(repo, idx_legacy, backend="mock", include_images=False)
    assert not (idx_legacy / "meta.sqlite").exists()

    up = upgrade_index_to_sqlite(idx_legacy)
    assert up["rows"] >= 3 and (idx_legacy / "meta.sqlite").is_file()
    with HybridSemanticEngine(idx_legacy, backend="mock", use_metal=False) as eng2:
        assert eng2.meta_store is not None
        assert eng2.search("dispatch_neural_packet", k=3)["results"][0]["path"] == "src/router.py"


def test_sqlite_o1_delta_sync_live_refresh_and_compaction(tmp_path: Path, monkeypatch) -> None:
    import shutil

    from ane_semantic.engine import (
        HybridSemanticEngine,
        build_index,
        compact_index,
        sync_index_incremental,
        sync_paths_delta,
    )
    from ane_semantic.meta_store import DELTA_CHUNKS_FILE, DELTA_EMB_FILE

    repo = tmp_path / "delta_repo"
    (repo / "src").mkdir(parents=True)
    (repo / "old_pkg").mkdir(parents=True)
    (repo / "src" / "router.py").write_text(
        "def legacy_v1_router(x: int) -> int:\n    return x + 1\n",
        encoding="utf-8",
    )
    (repo / "old_pkg" / "obsolete.py").write_text(
        "def deprecated_vapor_handler() -> str:\n    return 'gone_soon'\n",
        encoding="utf-8",
    )
    (repo / "README.md").write_text("# Delta Demo\n\nAppend-only delta indexing.\n", encoding="utf-8")

    monkeypatch.setenv("ANE_SEMANTIC_SQLITE_THRESHOLD", "2")
    idx_dir = tmp_path / "delta_idx"
    m0 = build_index(repo, idx_dir, backend="mock", include_images=False)
    assert m0["file_state_in_sqlite"] is True
    assert (idx_dir / "manifest.json").stat().st_size < 2048

    base_emb_mtime = (idx_dir / "embeddings_768_f16.npy").stat().st_mtime_ns

    with HybridSemanticEngine(idx_dir, backend="mock", use_metal=False) as eng:
        assert eng.meta_store is not None
        assert any(r["path"] == "old_pkg/obsolete.py" for r in eng.search("deprecated_vapor_handler", k=4)["results"])

        # 1) Add new file, modify existing file, and delete whole directory `old_pkg/`
        new_file = repo / "src" / "orbital.py"
        new_file.write_text(
            "def compute_orbital_delta_window(ms: float) -> float:\n    return ms * 0.5\n",
            encoding="utf-8",
        )
        mod_file = repo / "src" / "router.py"
        mod_file.write_text(
            "def quantum_v2_router(x: int) -> int:\n    return x * 99\n",
            encoding="utf-8",
        )
        shutil.rmtree(repo / "old_pkg")

        dres = sync_paths_delta(
            repo,
            idx_dir,
            [new_file, mod_file, repo / "old_pkg"],
            backend="mock",
            include_images=False,
            fsevent_id=123456,
        )
        assert dres["mode"] == "delta"
        assert dres["added_files"] == 1
        assert dres["modified_files"] == 1
        assert dres["deleted_files"] == 1
        assert dres["new_chunks"] >= 2
        assert dres["tombstoned_chunks"] >= 2
        assert (idx_dir / DELTA_EMB_FILE).is_file()
        assert (idx_dir / DELTA_CHUNKS_FILE).is_file()
        # Base multi-GB embeddings file MUST NOT be rewritten during O(1) delta!
        assert (idx_dir / "embeddings_768_f16.npy").stat().st_mtime_ns == base_emb_mtime
        assert (idx_dir / "manifest.json").stat().st_size < 2048
        assert dres["manifest"]["fsevent_id"] == 123456

        # 2) Live in-place refresh patches the already-open engine without reloading base arrays
        assert eng.refresh_delta() is True
        hits_new = eng.search("compute_orbital_delta_window", k=4)["results"]
        assert hits_new and hits_new[0]["path"] == "src/orbital.py"

        hits_mod = eng.search("quantum_v2_router", k=4)["results"]
        assert hits_mod and hits_mod[0]["path"] == "src/router.py"

        # Deleted directory & superseded old symbol must not surface in hybrid OR lexical FTS5 search
        hits_del = eng.search("deprecated_vapor_handler", k=5)["results"]
        assert all(r["path"] != "old_pkg/obsolete.py" for r in hits_del)
        lex_old = eng.search_lexical("legacy_v1_router", k=5)["results"]
        assert all(r["path"] != "src/router.py" for r in lex_old)

        # 3) Full incremental sync on SQLite-backed index also takes the O(1) delta fast path
        extra_file = repo / "src" / "extra.py"
        extra_file.write_text("def extra_fastpath_probe() -> bool:\n    return True\n", encoding="utf-8")
        inc = sync_index_incremental(repo, idx_dir, backend="mock", include_images=False)
        assert inc["mode"] == "delta"
        assert (idx_dir / "embeddings_768_f16.npy").stat().st_mtime_ns == base_emb_mtime
        assert eng.refresh_delta() is True
        assert any(r["path"] == "src/extra.py" for r in eng.search("extra_fastpath_probe", k=4)["results"])

    # 4) Compaction merges base + delta cleanly, drops sidecars, and zeroes tombstones
    comp = compact_index(idx_dir)
    assert comp["manifest"]["tombstone_count"] == 0
    assert comp["manifest"]["delta_rows"] == 0
    assert not (idx_dir / DELTA_EMB_FILE).exists()
    assert not (idx_dir / DELTA_CHUNKS_FILE).exists()

    with HybridSemanticEngine(idx_dir, backend="mock", use_metal=False) as eng_after:
        assert eng_after.search("compute_orbital_delta_window", k=3)["results"][0]["path"] == "src/orbital.py"
        assert eng_after.search("extra_fastpath_probe", k=3)["results"][0]["path"] == "src/extra.py"
        assert all(r["path"] != "old_pkg/obsolete.py" for r in eng_after.search("deprecated_vapor_handler", k=5)["results"])


def test_macos_fsevents_live_watcher_and_ui_toggle(tmp_path: Path, monkeypatch) -> None:
    import http.client
    import threading

    import pytest

    from ane_semantic.engine import HybridSemanticEngine, build_index, default_index_dir
    from ane_semantic.ui_server import create_ui_server
    from ane_semantic.watcher import LiveIndexWatcher, WatchTarget, fsevents_available

    if not fsevents_available():
        pytest.skip("macOS CoreServices FSEvents unavailable on this platform")

    cfg_dir = tmp_path / "cfg"
    cache_dir = tmp_path / "cache"
    repo = tmp_path / "watched_repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "seed.py").write_text("def seed_func() -> int:\n    return 1\n", encoding="utf-8")
    (repo / "README.md").write_text("# Watched Repo\n\nLive FSEvents testing.\n", encoding="utf-8")

    monkeypatch.setenv("ANE_SEMANTIC_CONFIG_DIR", str(cfg_dir))
    monkeypatch.setenv("ANE_SEMANTIC_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("ANE_SEMANTIC_SQLITE_THRESHOLD", "2")

    add_root(repo, name="watched_repo")
    idx_dir = default_index_dir(repo)
    build_index(repo, idx_dir, backend="mock", include_images=False)

    got_delta = threading.Event()
    delta_payloads: list[tuple[str, dict]] = []

    def _on_delta(rname: str, res: dict) -> None:
        delta_payloads.append((rname, res))
        got_delta.set()

    watcher = LiveIndexWatcher(
        backend="mock",
        debounce_s=0.25,
        stream_latency_s=0.1,
        max_image_bytes=0,
        on_delta=_on_delta,
    )
    target = WatchTarget(name="watched_repo", path=repo, index_dir=idx_dir, is_home=False)
    assert watcher.start([target]) is True
    try:
        with HybridSemanticEngine(idx_dir, backend="mock", use_metal=False) as eng:
            # Write a new file and verify kernel FSEvents triggers O(1) delta automatically!
            (repo / "src" / "comet_pulse.py").write_text(
                "def supernova_fsevents_beacon() -> str:\n    return 'live_synced'\n",
                encoding="utf-8",
            )
            assert got_delta.wait(timeout=8.0), f"FSEvents delta did not fire; status={watcher.status()}"
            assert delta_payloads[0][0] == "watched_repo"
            assert delta_payloads[0][1]["mode"] == "delta"
            assert eng.refresh_delta() is True
            hits = eng.search("supernova_fsevents_beacon", k=4)["results"]
            assert hits and hits[0]["path"] == "src/comet_pulse.py"
            st = watcher.status()
            assert st["running"] is True and st["deltas_applied"] >= 1
    finally:
        watcher.stop()
        assert watcher.status()["running"] is False

    # Verify UI server exposes watcher telemetry in /api/health and honors live_watch toggle
    server, mcp, tok = create_ui_server(
        host="127.0.0.1",
        port=0,
        backend="mock",
        use_metal=False,
        load_launchd_agent=False,
        enable_watcher=True,
    )
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        def _req(method: str, path: str, body: dict | None = None) -> dict:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            hdrs = {"Host": f"127.0.0.1:{port}", "X-ANE-Token": tok, "Content-Type": "application/json"}
            conn.request(method, path, body=json.dumps(body) if body is not None else None, headers=hdrs)
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8")
            conn.close()
            assert resp.status == 200, raw
            return json.loads(raw)

        h1 = _req("GET", "/api/health")["data"]
        assert h1["watcher"]["available"] is True
        assert h1["watcher"]["running"] is True
        assert "watched_repo" in h1["watcher"]["watched_roots"]

        # Pausing live_watch via /api/tuning stops the watcher cleanly
        t_res = _req("POST", "/api/tuning", {"live_watch": False, "watch_debounce_s": 5})["data"]
        assert t_res["live_watch"] is False and t_res["watch_debounce_s"] == 5
        h2 = _req("GET", "/api/health")["data"]
        assert h2["watcher"]["running"] is False
    finally:
        server.shutdown()
        server.server_close()
        mcp.close()


def test_opt_in_jsonl_tail_indexing_rotation_security_and_pl_exts(tmp_path: Path, monkeypatch) -> None:
    import threading

    from ane_semantic.engine import (
        HybridSemanticEngine,
        build_index,
        compact_index,
        default_index_dir,
        sync_index_incremental,
        sync_paths_delta,
    )
    from ane_semantic.watcher import (
        LiveIndexWatcher,
        WatchTarget,
        _is_eligible_event_rel,
        fsevents_available,
    )

    cfg_dir = tmp_path / "cfg"
    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("ANE_SEMANTIC_CONFIG_DIR", str(cfg_dir))
    monkeypatch.setenv("ANE_SEMANTIC_CACHE_DIR", str(cache_dir))

    # 1) Hidden dot-dir registered directly (e.g. ~/.chatlogs) + .bend/.hvm/.kind PL files + blocked secret log
    root = tmp_path / ".chatlogs"
    (root / "main").mkdir(parents=True)
    (root / "src").mkdir(parents=True)
    (root / "src" / "reduce.bend").write_text(
        "def parallel_bend_sum(tree):\n  fold tree:\n    case Tree/Node: return tree.left + tree.right\n    case Tree/Leaf: return tree.val\n",
        encoding="utf-8",
    )
    (root / "src" / "net.hvm").write_text(
        "@hvm_interaction_combinator = (a b) => (a b)\n",
        encoding="utf-8",
    )
    (root / "src" / "proof.kind").write_text(
        "def kind_nat_identity(n: Nat): Nat\n  n\n",
        encoding="utf-8",
    )
    chat_log = root / "main" / "history.jsonl"
    chat_log.write_text(
        json.dumps(
            {
                "role": "user",
                "timestamp": "2026-12-19T10:00:00Z",
                "content": "How should we design the binary tree summary zoom mechanism for endless local memory?",
            }
        )
        + "\n"
        + json.dumps(
            {
                "role": "assistant",
                "timestamp": "2026-12-19T10:00:12Z",
                "content": [
                    {
                        "type": "text",
                        "text": "Keep verbatim leaves on disk and roll pairwise one-line summaries into a binary tree without destructive compaction.",
                    }
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    # Credential-named JSONL MUST remain hard-blocked even when include_logs=True!
    (root / "main" / "secret_tokens.jsonl").write_text(
        json.dumps({"role": "system", "content": "SUPER_SECRET_API_CREDENTIAL_NEVER_INDEX_ME"}) + "\n",
        encoding="utf-8",
    )

    # Default (include_logs=False): .jsonl ignored, .bend/.hvm/.kind indexed cleanly
    assert _is_eligible_event_rel("main/history.jsonl", is_home=False, is_dir_event=False, include_logs=False) is False
    assert _is_eligible_event_rel("main/history.jsonl", is_home=False, is_dir_event=False, include_logs=True) is True
    assert _is_eligible_event_rel("main/secret_tokens.jsonl", is_home=False, is_dir_event=False, include_logs=True) is False
    assert _is_eligible_event_rel("src/reduce.bend", is_home=False, is_dir_event=False, include_logs=False) is True

    idx_no_logs = tmp_path / "idx_no_logs"
    build_index(root, idx_no_logs, backend="mock", include_images=False, include_logs=False)
    with HybridSemanticEngine(idx_no_logs, backend="mock", use_metal=False) as eng_plain:
        assert eng_plain.search("parallel_bend_sum", k=3)["results"][0]["path"] == "src/reduce.bend"
        assert any(r["path"] == "src/net.hvm" for r in eng_plain.search("hvm_interaction_combinator", k=5)["results"])
        assert any(r["path"] == "src/proof.kind" for r in eng_plain.search("kind_nat_identity", k=5)["results"])
        assert all(not r["path"].endswith(".jsonl") for r in eng_plain.search("binary tree summary zoom", k=5)["results"])

    # 2) Opt-in include_logs=True automatically enables SQLite + O(1) tail state even on tiny roots!
    entry = add_root(root, name="chatlogs", include_logs=False)
    assert entry.include_logs is False
    upgraded = add_root(root, name="chatlogs", include_logs=True)
    assert upgraded.include_logs is True
    assert list_roots()[0].include_logs is True

    idx_dir = default_index_dir(root)
    m0 = build_index(root, idx_dir, backend="mock", include_images=False, include_logs=True)
    assert m0["include_logs"] is True
    assert m0["file_state_in_sqlite"] is True
    base_emb_mtime = (idx_dir / "embeddings_768_f16.npy").stat().st_mtime_ns

    with HybridSemanticEngine(idx_dir, backend="mock", use_metal=False) as eng:
        hits0 = eng.search("binary tree summary zoom endless local memory", k=5)["results"]
        assert any(r["path"] == "main/history.jsonl" and r["start_line"] == 1 for r in hits0)
        assert all(r["path"] != "main/secret_tokens.jsonl" for r in eng.search("SUPER_SECRET_API_CREDENTIAL_NEVER_INDEX_ME", k=5)["results"])

        # 3) Append new complete line + an incomplete mid-write JSON fragment (no trailing newline)
        with chat_log.open("ab") as fh:
            fh.write(
                (
                    json.dumps(
                        {
                            "role": "user",
                            "timestamp": "2026-12-20T08:15:00Z",
                            "content": "Let us test macmini_ane_zero_gpu_sidecar associative recall on appended turns.",
                        }
                    )
                    + "\n"
                    + '{"role":"assistant","content":"incomplete_mid_flush_record'
                ).encode("utf-8")
            )

        d1 = sync_paths_delta(root, idx_dir, [chat_log], backend="mock", include_images=False)
        assert d1["mode"] == "delta"
        assert d1["tail_appended_files"] == 1
        assert d1["tombstoned_chunks"] == 0
        assert d1["new_chunks"] == 1
        assert (idx_dir / "embeddings_768_f16.npy").stat().st_mtime_ns == base_emb_mtime

        assert eng.refresh_delta() is True
        hits1 = eng.search("macmini_ane_zero_gpu_sidecar associative recall", k=4)["results"]
        assert hits1 and hits1[0]["path"] == "main/history.jsonl" and hits1[0]["start_line"] == 3
        # Prior turn 1 MUST still be live & searchable (zero tombstones!)
        assert any(r["path"] == "main/history.jsonl" and r["start_line"] == 1 for r in eng.search("binary tree summary zoom", k=5)["results"])
        assert all("incomplete_mid_flush_record" not in r["preview"] for r in eng.search("incomplete_mid_flush_record", k=5)["results"])

        # 4) Complete the previously partial line -> next incremental sync picks it up cleanly on line 4 with 0 tombstones!
        with chat_log.open("ab") as fh:
            fh.write(b'_completed_cleanly_on_next_flush"}\n')
        d2 = sync_index_incremental(root, idx_dir, backend="mock", include_images=False)
        assert d2["mode"] == "delta"
        assert d2["tail_appended_files"] == 1
        assert d2["tombstoned_chunks"] == 0
        assert d2["new_chunks"] == 1
        assert eng.refresh_delta() is True
        hits2 = eng.search("incomplete_mid_flush_record_completed_cleanly_on_next_flush", k=4)["results"]
        assert hits2 and hits2[0]["path"] == "main/history.jsonl" and hits2[0]["start_line"] == 4

    # 5) Compaction preserves log_tail_state + include_logs so subsequent appends stay O(1) with 0 tombstones!
    comp = compact_index(idx_dir)
    assert comp["manifest"]["include_logs"] is True
    assert comp["manifest"]["tombstone_count"] == 0
    post_comp_mtime = (idx_dir / "embeddings_768_f16.npy").stat().st_mtime_ns

    with chat_log.open("ab") as fh:
        fh.write(
            (
                json.dumps(
                    {
                        "role": "user",
                        "timestamp": "2026-12-21T09:00:00Z",
                        "content": "post_compaction_tail_beacon verifying preserved byte offset after vacuum.",
                    }
                )
                + "\n"
            ).encode("utf-8")
        )
    d3 = sync_paths_delta(root, idx_dir, [chat_log], backend="mock", include_images=False)
    assert d3["mode"] == "delta"
    assert d3["tail_appended_files"] == 1
    assert d3["tombstoned_chunks"] == 0
    assert (idx_dir / "embeddings_768_f16.npy").stat().st_mtime_ns == post_comp_mtime

    with HybridSemanticEngine(idx_dir, backend="mock", use_metal=False) as eng3:
        h3 = eng3.search("post_compaction_tail_beacon preserved byte offset", k=4)["results"]
        assert h3 and h3[0]["path"] == "main/history.jsonl" and h3[0]["start_line"] == 5

        # 6) Log rotation / rewrite (head changes or file shrinks) safely tombstones old chunks & re-indexes!
        chat_log.write_text(
            json.dumps(
                {
                    "role": "user",
                    "timestamp": "2026-12-22T01:00:00Z",
                    "content": "rotated_fresh_epoch_transcript replacing old chat history cleanly.",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        d_rot = sync_paths_delta(root, idx_dir, [chat_log], backend="mock", include_images=False)
        assert d_rot["mode"] == "delta"
        assert d_rot["tail_appended_files"] == 0
        assert d_rot["tombstoned_chunks"] >= 3
        assert d_rot["new_chunks"] == 1
        assert eng3.refresh_delta() is True
        h_rot = eng3.search("rotated_fresh_epoch_transcript", k=4)["results"]
        assert h_rot and h_rot[0]["path"] == "main/history.jsonl" and h_rot[0]["start_line"] == 1
        assert all("post_compaction_tail_beacon" not in r["preview"] for r in eng3.search_lexical("post_compaction_tail_beacon", k=5)["results"])

    # 7) Live macOS FSEvents tail-append test (if on macOS)
    if fsevents_available():
        got_ev = threading.Event()
        seen: list[dict] = []

        def _on_d(_rname: str, res: dict) -> None:
            seen.append(res)
            got_ev.set()

        w = LiveIndexWatcher(backend="mock", debounce_s=0.25, stream_latency_s=0.1, max_image_bytes=0, on_delta=_on_d)
        tgt = WatchTarget(name="chatlogs", path=root, index_dir=idx_dir, is_home=False, include_logs=True)
        assert w.start([tgt]) is True
        try:
            with chat_log.open("ab") as fh:
                fh.write(
                    (
                        json.dumps(
                            {
                                "role": "assistant",
                                "timestamp": "2026-12-22T01:05:00Z",
                                "content": "fsevents_live_jsonl_tail_pulse indexed automatically with zero tombstones.",
                            }
                        )
                        + "\n"
                    ).encode("utf-8")
                )
            assert got_ev.wait(timeout=8.0), f"FSEvents JSONL tail delta did not fire; status={w.status()}"
            assert seen[0]["mode"] == "delta"
            assert seen[0]["tail_appended_files"] == 1
            assert seen[0]["tombstoned_chunks"] == 0
            with HybridSemanticEngine(idx_dir, backend="mock", use_metal=False) as eng_live:
                hl = eng_live.search("fsevents_live_jsonl_tail_pulse", k=4)["results"]
                assert hl and hl[0]["path"] == "main/history.jsonl" and hl[0]["start_line"] == 2
        finally:
            w.stop()


def test_cpu_cores_and_lightweight_probe(tmp_path, monkeypatch):
    from ane_semantic.torch_eg2 import parse_cpu_cores, probe_torch_cpu_environment

    assert parse_cpu_cores("12-15") == {12, 13, 14, 15}
    assert parse_cpu_cores("0, 2,4-7, 5") == {0, 2, 4, 5, 6, 7}
    assert parse_cpu_cores("") == set()
    for bad in ("-1", "5-2", "0,,3", "oops"):
        with pytest.raises(ValueError):
            parse_cpu_cores(bad)

    monkeypatch.setenv("ANE_SEMANTIC_OFFLINE", "1")
    for name in ("config.json", "model.safetensors", "tokenizer.json"):
        (tmp_path / name).touch()
    previous = sys.modules.get("torch")
    probe = probe_torch_cpu_environment(tmp_path)
    assert sys.modules.get("torch") is previous
    assert probe["cuda_gpu_touched"] is probe["metal_gpu_touched"] is False
    assert probe["snapshot_cached"] and probe["snapshot_dir"] == str(tmp_path.resolve())
    assert probe["ready"] == probe["packages_ready"]
    assert not probe["can_auto_download"]
    assert probe["cpu_count"] == os.cpu_count()


def _tiny_eg2_snapshot(directory: Path):
    torch = pytest.importorskip("torch")
    save_file = pytest.importorskip("safetensors.torch").save_file
    tokenizers = pytest.importorskip("tokenizers")
    kinds = ["sliding_attention", "full_attention"]
    config = {
        "hidden_size": 8,
        "num_attention_heads": 2,
        "num_hidden_layers": 2,
        "layer_types": kinds,
        "sliding_window": 8,
        "rope_parameters": {kinds[0]: {"rope_theta": 10000}, kinds[1]: {"rope_theta": 500000}},
        "embedding_dim": 6,
    }
    (directory / "config.json").write_text(json.dumps({"text_config": config}))
    vocab = {"<pad>": 0, "<unk>": 1, "blue": 2, "sky": 3, "green": 4}
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tok.save(str(directory / "tokenizer.json"))

    generator = torch.Generator(device="cpu").manual_seed(42)
    weights = {}

    def weight(name, *shape):
        weights[f"language_model.{name}.weight"] = torch.randn(*shape, generator=generator) * 0.3

    weight("embed_tokens", len(vocab), 8)
    weight("ple.per_layer_model_projection", 2 * 3, 8)
    weight("ple.per_layer_projection_norm", 3)
    weight("norm", 8)
    weight("embedding_projection", 6, 8)
    for i, dim in enumerate((4, 8)):
        p = f"layers.{i}."
        weights[f"language_model.{p}layer_scalar"] = torch.tensor([0.9])
        for name in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
            "ple_block.post_per_layer_input_norm",
        ):
            weight(p + name, 8)
        weight(p + "self_attn.q_proj", dim * 2, 8)
        weight(p + "self_attn.k_proj", dim, 8)
        weight(p + "self_attn.v_proj", dim, 8)
        weight(p + "self_attn.o_proj", 8, dim * 2)
        weight(p + "self_attn.q_norm", dim)
        weight(p + "self_attn.k_norm", dim)
        weight(p + "mlp.gate_proj", 12, 8)
        weight(p + "mlp.up_proj", 12, 8)
        weight(p + "mlp.down_proj", 8, 12)
        weight(p + "ple_block.per_layer_input_gate", 3, 8)
        weight(p + "ple_block.per_layer_projection", 8, 3)
    weights["vision_model.unused"] = torch.ones(1)
    save_file(weights, str(directory / "model.safetensors"))


def test_torch_cpu_synthetic_eg2(tmp_path, monkeypatch):
    from ane_semantic import TorchCpuEg2Encoder
    from ane_semantic.ane_worker import _WorkerRuntime

    previous = sys.modules.get("transformers")
    torch = pytest.importorskip("torch")
    _tiny_eg2_snapshot(tmp_path)
    monkeypatch.setenv("ANE_SEMANTIC_TORCH_DTYPE", "fp32")
    monkeypatch.setenv("ANE_SEMANTIC_OFFLINE", "1")
    monkeypatch.delenv("ANE_SEMANTIC_CPU_CORES", raising=False)
    monkeypatch.setenv("ANE_SEMANTIC_CPU_THREADS", "1")
    original_threads = torch.get_num_threads()
    try:
        encoder = TorchCpuEg2Encoder(tmp_path, auto_download=False)
        assert all(w.device.type == "cpu" for w in encoder.weights.values())
        assert "vision_model.unused" not in encoder.weights
        lengths = []
        forward = encoder._forward

        def record_forward(ids, mask):
            assert torch.is_inference_mode_enabled()
            lengths.append(ids.shape[1])
            return forward(ids, mask)

        monkeypatch.setattr(encoder, "_forward", record_forward)
        short = encoder(["blue sky"])
        batch = encoder(["blue sky", "green", "sky " * 140])
        assert lengths == [2, 128]
        assert batch.shape == (3, 6) and batch.dtype == np.float32
        np.testing.assert_allclose(np.linalg.norm(batch, axis=1), 1, atol=1e-6)
        np.testing.assert_allclose(short[0], batch[0], atol=1e-6)
        assert not np.allclose(batch[0], batch[1])
        assert encoder([]).shape == (0, 6)

        monkeypatch.setenv("ANE_SEMANTIC_TORCH_DTYPE", "auto")
        monkeypatch.setenv("EG2_SNAPSHOT_DIR", str(tmp_path))
        worker = _WorkerRuntime("torch_cpu", str(tmp_path / "incomplete"), "ALL")
        status = worker.status()
        assert status["active_backend"] == "torch_cpu", status["error"]
        assert status["compute_units"] == "CPU_ONLY" and status["cpu_threads"] == 1
        assert status["torch_dtype"] in ("bf16", "fp32")
        assert not any(status[k] for k in ("gpu_touched", "cuda_gpu_touched", "metal_gpu_touched", "is_real_ane"))
        vec = worker.encode(["blue sky"], dim=6)["vectors"][0]
        np.testing.assert_allclose(np.linalg.norm(vec), 1, atol=1e-6)
        assert sys.modules.get("transformers") is previous

        monkeypatch.setenv("ANE_SEMANTIC_TORCH_DTYPE", "fp32")
        if hasattr(os, "sched_getaffinity"):
            core = min(os.sched_getaffinity(0))
            monkeypatch.setenv("ANE_SEMANTIC_CPU_CORES", str(core))
        with AneEmbedderClient("torch_cpu", shared=False, artifacts_dir=tmp_path) as client:
            status = client.status()
            assert status["ready"] and status["worker_pid"] != os.getpid()
            if hasattr(os, "sched_getaffinity"):
                assert status["cpu_cores"] == [core]
            isolated, meta = client.encode(["blue sky"], dim=6)
            assert meta["backend"] == "torch_cpu"
            np.testing.assert_allclose(isolated, short, atol=1e-6)
    finally:
        torch.set_num_threads(original_threads)


@pytest.mark.parametrize(
    ("system", "machine", "expected"),
    [("darwin", "arm64", "coreml_ane"), ("darwin", "x86_64", "torch_cpu"), ("linux", "x86_64", "torch_cpu")],
)
def test_platform_daemon_paths(tmp_path, monkeypatch, system, machine, expected):
    import hashlib
    import platform

    from ane_semantic import ane_worker, cli, coreml_eg2

    monkeypatch.setattr(sys, "platform", system)
    monkeypatch.setattr(platform, "machine", lambda: machine)
    monkeypatch.setattr(ane_worker, "detect_ane_python_cmd", lambda **kw: pytest.fail("Core ML probed"))
    assert coreml_eg2.default_backend() == coreml_eg2.resolve_backend("auto") == expected
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANE_SEMANTIC_CACHE_DIR", "cache")
    for backend in ("auto", "coreml_ane", "torch_cpu", "mock"):
        resolved = expected if backend == "auto" else backend
        for units in ("ALL", "CPU_ONLY", "CPU_AND_NE"):
            cu = "CPU_ONLY" if resolved == "torch_cpu" else units
            digest = hashlib.sha256(f"{resolved}|{cu}|default|cache".encode()).hexdigest()[:10]
            path = Path("cache/run") / f"ane-{cu.lower()}-{digest}.sock"
            kwargs = {"backend": backend, "compute_units": units}
            assert cli._stdlib_daemon_socket_path(**kwargs) == ane_worker.daemon_socket_path(**kwargs) == path
        if resolved == "torch_cpu":
            cmd, env = ane_worker._build_worker_cmd(backend, None, "ALL")
            assert cmd[0] == sys.executable
            assert all(env[k] == "" for k in ("CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"))
    monkeypatch.setenv("ANE_SEMANTIC_CACHE_DIR", str(tmp_path / ("x" * 100)))
    assert cli._stdlib_daemon_socket_path(artifacts_dir=".") == ane_worker.daemon_socket_path(artifacts_dir=".")


def test_incremental_eg2_backend_compatibility(tmp_path, monkeypatch):
    from ane_semantic import engine

    root = tmp_path / "repo"
    root.mkdir()
    (root / "source.py").write_text("def example_value():\n    return 1\n")
    index = tmp_path / "index"
    build_index(root, index, backend="mock")
    manifest = index / "manifest.json"
    data = json.loads(manifest.read_text())
    monkeypatch.setattr(engine, "build_index", lambda *a, **kw: {"active_chunks": 1})
    for previous, requested, rebuild in (
        ("coreml_ane", "torch_cpu", False),
        ("torch_cpu", "coreml_ane", False),
        ("mock_deterministic", "torch_cpu", True),
        ("torch_cpu", "mock", True),
        ("mock_deterministic", "auto", True),
    ):
        manifest.write_text(json.dumps({**data, "backend": previous}))
        result = sync_index_incremental(root, index, backend=requested)
        assert (result["mode"] == "rebuild_backend_mismatch") == rebuild


def test_compiler_preference(monkeypatch):
    from ane_semantic import bm25

    monkeypatch.delenv("ANE_SEMANTIC_CC", raising=False)
    available = {"clang", "gcc", "cc", "custom"}
    monkeypatch.setattr(bm25.shutil, "which", lambda name: name if name in available else None)
    for compiler in ("clang", "gcc", "cc"):
        assert bm25._find_c_compiler() == compiler
        available.remove(compiler)
    assert bm25._find_c_compiler() is None
    available.add("clang")
    monkeypatch.setenv("ANE_SEMANTIC_CC", "custom")
    assert bm25._find_c_compiler() == "custom"


def test_linux_home_and_credential_exclusions(tmp_path):
    from ane_semantic.roots import is_blocked_path

    for name in ("snap", "Videos", "Templates", "src/snap", ".local/share/keyrings"):
        folder = tmp_path / name
        folder.mkdir(parents=True)
        (folder / "demo.py").write_text("def example_value():\n    return 42\n")
    assert {chunk["path"] for chunk in scan_directory(tmp_path, is_home=True)} == {"src/snap/demo.py"}
    for rel in (".local/share/keyrings", "foo/.local/share/keyrings/a", r".local\share\keyrings\x", "a.kdbx"):
        assert is_blocked_path(rel)
    assert not is_blocked_path(".local/share/keyrings-old/a")


@pytest.mark.parametrize("force_polling", [True, False], ids=["polling", "linux_inotify"])
def test_live_linux_or_polling_deltas(tmp_path, monkeypatch, force_polling):
    import queue

    from ane_semantic.watcher import LiveIndexWatcher, WatchTarget, inotify_available

    if not force_polling and not inotify_available():
        pytest.skip("Linux inotify unavailable")
    root = tmp_path / "repo"
    index = tmp_path / "index"
    root.mkdir()
    monkeypatch.setenv("ANE_SEMANTIC_SQLITE_THRESHOLD", "2")
    monkeypatch.setenv("ANE_SEMANTIC_CACHE_DIR", str(root / "cache"))
    monkeypatch.setenv("ANE_SEMANTIC_CONFIG_DIR", str(root / "cfg"))
    (root / "one.py").write_text("def first_value():\n    return 1\n")
    (root / "two.py").write_text("def second_value():\n    return 2\n")
    (root / ".aneignore").write_text("ignored/\n")
    build_index(root, index, backend="mock", include_images=False)
    assert (index / "meta.sqlite").exists()
    results = queue.Queue()
    watcher = LiveIndexWatcher(
        backend="mock",
        debounce_s=0.18,
        stream_latency_s=0.05,
        max_image_bytes=0,
        force_polling=force_polling,
        on_delta=lambda name, result: results.put(result),
    )
    assert watcher.start([WatchTarget("live", root, index, is_home=True)])
    try:
        status = watcher.status()
        assert status["available"]
        assert status["backend"] == ("polling" if force_polling else "linux_inotify")
        for name in ("snap", "cache", "cfg", "node_modules", "ignored", ".ssh", "secrets"):
            folder = root / name
            folder.mkdir()
            (folder / "ignored.py").write_text("def forbidden():\n    return 42\n")
        source = tmp_path / "staging"
        (source / "nested").mkdir(parents=True)
        (source / "nested/file.py").write_text("def live_example():\n    return 10\n")
        source.rename(root / "included")
        added = results.get(timeout=8)
        assert added["mode"] == "delta" and added["added_files"] == 1
        (root / "included/nested/file.py").write_text("def live_example():\n    return 12345\n")
        modified = results.get(timeout=8)
        assert modified["mode"] == "delta" and modified["modified_files"] == 1
        (root / "included").rename(source)
        removed = results.get(timeout=8)
        assert removed["mode"] == "delta" and removed["deleted_files"] == 1
        assert removed["tombstoned_chunks"] >= 1
    finally:
        watcher.stop()
    assert not watcher.status()["running"] and watcher._wake_write is None


def test_registered_log_opt_in_and_home_exclusions(tmp_path: Path, monkeypatch) -> None:
    from ane_semantic.cli import main
    from ane_semantic.engine import default_index_dir
    from ane_semantic.mcp_server import SemanticMCPServer

    home = tmp_path / "home"
    (home / "snap").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("ANE_SEMANTIC_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("ANE_SEMANTIC_CACHE_DIR", str(tmp_path / "cache"))
    (home / "notes.md").write_text("A small index without log indexing enabled.\n")
    for path in ("events.ndjson", "snap/excluded.ndjson", "secret_tokens.jsonl"):
        (home / path).write_text('{"content":"A complete record for home log indexing."}\n')

    assert main(["add", "--home"]) == 0
    assert not list_roots()[0].include_logs
    index = default_index_dir(home)
    build_index(home, index, backend="mock", include_images=False)
    assert main(["add", "--home", "--include-logs"]) == 0
    server = SemanticMCPServer(repo_root=home, backend="mock")
    try:
        entry = server.tool_roots({})["roots"][0]
        assert entry["is_home"] and entry["include_logs"]
    finally:
        server.close()
    report = maintain_all_roots(backend="mock", ac_only=False, force_compact=False)["roots"]["home"]
    assert report["sync"]["mode"] == "rebuild_logs_enabled"
    assert report["active_chunks"] == 2
    with HybridSemanticEngine(index, backend="mock", use_metal=False) as engine:
        assert engine.manifest["include_logs"] and engine.meta_store is not None
        assert set(engine.meta_store.get_all_log_tail_state()) == {"events.ndjson"}


@pytest.mark.parametrize("force_polling", [True, False], ids=["polling", "linux_inotify"])
def test_live_watcher_jsonl_tail_interop(tmp_path: Path, monkeypatch, force_polling: bool) -> None:
    import queue
    from unittest.mock import patch

    from ane_semantic import watcher
    from ane_semantic.engine import chunk_jsonl_tail

    if not force_polling and not watcher.inotify_available():
        pytest.skip("Linux inotify unavailable")
    monkeypatch.setenv("ANE_SEMANTIC_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("ANE_SEMANTIC_CONFIG_DIR", str(tmp_path / "cfg"))
    root = tmp_path / "repo"
    root.mkdir()
    log = root / "history.jsonl"
    log.write_text('{"content":"Original entry for the watcher test"}\n', encoding="utf-8")
    (root / "example.bend").write_text("def original_value():\n  return 1\n", encoding="utf-8")
    index = tmp_path / "enabled"
    plain = tmp_path / "disabled"
    build_index(root, plain, backend="mock", include_images=False)
    build_index(root, index, backend="mock", include_images=False, include_logs=True)
    base = index / "embeddings_768_f16.npy"
    before = (base.stat().st_mtime_ns, base.read_bytes())
    offset = log.stat().st_size

    results = queue.Queue()
    live = watcher.LiveIndexWatcher(
        backend="mock",
        force_polling=force_polling,
        debounce_s=0.18,
        stream_latency_s=0.05,
        max_image_bytes=0,
        on_delta=lambda name, result: results.put((name, result)),
    )
    targets = [
        watcher.WatchTarget("disabled", root, plain, include_logs=False),
        watcher.WatchTarget("enabled", root, index, include_logs=True),
    ]
    with (
        HybridSemanticEngine(index, backend="mock", use_metal=False) as engine,
        patch.object(watcher, "sync_paths_delta", wraps=watcher.sync_paths_delta) as sync,
        patch("ane_semantic.engine.chunk_jsonl_tail", wraps=chunk_jsonl_tail) as tail,
    ):
        assert live.start(targets)
        try:
            assert live.status()["backend"] == ("polling" if force_polling else "linux_inotify")
            with log.open("a", encoding="utf-8") as stream:
                stream.write('{"content":"live_tail_beacon newly appended record"}\n')
            name, delta = results.get(timeout=8)
            assert name == "enabled" and delta["mode"] == "delta"
            assert delta["tail_appended_files"] == 1
            assert tail.call_args.kwargs["byte_offset"] == offset
            assert delta["new_chunks"] >= 1 and delta["tombstoned_chunks"] == 0
            assert (base.stat().st_mtime_ns, base.read_bytes()) == before
            assert engine.refresh_delta()
            hit = engine.search("live_tail_beacon", k=1)["results"][0]
            assert hit["path"] == log.name and hit["start_line"] == 2
        finally:
            live.stop()
    # The disabled target must filter the edit before sync, even if a sync would be a no-op.
    sync.assert_called_once()
    assert sync.call_args.args[1] == index and sync.call_args.kwargs["include_logs"] is True


def test_inotify_decoding_and_resource_fallback(tmp_path, monkeypatch):
    import ctypes
    import errno
    import struct

    from ane_semantic import watcher

    data = struct.pack("iIII", 3, watcher._IN_MOVED_TO | watcher._IN_ISDIR, 17, 8) + b"demo\0\0\0\0"
    data += struct.pack("iIII", 7, watcher._IN_DELETE_SELF, 0, 0)
    expected = [(3, watcher._IN_MOVED_TO | watcher._IN_ISDIR, 17, "demo"), (7, watcher._IN_DELETE_SELF, 0, "")]
    assert list(watcher._decode_inotify_events(data)) == expected
    assert list(watcher._decode_inotify_events(data[:-1])) == expected[:1]

    class Exhausted:
        fd = -1

        def inotify_init1(self, flags):
            self.fd = os.open(os.devnull, os.O_RDONLY)
            return self.fd

        def inotify_add_watch(self, fd, path, mask):
            ctypes.set_errno(errno.ENOSPC)
            return -1

    libc = Exhausted()
    monkeypatch.setattr(watcher, "fsevents_available", lambda: False)
    monkeypatch.setattr(watcher, "inotify_available", lambda: True)
    monkeypatch.setattr(watcher, "_load_inotify", lambda: libc)
    live = watcher.LiveIndexWatcher(backend="mock", debounce_s=0.15, stream_latency_s=0.05)
    assert live.start([watcher.WatchTarget("test", tmp_path, tmp_path / "index")])
    try:
        assert live.status()["backend"] == "polling"
        assert libc.fd >= 0
        with pytest.raises(OSError, match="Bad file descriptor"):
            os.fstat(libc.fd)
        assert live._wake_write is None
        (tmp_path / "added.py").write_text("def added():\n    return True\n")
        deadline = time.monotonic() + 3
        while not live.status()["events_seen"] and time.monotonic() < deadline:
            time.sleep(0.05)
        assert live.status()["events_seen"] == 1
    finally:
        live.stop()


def test_systemd_maintenance_units(tmp_path, monkeypatch):
    from ane_semantic import build_systemd_units, install_schedule, uninstall_schedule

    service, timer = build_systemd_units(hour=1, minute=7, backend="torch_cpu", ac_only=False)
    assert "Nice=15" in service and "IOSchedulingClass=idle" in service
    assert "Environment=CUDA_VISIBLE_DEVICES=" in service
    assert "-m ane_semantic.cli maintain --backend torch_cpu --allow-battery" in service
    assert "OnCalendar=*-*-* 01:07:00" in timer and "Persistent=true" in timer
    with pytest.raises(ValueError):
        build_systemd_units(hour=24)
    with pytest.raises(ValueError):
        build_systemd_units(backend="auto\nExecStart=invalid")

    monkeypatch.setenv("ANE_SEMANTIC_CACHE_DIR", str(tmp_path / "cache"))
    units = tmp_path / "units"
    result = install_schedule(unit_dir=units, hour=4, minute=20)
    assert result["installed"] and not result["loaded"]
    assert "--allow-battery" not in (units / "ane-semantic-maintain.service").read_text()
    assert "04:20:00" in (units / "ane-semantic-maintain.timer").read_text()
    status = schedule_status(unit_dir=units)
    assert status["scheduler"] == "systemd_user" and status["installed"]
    assert status["schedule"] == "04:20 daily" and status["ac_only"]
    assert status["nice"] == 15 and status["low_priority_io"]
    assert uninstall_schedule(unit_dir=units)["uninstalled"]
    assert not schedule_status(unit_dir=units)["installed"]
    assert not list(units.iterdir())


def test_systemd_user_activation_and_failure(tmp_path, monkeypatch):
    from ane_semantic import scheduler

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(scheduler.shutil, "which", lambda name: name)
    calls = []

    def run(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 1 if "enable" in cmd else 0)

    monkeypatch.setattr(subprocess, "run", run)
    result = scheduler.install_schedule()
    assert result["installed"] and not result["loaded"]
    assert scheduler.uninstall_schedule()["uninstalled"]
    assert calls == [
        ["systemctl", "--user", "daemon-reload"],
        ["systemctl", "--user", "enable", "--now", "ane-semantic-maintain.timer"],
        ["systemctl", "--user", "disable", "--now", "ane-semantic-maintain.timer"],
        ["systemctl", "--user", "daemon-reload"],
    ]


def test_linux_ac_power(tmp_path):
    from ane_semantic.scheduler import _linux_on_ac_power

    assert _linux_on_ac_power(tmp_path / "absent")
    assert _linux_on_ac_power(tmp_path)
    battery = tmp_path / "BAT0"
    battery.mkdir()
    (battery / "type").write_text("Battery\n")
    (battery / "status").write_text("Discharging\n")
    assert not _linux_on_ac_power(tmp_path)
    (battery / "status").write_text("Charging\n")
    assert _linux_on_ac_power(tmp_path)
    ac = tmp_path / "AC"
    ac.mkdir()
    (ac / "online").write_text("0\n")
    assert not _linux_on_ac_power(tmp_path)
    (ac / "type").write_text("Mains\n")
    (ac / "online").write_text("1\n")
    assert _linux_on_ac_power(tmp_path)
    (ac / "online").write_text("0\n")
    usb = tmp_path / "USB"
    usb.mkdir()
    (usb / "type").write_text("USB_C\n")
    (usb / "online").write_text("1\n")
    assert _linux_on_ac_power(tmp_path)


def test_torch_cpu_auto_dtype_requires_hw_bf16(monkeypatch) -> None:
    from types import SimpleNamespace

    from ane_semantic import torch_eg2

    assert not torch_eg2._has_hw_bf16("flags : avx2 avx512f avx512_vnni\n")
    assert torch_eg2._has_hw_bf16("flags : avx2 avx512f avx512_bf16\n")
    assert torch_eg2._has_hw_bf16("Features : fp asimd bf16\n")

    fake_torch = SimpleNamespace(
        bfloat16="bf16",
        float32="fp32",
        ones=lambda shape, dtype, device: (shape, dtype, device),
        nn=SimpleNamespace(functional=SimpleNamespace(linear=lambda a, b: a)),
    )
    monkeypatch.delenv("ANE_SEMANTIC_TORCH_DTYPE", raising=False)
    monkeypatch.setattr(torch_eg2, "_has_hw_bf16", lambda: False)
    assert torch_eg2._cpu_dtype(fake_torch) == "fp32"
    monkeypatch.setattr(torch_eg2, "_has_hw_bf16", lambda: True)
    assert torch_eg2._cpu_dtype(fake_torch) == "bf16"
    monkeypatch.setenv("ANE_SEMANTIC_TORCH_DTYPE", "bf16")
    monkeypatch.setattr(torch_eg2, "_has_hw_bf16", lambda: False)
    assert torch_eg2._cpu_dtype(fake_torch) == "bf16"


def test_is_skipped_dir_filters_egg_info(tmp_path: Path) -> None:
    from ane_semantic.engine import _iter_indexable_files
    from ane_semantic.roots import is_skipped_dir

    assert is_skipped_dir("ane_semantic.egg-info")
    assert not is_skipped_dir("ane_semantic")
    (tmp_path / "src" / "pkg.egg-info").mkdir(parents=True)
    (tmp_path / "src" / "pkg.egg-info" / "SOURCES.txt").write_text("x\n", encoding="utf-8")
    (tmp_path / "src" / "mod.py").write_text("def ok():\n    return 1\n", encoding="utf-8")
    rels = [rel for _, rel, _, _ in _iter_indexable_files(tmp_path)]
    assert rels == ["src/mod.py"]


def test_egg_info_skipped_in_mcp_grep_and_coding_loop(tmp_path: Path, monkeypatch) -> None:
    from ane_semantic.coding_loop import run_impact
    from ane_semantic.mcp_server import SemanticMCPServer

    monkeypatch.setenv("ANE_SEMANTIC_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("ANE_SEMANTIC_CACHE_DIR", str(tmp_path / "cache"))
    repo = tmp_path / "repo"
    (repo / "src" / "pkg.egg-info").mkdir(parents=True)
    (repo / "src" / "pkg.egg-info" / "SOURCES.txt").write_text("unique_egg_probe_token\n", encoding="utf-8")
    (repo / "src" / "pkg.egg-info" / "generated.py").write_text("unique_egg_probe_token()\n", encoding="utf-8")
    (repo / "src" / "mod.py").write_text(
        "def unique_egg_probe_token():\n    return 1\n", encoding="utf-8"
    )
    srv = SemanticMCPServer(repo_root=repo, backend="mock", use_metal=False)
    try:
        res = srv.tool_grep({"pattern": "unique_egg_probe_token"})
        assert [m["path"] for m in res["matches"]] == ["src/mod.py"]
    finally:
        srv.close()

    impact = run_impact(["unique_egg_probe_token"], cwd=repo)
    assert impact["symbols"]
    assert all("egg-info" not in d["path"] for d in impact["symbols"][0]["definitions"])
    assert all("egg-info" not in p for p in impact["symbols"][0]["caller_files"])


def test_mlx_probe_no_double_import_and_lightweight_vision(monkeypatch) -> None:
    from ane_semantic import turbo_embed, vision

    monkeypatch.setattr(vision, "metal_available", lambda: False)
    monkeypatch.setattr(turbo_embed, "metal_available", lambda: False)
    assert vision.vision_available() is False
    assert turbo_embed._mlx_metal_ready() is False


def test_jsonl_tail_newline_on_next_flush_preserves_line_numbers(tmp_path: Path) -> None:
    from ane_semantic.engine import chunk_jsonl_tail

    log = tmp_path / "events.jsonl"
    log.write_text(
        '{"role":"user","content":"first_line_without_trailing_newline_valid_json_record"}',
        encoding="utf-8",
    )
    chunks1, tail1 = chunk_jsonl_tail(tmp_path, log, byte_offset=0, line_offset=0)
    assert len(chunks1) == 1 and tail1 is not None
    assert chunks1[0]["start_line"] == 1 and chunks1[0]["end_line"] == 1

    with log.open("ab") as fh:
        fh.write(b'\n{"role":"assistant","content":"second_line_after_delayed_newline_terminator"}\n')
    chunks2, tail2 = chunk_jsonl_tail(
        tmp_path, log, byte_offset=int(tail1["byte_offset"]), line_offset=int(tail1["line_count"])
    )
    assert len(chunks2) == 1 and tail2 is not None
    assert chunks2[0]["start_line"] == 2 and chunks2[0]["end_line"] == 2
    assert tail2["line_count"] == 2


def test_torch_gpu_probe_daemon_paths_and_systemd(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace

    from ane_semantic import ane_worker, cli, engine, scheduler, torch_eg2

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("ANE_SEMANTIC_OFFLINE", "1")
    for name in ("config.json", "model.safetensors", "tokenizer.json"):
        (tmp_path / name).touch()

    previous = sys.modules.get("torch")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "")
    probe = torch_eg2.probe_torch_gpu_environment(tmp_path)
    assert sys.modules.get("torch") is previous
    assert probe["cuda_gpu_touched"] is probe["metal_gpu_touched"] is False
    assert probe["gpu_device_present"] is False
    assert probe["ready"] is False

    # Socket paths match between CLI pure-stdlib fast path and ane_worker, and isolate GPU from CPU.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANE_SEMANTIC_CACHE_DIR", "cache")
    monkeypatch.delenv("ANE_SEMANTIC_GPU_DEVICE", raising=False)
    gpu_sock0 = ane_worker.daemon_socket_path(backend="torch_gpu")
    cpu_sock = ane_worker.daemon_socket_path(backend="torch_cpu")
    assert gpu_sock0 == cli._stdlib_daemon_socket_path(backend="torch_gpu")
    assert gpu_sock0 != cpu_sock
    assert "ane-gpu-" in gpu_sock0.name

    monkeypatch.setenv("ANE_SEMANTIC_GPU_DEVICE", "cuda:1")
    gpu_sock1 = ane_worker.daemon_socket_path(backend="torch_gpu")
    assert gpu_sock1 == cli._stdlib_daemon_socket_path(backend="torch_gpu")
    assert gpu_sock1 != gpu_sock0

    # torch_gpu worker must preserve CUDA_VISIBLE_DEVICES rather than masking it.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    _, gpu_env = ane_worker._build_worker_cmd("torch_gpu", None, "CPU_AND_NE")
    _, cpu_env = ane_worker._build_worker_cmd("torch_cpu", None, "CPU_AND_NE")
    assert gpu_env["CUDA_VISIBLE_DEVICES"] == "0"
    assert cpu_env["CUDA_VISIBLE_DEVICES"] == ""

    # Systemd units allow torch_gpu without hiding CUDA devices.
    gpu_svc, _ = scheduler.build_systemd_units(backend="torch_gpu")
    assert "--backend torch_gpu" in gpu_svc
    assert "Environment=CUDA_VISIBLE_DEVICES=" not in gpu_svc

    # Core ML, torch_cpu, and torch_gpu share one EG2 vector space.
    assert not engine._backend_mismatch("torch_cpu", "torch_gpu")
    assert not engine._backend_mismatch("torch_gpu", "torch_cpu")
    assert not engine._backend_mismatch("coreml_ane", "torch_gpu")
    assert engine._backend_mismatch("mock_deterministic", "torch_gpu")

    # _gpu_dtype prefers bf16 -> fp16 -> fp32 in auto mode.
    fake_torch = SimpleNamespace(
        bfloat16="bf16",
        float16="fp16",
        float32="fp32",
        cuda=SimpleNamespace(is_bf16_supported=lambda: True),
        ones=lambda shape, dtype, device: (shape, dtype, device),
        nn=SimpleNamespace(functional=SimpleNamespace(linear=lambda a, b: a)),
    )
    monkeypatch.delenv("ANE_SEMANTIC_TORCH_DTYPE", raising=False)
    assert torch_eg2._gpu_dtype(fake_torch, "cuda:0") == "bf16"
    fake_torch.cuda = SimpleNamespace(is_bf16_supported=lambda: False)
    assert torch_eg2._gpu_dtype(fake_torch, "cuda:0") == "fp16"
    monkeypatch.setenv("ANE_SEMANTIC_TORCH_DTYPE", "fp32")
    assert torch_eg2._gpu_dtype(fake_torch, "cuda:0") == "fp32"


def test_torch_gpu_synthetic_eg2_cuda_gallery_and_turbo(tmp_path: Path, monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA/ROCm GPU unavailable")

    from ane_semantic import TorchCpuEg2Encoder, TorchGpuEg2Encoder
    from ane_semantic.turbo_embed import LazyTorchGpuTurboTextEncoder, encode_texts_turbo

    snap = tmp_path / "snap"
    snap.mkdir()
    _tiny_eg2_snapshot(snap)
    monkeypatch.setenv("ANE_SEMANTIC_OFFLINE", "1")
    monkeypatch.setenv("EG2_SNAPSHOT_DIR", str(snap))
    monkeypatch.delenv("ANE_SEMANTIC_GPU_DEVICE", raising=False)

    monkeypatch.setenv("ANE_SEMANTIC_TORCH_DTYPE", "fp32")
    cpu_enc = TorchCpuEg2Encoder(snap, auto_download=False)
    gpu_fp32 = TorchGpuEg2Encoder(snap, auto_download=False)
    try:
        assert all(w.device.type == "cuda" for w in gpu_fp32.weights.values())
        texts = ["blue sky", "green", "sky " * 40]
        v_cpu = cpu_enc(texts)
        v_gpu = gpu_fp32(texts)
        assert v_gpu.shape == v_cpu.shape and v_gpu.dtype == np.float32
        np.testing.assert_allclose(v_gpu, v_cpu, atol=1e-4)
    finally:
        gpu_fp32.unload()

    monkeypatch.setenv("ANE_SEMANTIC_TORCH_DTYPE", "auto")
    gpu_auto = TorchGpuEg2Encoder(snap, auto_download=False)
    try:
        v_auto = gpu_auto(["blue sky", "green"])
        cos = np.sum(v_auto * v_cpu[:2], axis=1)
        assert np.all(cos > 0.995), f"low GPU auto vs CPU parity: {cos}"
    finally:
        gpu_auto.unload()

    # Isolated torch_gpu worker IPC + telemetry
    with AneEmbedderClient("torch_gpu", shared=False, artifacts_dir=snap) as client:
        st = client.status()
        assert st["ready"], st.get("error")
        assert st["active_backend"] == "torch_gpu"
        assert st["compute_units"] == "GPU"
        assert st["cuda_gpu_touched"] is True and st["gpu_touched"] is True
        assert st["metal_gpu_touched"] is False and st["is_real_ane"] is False
        assert st["gpu_name"]
        vecs, meta = client.encode(["blue sky"], dim=6)
        assert meta["backend"] == "torch_gpu"
        assert float(np.dot(vecs[0], v_cpu[0])) > 0.995

    # Exact CUDA INT8 gallery parity (both >16 rows tensor-core path and <=16 rows fallback path)
    rng = np.random.default_rng(123)
    for n_rows in (512, 13):
        mat = rng.standard_normal((n_rows, 256), dtype=np.float32)
        query = rng.standard_normal((256,), dtype=np.float32)
        qi8, scales, mean256 = quantize_matrix_centered(mat)
        cpu_gal = MetalInt8Gallery("cpu", qi8, scales, mean256, use_metal=False, use_cuda=False)
        cuda_gal = MetalInt8Gallery("cuda", qi8, scales, mean256, use_metal=False, use_cuda=True)
        try:
            assert cuda_gal.use_cuda is True and cuda_gal.backend_name == "cuda_int8"
            s_cpu, _ = cpu_gal.scores_all_exact(query)
            s_cuda, _ = cuda_gal.scores_all_exact(query)
            assert np.allclose(s_cpu, s_cuda, atol=1e-6), f"max diff={np.max(np.abs(s_cpu - s_cuda))}"
            ids_cpu, sc_cpu, _, _ = cpu_gal.search_centered(query, k=min(10, n_rows))
            ids_cuda, sc_cuda, _, _ = cuda_gal.search_centered(query, k=min(10, n_rows))
            assert ids_cpu == ids_cuda
            assert np.allclose(sc_cpu, sc_cuda, atol=1e-6)
        finally:
            cuda_gal.close()

    # Lazy Torch GPU Turbo encoder + VRAM eviction
    out = np.zeros((3, 6), dtype=np.float32)
    turbo_enc = LazyTorchGpuTurboTextEncoder(snapshot_dir=snap, batch_size=4)
    try:
        turbo_enc.encode_texts(["blue sky", "green", "blue"], out=out)
        assert float(np.dot(out[0], v_cpu[0])) > 0.995
    finally:
        turbo_enc.unload()
        assert turbo_enc._enc is None

    out2 = np.zeros((2, 6), dtype=np.float32)
    res = encode_texts_turbo(["blue sky", "green"], out=out2, out_indices=[0, 1], snapshot_dir=snap)
    assert res is not None and res[0] == "torch_gpu_turbo"
    assert float(np.dot(out2[0], v_cpu[0])) > 0.995


def test_version_consistency() -> None:
    import tomllib

    import ane_semantic
    from ane_semantic.mcp_server import SERVER_VERSION

    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    pkg_ver = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["version"]
    assert ane_semantic.__version__ == pkg_ver == SERVER_VERSION
