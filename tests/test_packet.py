"""Tests for RepoPrompt-style `ane-semantic packet` (multi-language codemaps, 1-hop graph, CLI/MCP/daemon)."""

from __future__ import annotations

import json
import socket
import threading
from pathlib import Path

from ane_semantic import cli
from ane_semantic.mcp_server import SemanticMCPServer
from ane_semantic.packet import (
    CoveringTest,
    DependencyEntry,
    discover_1hop_dependencies,
    extract_codemap_from_text,
    extract_referenced_identifiers,
    render_focused_tree,
)


def test_codemap_python_ts_rust_go_cpp_strips_bodies() -> None:
    py_src = '''"""Slot cache coordinator module."""
from dataclasses import dataclass

MAX_SLOTS: int = 16

@dataclass
class SlotConfig:
    """Configuration for prompt cache reuse."""
    max_tokens: int
    min_chunk: int = 32

    def validate(self, strict: bool = True) -> bool:
        secret_py_body_token = strict and self.max_tokens > 0
        return secret_py_body_token

async def select_best_slot(tokens: list[int], cfg: SlotConfig) -> int:
    another_py_body_sentinel = len(tokens) + cfg.min_chunk
    return another_py_body_sentinel
'''
    cm_py = extract_codemap_from_text("src/cache.py", py_src)
    assert cm_py.language == "python"
    assert "Slot cache coordinator module." in cm_py.text
    assert "MAX_SLOTS: int" in cm_py.text
    assert "class SlotConfig:" in cm_py.text
    assert "max_tokens: int" in cm_py.text
    assert "def validate(self, strict: bool=True) -> bool" in cm_py.text or "def validate(self, strict: bool = True) -> bool" in cm_py.text
    assert "async def select_best_slot(tokens: list[int], cfg: SlotConfig) -> int" in cm_py.text
    assert "secret_py_body_token" not in cm_py.text
    assert "another_py_body_sentinel" not in cm_py.text

    ts_src = """export interface CachePolicy {
  minChunk: number;
  allowShift: boolean;
}

export type SlotId = number | null;

export class SlotPool {
  readonly capacity: number;
  pick(tokens: number[]): SlotId {
    const ts_body_sentinel = tokens.length * 2;
    return ts_body_sentinel > 0 ? 1 : null;
  }
}

export async function relocateChunk(
  slotId: number,
  offset: number,
): Promise<boolean> {
  const ts_fn_body_sentinel = slotId + offset;
  return ts_fn_body_sentinel > 0;
}
"""
    cm_ts = extract_codemap_from_text("web/pool.ts", ts_src)
    assert cm_ts.language == "ts"
    assert "export interface CachePolicy" in cm_ts.text
    assert "minChunk: number;" in cm_ts.text
    assert "export type SlotId = number | null;" in cm_ts.text
    assert "export class SlotPool" in cm_ts.text
    assert "pick(tokens: number[]): SlotId" in cm_ts.text
    assert "export async function relocateChunk( slotId: number, offset: number, ): Promise<boolean>" in cm_ts.text or "relocateChunk(" in cm_ts.text
    assert "ts_body_sentinel" not in cm_ts.text
    assert "ts_fn_body_sentinel" not in cm_ts.text

    rs_src = """pub struct RingSlot {
    pub id: u32,
    pub n_past: usize,
}

pub enum SlotState {
    Idle,
    Active(u32),
}

pub trait SlotMatcher {
    fn score(&self, tokens: &[i32]) -> f32;
}

impl RingSlot {
    pub fn shift_kv(&mut self, delta: i32) -> bool {
        let rust_body_sentinel = self.n_past as i32 + delta;
        rust_body_sentinel >= 0
    }
}

#[cfg(test)]
mod tests {
    fn hidden_test_helper() {
        let rust_test_sentinel = 123;
    }
}
"""
    cm_rs = extract_codemap_from_text("src/slot.rs", rs_src)
    assert cm_rs.language == "rust"
    assert "pub struct RingSlot" in cm_rs.text
    assert "pub id: u32," in cm_rs.text
    assert "pub enum SlotState" in cm_rs.text
    assert "pub trait SlotMatcher" in cm_rs.text
    assert "pub fn shift_kv(&mut self, delta: i32) -> bool" in cm_rs.text
    assert "rust_body_sentinel" not in cm_rs.text
    assert "hidden_test_helper" not in cm_rs.text
    assert "rust_test_sentinel" not in cm_rs.text

    go_src = """package cache

type Slot struct {
    ID int
    Tokens []int32
}

type Matcher interface {
    Similarity(a, b []int32) float64
}

func (s *Slot) Relocate(from, to int) error {
    go_body_sentinel := from - to
    _ = go_body_sentinel
    return nil
}
"""
    cm_go = extract_codemap_from_text("pkg/cache/slot.go", go_src)
    assert cm_go.language == "go"
    assert "package cache" in cm_go.text
    assert "type Slot struct" in cm_go.text
    assert "ID int" in cm_go.text
    assert "type Matcher interface" in cm_go.text
    assert "func (s *Slot) Relocate(from, to int) error" in cm_go.text
    assert "go_body_sentinel" not in cm_go.text

    cpp_src = """#ifndef SERVER_SLOT_H
#define SERVER_SLOT_H
#define LLAMA_API __attribute__((visibility("default")))
#define LLAMA_SLOT_MIN_CHUNK 32

#ifdef __cplusplus
extern "C" {
#endif

LLAMA_API int32_t llama_memory_seq_add(void * mem, int32_t seq_id, int32_t p0, int32_t p1, int32_t delta);

#ifdef __cplusplus
}
#endif

namespace server {

struct server_slot {
    int32_t id = -1;
    int32_t n_past = 0;
    server_slot(int32_t i)
        : id(i)
        , n_past(0) {}
    const std::string & label() const {
        return slot_label_sentinel;
    }
    bool can_reuse(int32_t n_tokens) const {
        int cpp_inline_body_sentinel = n_tokens + n_past;
        return cpp_inline_body_sentinel > 0;
    }
};

LLAMA_API int32_t llama_slot_select(
    const server_slot * slots,
    int32_t n_slots
) {
    int cpp_fn_body_sentinel = n_slots;
    return cpp_fn_body_sentinel;
}

} // namespace server
#endif
"""
    cm_cpp = extract_codemap_from_text("tools/server/server-slot.h", cpp_src)
    assert cm_cpp.language == "c"
    assert "SERVER_SLOT_H" not in cm_cpp.text
    assert "#define LLAMA_API" not in cm_cpp.text
    assert "#define LLAMA_SLOT_MIN_CHUNK 32" in cm_cpp.text
    assert "llama_memory_seq_add(" in cm_cpp.text
    assert "struct server_slot" in cm_cpp.text
    assert "int32_t n_past = 0;" in cm_cpp.text
    assert ", n_past(0)" not in cm_cpp.text
    assert "const std::string & label() const" in cm_cpp.text
    assert "slot_label_sentinel" not in cm_cpp.text
    assert "can_reuse(int32_t n_tokens) const" in cm_cpp.text
    assert "llama_slot_select(" in cm_cpp.text
    assert "cpp_inline_body_sentinel" not in cm_cpp.text
    assert "cpp_fn_body_sentinel" not in cm_cpp.text


def test_discover_1hop_dependencies_python_src_layout(tmp_path: Path) -> None:
    (tmp_path / "src" / "myapp" / "utils").mkdir(parents=True)
    (tmp_path / "tests").mkdir()

    (tmp_path / "src" / "myapp" / "types.py").write_text(
        "class BudgetSpec:\n    limit: int = 100\n",
        encoding="utf-8",
    )
    (tmp_path / "src" / "myapp" / "utils" / "hash_util.py").write_text(
        "def stable_hash_key(text: str) -> str:\n    return text[:8]\n",
        encoding="utf-8",
    )
    (tmp_path / "src" / "myapp" / "utils" / "__init__.py").write_text(
        "from .hash_util import stable_hash_key\n",
        encoding="utf-8",
    )
    (tmp_path / "src" / "myapp" / "core.py").write_text(
        "from .types import BudgetSpec\n"
        "from myapp.utils import stable_hash_key\n\n"
        "def compute_slot_budget(spec: BudgetSpec, key: str) -> int:\n"
        "    return spec.limit + len(stable_hash_key(key))\n",
        encoding="utf-8",
    )
    (tmp_path / "src" / "myapp" / "handler.py").write_text(
        "from .core import compute_slot_budget\n\n"
        "def handle_req(spec, key):\n"
        "    return compute_slot_budget(spec, key)\n",
        encoding="utf-8",
    )
    (tmp_path / "tests" / "test_core.py").write_text(
        "from myapp.core import compute_slot_budget\n\n"
        "def test_slot_budget():\n"
        "    assert compute_slot_budget is not None\n",
        encoding="utf-8",
    )

    graph = discover_1hop_dependencies(
        tmp_path,
        primary_files=["src/myapp/core.py"],
        primary_symbols=["compute_slot_budget"],
        primary_span_texts={"src/myapp/core.py": "BudgetSpec stable_hash_key compute_slot_budget"},
    )
    dep_paths = [d.rel_path for d in graph.deps]
    assert "src/myapp/core.py" not in dep_paths
    assert "src/myapp/types.py" in dep_paths
    assert "src/myapp/utils/hash_util.py" in dep_paths
    assert "src/myapp/handler.py" in dep_paths
    assert [t.rel_path for t in graph.tests] == ["tests/test_core.py"]
    assert graph.verify_cmd is not None and "pytest" in graph.verify_cmd and "test_core.py" in graph.verify_cmd


def test_discover_1hop_dependencies_cpp_ts_go_rust(tmp_path: Path) -> None:
    # 1) C/C++ with paired header, common/ include, inbound caller, and CMake test
    cpp_repo = tmp_path / "cpp_repo"
    (cpp_repo / "tools" / "server").mkdir(parents=True)
    (cpp_repo / "common").mkdir()
    (cpp_repo / "tests").mkdir()
    (cpp_repo / "CMakeLists.txt").write_text("cmake_minimum_required(VERSION 3.16)\n", encoding="utf-8")
    (cpp_repo / "common" / "common.h").write_text("struct common_params { int32_t n_ctx; };\n", encoding="utf-8")
    (cpp_repo / "tools" / "server" / "server-context.h").write_text(
        "struct server_context { int select_cached_slot(int n); };\n", encoding="utf-8"
    )
    (cpp_repo / "tools" / "server" / "server-context.cpp").write_text(
        '#include "server-context.h"\n#include "common.h"\n'
        "int server_context::select_cached_slot(int n) { return n; }\n",
        encoding="utf-8",
    )
    (cpp_repo / "tools" / "server" / "server.cpp").write_text(
        '#include "server-context.h"\nint boot(server_context & ctx) { return ctx.select_cached_slot(4); }\n',
        encoding="utf-8",
    )
    (cpp_repo / "tests" / "test-server-cache.cpp").write_text(
        "void test_cache(server_context & ctx) { ctx.select_cached_slot(2); }\n", encoding="utf-8"
    )

    g_cpp = discover_1hop_dependencies(
        cpp_repo,
        primary_files=["tools/server/server-context.cpp"],
        primary_symbols=["select_cached_slot"],
    )
    cpp_deps = [d.rel_path for d in g_cpp.deps]
    assert cpp_deps[0] == "tools/server/server-context.h"
    assert "common/common.h" in cpp_deps
    assert "tools/server/server.cpp" in cpp_deps
    assert [t.rel_path for t in g_cpp.tests] == ["tests/test-server-cache.cpp"]
    assert g_cpp.verify_cmd is not None and "ctest" in g_cpp.verify_cmd

    # 2) Go with go.mod + same-package sibling + internal package import
    go_repo = tmp_path / "go_repo"
    (go_repo / "pkg" / "slot").mkdir(parents=True)
    (go_repo / "pkg" / "kv").mkdir(parents=True)
    (go_repo / "go.mod").write_text("module example.com/demo\n\ngo 1.22\n", encoding="utf-8")
    (go_repo / "pkg" / "kv" / "kv.go").write_text("package kv\nfunc ShiftCells(n int) int { return n }\n", encoding="utf-8")
    (go_repo / "pkg" / "slot" / "types.go").write_text("package slot\ntype SlotInfo struct { ID int }\n", encoding="utf-8")
    (go_repo / "pkg" / "slot" / "picker.go").write_text(
        'package slot\nimport "example.com/demo/pkg/kv"\nfunc PickSlot(n int) int { return kv.ShiftCells(n) }\n',
        encoding="utf-8",
    )
    (go_repo / "pkg" / "slot" / "picker_test.go").write_text(
        'package slot\nimport "testing"\nfunc TestPickSlot(t *testing.T) { PickSlot(3) }\n',
        encoding="utf-8",
    )
    g_go = discover_1hop_dependencies(go_repo, ["pkg/slot/picker.go"], ["PickSlot"])
    go_deps = [d.rel_path for d in g_go.deps]
    assert "pkg/kv/kv.go" in go_deps
    assert "pkg/slot/types.go" in go_deps
    assert [t.rel_path for t in g_go.tests] == ["pkg/slot/picker_test.go"]
    assert g_go.verify_cmd is not None and "go test" in g_go.verify_cmd

    # 3) TypeScript relative + barrel + test
    ts_repo = tmp_path / "ts_repo"
    (ts_repo / "src" / "lib").mkdir(parents=True)
    (ts_repo / "src" / "lib" / "math.ts").write_text("export function dotScore(a: number): number { return a; }\n", encoding="utf-8")
    (ts_repo / "src" / "lib" / "index.ts").write_text("export { dotScore } from './math';\n", encoding="utf-8")
    (ts_repo / "src" / "ranker.ts").write_text(
        "import { dotScore } from './lib';\nexport function rankSlots(x: number) { return dotScore(x); }\n",
        encoding="utf-8",
    )
    (ts_repo / "src" / "ranker.test.ts").write_text(
        "import { rankSlots } from './ranker';\ntest('rank', () => rankSlots(1));\n",
        encoding="utf-8",
    )
    g_ts = discover_1hop_dependencies(ts_repo, ["src/ranker.ts"], ["rankSlots"])
    ts_deps = [d.rel_path for d in g_ts.deps]
    assert "src/lib/math.ts" in ts_deps
    assert [t.rel_path for t in g_ts.tests] == ["src/ranker.test.ts"]

    # 4) Rust mod + use crate::
    rs_repo = tmp_path / "rs_repo"
    (rs_repo / "src").mkdir(parents=True)
    (rs_repo / "Cargo.toml").write_text('[package]\nname = "demo"\nversion = "0.1.0"\n', encoding="utf-8")
    (rs_repo / "src" / "cache.rs").write_text("pub struct KvCache { pub len: usize }\n", encoding="utf-8")
    (rs_repo / "src" / "router.rs").write_text(
        "use crate::cache::KvCache;\npub fn route_prompt(c: &KvCache) -> usize { c.len }\n",
        encoding="utf-8",
    )
    g_rs = discover_1hop_dependencies(rs_repo, ["src/router.rs"], ["route_prompt"])
    assert "src/cache.rs" in [d.rel_path for d in g_rs.deps]


def test_render_focused_tree_collapses_chains_and_tags() -> None:
    tree = render_focused_tree(
        primary_counts={"src/ane_semantic/cli.py": 2},
        deps=[DependencyEntry("src/ane_semantic/packet.py", reasons=["imported by cli.py"])],
        tests=[CoveringTest("tests/test_packet.py", matched_symbols=["tool_packet"], hit_count=3)],
    )
    assert "src/ane_semantic/" in tree
    assert "cli.py  [PRIMARY · 2 spans]" in tree
    assert "packet.py  [DEP · imported by cli.py]" in tree
    assert "test_packet.py  [TEST · tool_packet]" in tree


def test_tool_packet_mcp_readonly_cli_and_daemon_fallback(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("ANE_SEMANTIC_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("ANE_SEMANTIC_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("ANE_SEMANTIC_SHARED_DAEMON", "0")

    repo = tmp_path / "repo"
    (repo / "src" / "demo").mkdir(parents=True)
    (repo / "tests").mkdir()

    (repo / "src" / "demo" / "schema.py").write_text(
        '"""Shared schema types."""\n'
        "from dataclasses import dataclass\n\n"
        "@dataclass\n"
        "class PacketHeader:\n"
        "    version: int\n"
        "    scope: str\n\n"
        "def format_header(h: PacketHeader) -> str:\n"
        "    hidden_schema_body_xyz = f'{h.version}:{h.scope}'\n"
        "    return hidden_schema_body_xyz\n",
        encoding="utf-8",
    )
    (repo / "src" / "demo" / "planner.py").write_text(
        "from .schema import PacketHeader, format_header\n\n"
        "def build_plan_packet(scope: str) -> str:\n"
        "    hdr = PacketHeader(version=1, scope=scope)\n"
        "    return format_header(hdr)\n",
        encoding="utf-8",
    )
    (repo / "src" / "demo" / "api.py").write_text(
        "from .planner import build_plan_packet\n\n"
        "def serve_plan_endpoint(scope: str) -> str:\n"
        "    hidden_caller_body_abc = build_plan_packet(scope)\n"
        "    return hidden_caller_body_abc\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_planner.py").write_text(
        "from demo.planner import build_plan_packet\n\n"
        "def test_build_plan_packet():\n"
        "    assert build_plan_packet('repo') == '1:repo'\n",
        encoding="utf-8",
    )

    srv = SemanticMCPServer(repo_root=repo, backend="mock", use_metal=False)
    try:
        # 1) MCP tools/list exposes semantic_packet
        listed = srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        assert listed is not None
        tool_names = [t["name"] for t in listed["result"]["tools"]]
        assert "semantic_packet" in tool_names

        # 2) MCP tools/call returns raw compact packet text with tree, primary code, body-free codemaps, and tests
        call_res = srv.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "semantic_packet",
                    "arguments": {
                        "query": "build_plan_packet",
                        "max_primary": 1,
                        "budget_chars": 12000,
                    },
                },
            }
        )
        assert call_res is not None
        assert call_res["result"]["isError"] is False
        pkt_txt = call_res["result"]["content"][0]["text"]
        assert pkt_txt.startswith("# ane-semantic packet [")
        assert "## REPO TREE (" in pkt_txt
        assert "## PRIMARY CODE (AST-complete spans)" in pkt_txt
        assert "## DEPENDENCY CODEMAPS (1-hop signatures & types — zero bodies)" in pkt_txt
        assert "## COVERING TESTS & VERIFY" in pkt_txt
        assert "src/demo/planner.py" in pkt_txt
        assert "src/demo/schema.py" in pkt_txt
        assert "src/demo/api.py" in pkt_txt
        assert "tests/test_planner.py" in pkt_txt
        # Codemaps must contain signatures/fields and NEVER leak dep function bodies!
        assert "class PacketHeader:" in pkt_txt
        assert "def format_header(h: PacketHeader) -> str" in pkt_txt
        assert "def serve_plan_endpoint(scope: str) -> str" in pkt_txt
        assert "hidden_schema_body_xyz" not in pkt_txt
        assert "hidden_caller_body_abc" not in pkt_txt

        # 3) Readonly Seatbelt fallback works cleanly without touching embedder
        ro = srv.tool_packet(
            {
                "query": "build_plan_packet",
                "budget_chars": 6000,
                "readonly_hint": True,
            }
        )
        assert ro["mode"] == "readonly-lexical"
        assert "mode=readonly-lexical" in ro["text"]
        assert "src/demo/planner.py" in ro["primary_files"]
        assert ro["chars"] <= 6200

        # 4) Section toggles (`--no-tree`, `--no-codemaps`, `--no-tests`)
        minimal = srv.tool_packet(
            {
                "query": "build_plan_packet",
                "include_tree": False,
                "include_codemaps": False,
                "include_tests": False,
            }
        )
        assert "## REPO TREE" not in minimal["text"]
        assert "## DEPENDENCY CODEMAPS" not in minimal["text"]
        assert "## COVERING TESTS" not in minimal["text"]
        assert minimal["codemap_files"] == []
        assert minimal["test_files"] == []
    finally:
        srv.close()

    # 5) CLI `ane-semantic packet --json`
    rc = cli.main(
        [
            "packet",
            "build_plan_packet",
            "--repo",
            str(repo),
            "--backend",
            "mock",
            "--no-metal",
            "--max-primary",
            "1",
            "-b",
            "10000",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["primary_spans"] >= 1
    assert "src/demo/planner.py" in payload["primary_files"]
    assert "src/demo/schema.py" in payload["codemap_files"]
    assert "tests/test_planner.py" in payload["test_files"]

    # 6) Daemon fast-path RPC handles `op == "packet"`, `Unknown op: packet` fallback, and Seatbelt EPERM
    orig_unix_rpc = cli._stdlib_unix_rpc
    fake_sock = tmp_path / "fake.sock"
    fake_sock.write_text("", encoding="utf-8")
    monkeypatch.setenv("ANE_SEMANTIC_SHARED_DAEMON", "1")
    monkeypatch.setattr(cli, "_stdlib_daemon_socket_path", lambda **_kw: fake_sock)

    def _rpc_unknown(_path, req, timeout_s=120.0):
        assert req["op"] == "packet"
        raise RuntimeError("ValueError: Unknown op: packet")

    monkeypatch.setattr(cli, "_stdlib_unix_rpc", _rpc_unknown)
    assert cli._try_daemon_context_fast_path(["packet", "hello"]) == (None, False)

    def _rpc_eperm(_path, _req, timeout_s=120.0):
        raise PermissionError("sandbox blocked AF_UNIX")

    monkeypatch.setattr(cli, "_stdlib_unix_rpc", _rpc_eperm)
    assert cli._try_daemon_context_fast_path(["packet", "hello"]) == (None, True)

    def _rpc_ok(_path, req, timeout_s=120.0):
        assert req["op"] == "packet"
        assert req["args"]["include_tree"] is False
        assert req["args"]["max_deps"] == 4
        return {"text": "# ane-semantic packet [12ms | ok]", "via_daemon": True}

    monkeypatch.setattr(cli, "_stdlib_unix_rpc", _rpc_ok)
    assert cli._try_daemon_context_fast_path(["packet", "hello", "--no-tree", "--max-deps", "4"]) == (0, False)
    assert "# ane-semantic packet [12ms | ok]" in capsys.readouterr().out
    monkeypatch.setattr(cli, "_stdlib_unix_rpc", orig_unix_rpc)

    # Also test real AF_UNIX loopback when allowed by OS/sandbox (using short /tmp path <104 bytes)
    if hasattr(socket, "AF_UNIX"):
        import tempfile

        with tempfile.TemporaryDirectory(dir="/tmp", prefix="anepkt_") as short_dir:
            sock_path = Path(short_dir) / "d.sock"
            monkeypatch.setattr(cli, "_stdlib_daemon_socket_path", lambda **_kw: sock_path)

            srv_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                srv_sock.bind(str(sock_path))
                srv_sock.listen(1)

                def _serve_once() -> None:
                    try:
                        conn, _ = srv_sock.accept()
                        with conn:
                            chunks = []
                            while True:
                                buf = conn.recv(65536)
                                if not buf:
                                    break
                                chunks.append(buf)
                            raw = b"".join(chunks).decode("utf-8")
                            req = json.loads(raw.splitlines()[0])
                            assert req["op"] == "packet"
                            reply = {"ok": True, "result": {"text": "# ane-semantic packet [live-sock]"}}
                            conn.sendall((json.dumps(reply) + "\n").encode("utf-8"))
                    finally:
                        srv_sock.close()

                th = threading.Thread(target=_serve_once, daemon=True)
                th.start()
                rc_live, eperm_live = cli._try_daemon_context_fast_path(["packet", "hello"])
                th.join(timeout=2.0)
                if not eperm_live:
                    assert rc_live == 0
                    assert "# ane-semantic packet [live-sock]" in capsys.readouterr().out
            except PermissionError:
                srv_sock.close()


def test_real_shared_daemon_packet_op_and_status(tmp_path: Path, monkeypatch) -> None:
    """Verify the real Unix-socket daemon advertises supports_packet and serves op='packet'."""
    import tempfile

    from ane_semantic.ane_worker import AneEmbedderClient, daemon_status, stop_daemon

    repo = tmp_path / "repo"
    (repo / "src" / "pkg").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "src" / "pkg" / "model.py").write_text(
        "class KvSlot:\n    size: int = 16\n\ndef compute_shift(x: int) -> int:\n    secret_impl = x + 1\n    return secret_impl\n",
        encoding="utf-8",
    )
    (repo / "src" / "pkg" / "engine.py").write_text(
        "from .model import KvSlot, compute_shift\n\ndef relocate_kv_slot(slot: KvSlot) -> int:\n    return compute_shift(slot.size)\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_engine.py").write_text(
        "from pkg.engine import relocate_kv_slot\n\ndef test_relocate():\n    assert relocate_kv_slot is not None\n",
        encoding="utf-8",
    )

    with tempfile.TemporaryDirectory(dir="/tmp", prefix="anepktd_") as short_cache:
        # Fast probe: skip cleanly in Seatbelt sandboxes that block AF_UNIX bind/connect
        probe_sock = Path(short_cache) / "probe.sock"
        ps = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        pc = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            ps.bind(str(probe_sock))
            ps.listen(1)
            pc.settimeout(0.5)
            pc.connect(str(probe_sock))
        except PermissionError:
            return
        finally:
            pc.close()
            ps.close()
            probe_sock.unlink(missing_ok=True)

        monkeypatch.setenv("ANE_SEMANTIC_CONFIG_DIR", str(tmp_path / "cfg"))
        monkeypatch.setenv("ANE_SEMANTIC_CACHE_DIR", short_cache)
        monkeypatch.setenv("ANE_SEMANTIC_SHARED_DAEMON", "1")
        try:
            with AneEmbedderClient(backend="mock", shared=True, idle_timeout_s=30.0) as client:
                st = client.status()
                assert st["ready"] is True
                assert st["supports_packet"] is True
                sock_path = Path(st["daemon_socket"])
                res = cli._stdlib_unix_rpc(
                    sock_path,
                    {
                        "op": "packet",
                        "repo_root": str(repo),
                        "use_metal": False,
                        "args": {"queries": ["relocate_kv_slot"], "max_primary": 1, "budget_chars": 12000},
                    },
                    timeout_s=30.0,
                )
                assert res["via_daemon"] is True
                assert "src/pkg/engine.py" in res["primary_files"]
                assert "src/pkg/model.py" in res["codemap_files"]
                assert "tests/test_engine.py" in res["test_files"]
                assert "def compute_shift(x: int) -> int" in res["text"]
                assert "secret_impl" not in res["text"]
        except PermissionError:
            return
        finally:
            stop_daemon(backend="mock")
            assert daemon_status(backend="mock")["running"] is False


def test_reference_prioritized_codemap_surfaces_late_apis() -> None:
    # Build a large C header with 80 unrelated declarations at top and target APIs at the bottom
    top_decls = [f"LLAMA_API int32_t llama_unrelated_helper_{i}(int32_t x);" for i in range(80)]
    bottom_decls = [
        "LLAMA_API bool llama_memory_can_shift(void * mem);",
        "LLAMA_API bool llama_memory_seq_rm(void * mem, int32_t seq_id, int32_t p0, int32_t p1);",
        "LLAMA_API void llama_memory_seq_add(void * mem, int32_t seq_id, int32_t p0, int32_t p1, int32_t delta);",
    ]
    big_header = 'extern "C" {\n' + "\n".join(top_decls + bottom_decls) + "\n}\n"

    # Without priority_symbols under max_entries=16, bottom APIs are truncated
    cm_plain = extract_codemap_from_text("include/llama.h", big_header, max_entries=16, max_chars=1800)
    assert "llama_memory_seq_rm" not in cm_plain.text
    assert "llama_unrelated_helper_0" in cm_plain.text

    # With referenced identifiers extracted from primary code, target APIs float to the top!
    primary_spans = {
        "tools/server/server-context.cpp": (
            "2359: const bool ok = llama_memory_can_shift(mem);\n"
            "2398: llama_memory_seq_rm(mem, slot.id, head_p, head_c);\n"
            "2399: llama_memory_seq_add(mem, slot.id, head_c, head_c + n_match, kv_shift);\n"
        )
    }
    refs = extract_referenced_identifiers(primary_spans)
    assert {"llama_memory_can_shift", "llama_memory_seq_rm", "llama_memory_seq_add"}.issubset(refs)

    cm_prio = extract_codemap_from_text(
        "include/llama.h",
        big_header,
        max_entries=16,
        max_chars=1800,
        priority_symbols=refs,
    )
    assert "# referenced by primary spans:" in cm_prio.text
    assert "llama_memory_can_shift(" in cm_prio.text
    assert "llama_memory_seq_rm(" in cm_prio.text
    assert "llama_memory_seq_add(" in cm_prio.text

    # Small files that fit completely keep clean natural source order (no extra section header noise)
    small_py = "def alpha(x: int) -> int:\n    return x\n\ndef beta(y: int) -> int:\n    return y\n"
    cm_small = extract_codemap_from_text("tiny.py", small_py, max_entries=20, priority_symbols={"beta"})
    assert "# referenced by primary spans:" not in cm_small.text
    assert cm_small.text.index("def alpha") < cm_small.text.index("def beta")

    # Large Python class: preserves class header + surfaces referenced method near the bottom
    methods = [f"    def unused_method_{i}(self, x: int) -> int:\n        return x + {i}\n" for i in range(40)]
    methods.append("    def target_shift_method(self, delta: int) -> bool:\n        secret_body = delta\n        return secret_body > 0\n")
    big_py = "class BigServer:\n" + "\n".join(methods)
    cm_big_py = extract_codemap_from_text(
        "src/server.py",
        big_py,
        max_entries=12,
        max_chars=1200,
        priority_symbols={"target_shift_method"},
    )
    assert "class BigServer:" in cm_big_py.text
    assert "def target_shift_method(self, delta: int) -> bool" in cm_big_py.text
    assert "secret_body" not in cm_big_py.text


def test_packet_xml_format_and_copy_flag(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("ANE_SEMANTIC_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("ANE_SEMANTIC_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("ANE_SEMANTIC_SHARED_DAEMON", "0")

    repo = tmp_path / "repo"
    (repo / "src" / "demo").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "src" / "demo" / "dep.py").write_text(
        "def compute_ratio(a: int, b: int) -> float:\n    secret_dep_body = a / max(1, b)\n    return secret_dep_body\n",
        encoding="utf-8",
    )
    (repo / "src" / "demo" / "main.py").write_text(
        "from .dep import compute_ratio\n\ndef score_slot_prefix(a: int, b: int) -> float:\n    return compute_ratio(a, b)\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_main.py").write_text(
        "from demo.main import score_slot_prefix\n\ndef test_score():\n    assert score_slot_prefix(1, 2) == 0.5\n",
        encoding="utf-8",
    )

    copied_payloads: list[str] = []
    monkeypatch.setattr(cli, "_copy_to_clipboard", lambda txt: (copied_payloads.append(txt) or True, "pbcopy"))

    rc = cli.main(
        [
            "packet",
            "score_slot_prefix",
            "--repo",
            str(repo),
            "--backend",
            "mock",
            "--no-metal",
            "--max-primary",
            "1",
            "--format",
            "xml",
            "--copy",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "Copied " in out and "pbcopy" in out
    assert len(copied_payloads) == 1
    xml_pkt = copied_payloads[0]
    assert xml_pkt.startswith('<context_packet generator="ane-semantic"')
    assert xml_pkt.rstrip().endswith("</context_packet>")
    assert "<file_map " in xml_pkt and "</file_map>" in xml_pkt
    assert "<file_contents>" in xml_pkt and '<file path="src/demo/main.py"' in xml_pkt
    assert "<codemaps>" in xml_pkt and '<codemap path="src/demo/dep.py"' in xml_pkt
    assert "def compute_ratio(a: int, b: int) -> float" in xml_pkt
    assert "secret_dep_body" not in xml_pkt
    assert "<covering_tests " in xml_pkt and 'path="tests/test_main.py"' in xml_pkt

    # Fallback when clipboard tool is unavailable: prints full XML to stdout + warning to stderr
    monkeypatch.setattr(cli, "_copy_to_clipboard", lambda _txt: (False, "no clipboard tool found"))
    rc2 = cli.main(
        [
            "packet",
            "score_slot_prefix",
            "--repo",
            str(repo),
            "--backend",
            "mock",
            "--no-metal",
            "--max-primary",
            "1",
            "--format",
            "xml",
            "--copy",
        ]
    )
    assert rc2 == 0
    captured = capsys.readouterr()
    assert "--copy failed" in captured.err
    assert "<context_packet " in captured.out


def test_rust_workspace_inline_tests_stem_ranking_and_tree_parity(tmp_path: Path, monkeypatch) -> None:
    # 1) Cargo workspace cross-crate imports (`use alpha_net::{...}`) + inline #[cfg(test)] filtering + cargo test -p
    ws = tmp_path / "rust_ws"
    (ws / "crates" / "alpha-net" / "src").mkdir(parents=True)
    (ws / "crates" / "beta-mod" / "src").mkdir(parents=True)
    (ws / "Cargo.toml").write_text('[workspace]\nmembers = ["crates/alpha-net", "crates/beta-mod"]\n', encoding="utf-8")
    (ws / "crates" / "alpha-net" / "Cargo.toml").write_text('[package]\nname = "alpha-net"\nversion = "0.1.0"\n', encoding="utf-8")
    (ws / "crates" / "beta-mod" / "Cargo.toml").write_text('[package]\nname = "beta-mod"\nversion = "0.1.0"\n', encoding="utf-8")
    (ws / "crates" / "alpha-net" / "src" / "auth.rs").write_text(
        "pub fn verify_wire_mac(buf: &[u8]) -> bool { !buf.is_empty() }\n", encoding="utf-8"
    )
    (ws / "crates" / "alpha-net" / "src" / "lib.rs").write_text("pub mod auth;\n", encoding="utf-8")
    (ws / "crates" / "beta-mod" / "src" / "frame.rs").write_text(
        "pub struct WireFrame { pub magic: u16 }\n", encoding="utf-8"
    )
    (ws / "crates" / "beta-mod" / "src" / "ingress.rs").write_text(
        "use crate::{frame::WireFrame};\n"
        "use alpha_net::auth::verify_wire_mac;\n\n"
        "pub fn ingest_wire_frame(f: &WireFrame, raw: &[u8]) -> bool {\n"
        "    f.magic == 0x454e && verify_wire_mac(raw)\n"
        "}\n\n"
        "#[cfg(test)]\n"
        "mod tests {\n"
        "    #[test]\n"
        "    fn test_inline_wire_frame() {\n"
        "        assert!(true);\n"
        "    }\n"
        "}\n",
        encoding="utf-8",
    )

    g_ws = discover_1hop_dependencies(
        ws,
        primary_files=["crates/beta-mod/src/ingress.rs"],
        primary_symbols=["ingest_wire_frame", "buffer"],
        primary_span_texts={"crates/beta-mod/src/ingress.rs": "WireFrame verify_wire_mac ingest_wire_frame"},
    )
    ws_deps = [d.rel_path for d in g_ws.deps]
    assert "crates/beta-mod/src/frame.rs" in ws_deps
    assert "crates/alpha-net/src/auth.rs" in ws_deps
    assert "buffer" not in g_ws.primary_symbols
    assert [t.rel_path for t in g_ws.tests] == ["crates/beta-mod/src/ingress.rs"]
    assert g_ws.verify_cmd == "ane-semantic verify -- cargo test -p beta-mod"

    # 2) Test ranking breaks ties by primary filename stem (`test-gguf.cpp` beats `test-alloc.cpp`)
    cpp_repo = tmp_path / "cpp_stem"
    (cpp_repo / "src").mkdir(parents=True)
    (cpp_repo / "tests").mkdir()
    (cpp_repo / "CMakeLists.txt").write_text("cmake_minimum_required(VERSION 3.16)\n", encoding="utf-8")
    (cpp_repo / "src" / "gguf.cpp").write_text("struct ggml_tensor { int x; };\n", encoding="utf-8")
    (cpp_repo / "tests" / "test-alloc.cpp").write_text("void f(ggml_tensor * t) {}\n", encoding="utf-8")
    (cpp_repo / "tests" / "test-gguf.cpp").write_text("void g(ggml_tensor * t) {}\n", encoding="utf-8")

    g_stem = discover_1hop_dependencies(cpp_repo, ["src/gguf.cpp"], ["ggml_tensor"])
    assert g_stem.tests[0].rel_path == "tests/test-gguf.cpp"
    assert g_stem.verify_cmd is not None and "test-gguf" in g_stem.verify_cmd

    # 3) Mirrored TS test tree (`common/event.ts` -> `test/common/event.test.ts`) + `src/` Python callee resolution
    ts_mirror = tmp_path / "ts_mirror"
    (ts_mirror / "common").mkdir(parents=True)
    (ts_mirror / "test" / "common").mkdir(parents=True)
    (ts_mirror / "common" / "event.ts").write_text("export class UniqueEventHost {}\n", encoding="utf-8")
    (ts_mirror / "test" / "common" / "event.test.ts").write_text("test('event', () => {});\n", encoding="utf-8")
    g_mir = discover_1hop_dependencies(ts_mirror, ["common/event.ts"], ["UniqueEventHost"])
    assert [t.rel_path for t in g_mir.tests] == ["test/common/event.test.ts"]

    from ane_semantic.coding_loop import _module_to_rel_path

    py_src_layout = tmp_path / "py_src_layout"
    (py_src_layout / "src").mkdir(parents=True)
    (py_src_layout / "src" / "kv_shift.py").write_text("def shift(): return 1\n", encoding="utf-8")
    assert _module_to_rel_path(py_src_layout, "kv_shift") == "src/kv_shift.py"

    # 4) Tight budget `<file_map>` counts always match `<context_packet>` emitted counts
    monkeypatch.setenv("ANE_SEMANTIC_CONFIG_DIR", str(tmp_path / "cfg_tight"))
    monkeypatch.setenv("ANE_SEMANTIC_CACHE_DIR", str(tmp_path / "cache_tight"))
    monkeypatch.setenv("ANE_SEMANTIC_SHARED_DAEMON", "0")
    srv = SemanticMCPServer(repo_root=ws, backend="mock", use_metal=False)
    try:
        res = srv.tool_packet(
            {
                "query": "ingest_wire_frame verify_wire_mac",
                "format": "xml",
                "budget_chars": 4000,
            }
        )
        txt = res["text"]
        assert f'primary_files="{len(res["primary_files"])}"' in txt
        assert f'<file_map primary="{len(res["primary_files"])}" deps="{len(res["codemap_files"])}"' in txt
        assert "test_inline_wire_frame" not in txt
    finally:
        srv.close()

    # 5) Pure-Python fallback works identically when `rg` is absent on PATH
    import ane_semantic.packet as packet_mod

    monkeypatch.setattr(packet_mod.shutil, "which", lambda _name: None)
    g_no_rg = discover_1hop_dependencies(cpp_repo, ["src/gguf.cpp"], ["ggml_tensor"])
    assert g_no_rg.tests[0].rel_path == "tests/test-gguf.cpp"
