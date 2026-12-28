"""Read-only end-to-end verification of Antigravity <-> maya-mcp <-> Maya 2023."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import Any


def _rpc(proc: subprocess.Popen[str], req: dict[str, Any]) -> dict[str, Any]:
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(json.dumps(req) + "\n")
    proc.stdin.flush()
    while True:
        line = proc.stdout.readline()
        if not line:
            stderr = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"MCP server exited unexpectedly. stderr:\n{stderr}")
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        if msg.get("id") == req.get("id"):
            return msg


def verify_end_to_end() -> int:
    """Spawn `maya_mcp.server` using the current interpreter and verify read-only Maya 2023 MCP calls."""
    env = os.environ.copy()
    env["MAYA_MCP_CLAUDE_DESKTOP_COMPAT"] = "true"
    proc = subprocess.Popen(
        [sys.executable, "-m", "maya_mcp.server"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        env=env,
    )
    try:
        assert proc.stdin is not None
        init_resp = _rpc(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "proj-b1-maya-verifier", "version": "1.0.0"},
                },
            },
        )
        print(f"[PASS] MCP stdio initialize OK: {init_resp['result']['serverInfo']}")

        proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
        proc.stdin.flush()

        tools_resp = _rpc(proc, {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        tools = tools_resp["result"]["tools"]
        print(f"[PASS] MCP tools/list OK: {len(tools)} tools available")

        connect_resp = _rpc(
            proc,
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "maya_connect", "arguments": {}}},
        )
        print(f"[PASS] MCP maya_connect -> {connect_resp['result']['content'][0]['text']}")

        scene_resp = _rpc(
            proc,
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "scene_info", "arguments": {}}},
        )
        print(f"[PASS] MCP scene_info -> {scene_resp['result']['content'][0]['text']}")

        nodes_resp = _rpc(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "nodes_list", "arguments": {"limit": 50}},
            },
        )
        print(f"[PASS] MCP nodes_list -> {nodes_resp['result']['content'][0]['text']}")

        if (
            connect_resp["result"].get("isError")
            or scene_resp["result"].get("isError")
            or nodes_resp["result"].get("isError")
        ):
            print("\n[FAIL] One or more MCP tool calls returned an error.")
            return 1

        print("\n[SUCCESS] Full Antigravity <-> maya-mcp <-> Maya 2023 MCP pipeline verified!")
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    sys.exit(verify_end_to_end())
