#!/usr/bin/env python3
"""
Contract test untuk thinker_mcp_server.py
Menguji JSON-RPC initialize, tools/list, tools/call, error path, read-only mode.
Usage: python test_server.py [--verbose]
Exit code: 0 if all tests pass, 1 if any fail.
"""

import sys
import json
import subprocess
import os
import argparse
import time
import tempfile
import shutil
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent

class MCPTestSession:
    """Persistent MCP session for multiple requests."""
    
    def __init__(self, env=None):
        self.env = os.environ.copy()
        if env:
            self.env.update(env)
        # D3: Isolate data dir — copy production data to temp dir to prevent pollution
        if "TAIJI_DATA_DIR" not in self.env:
            prod_data = SCRIPT_DIR / "data"
            if prod_data.exists():
                tmpdir = tempfile.mkdtemp(prefix="taiji_test_")
                tmpdir_path = Path(tmpdir)
                for item in prod_data.iterdir():
                    shutil.copy2(item, tmpdir_path / item.name)
                self.env["TAIJI_DATA_DIR"] = tmpdir
                self._tmpdir = tmpdir
            else:
                self._tmpdir = None
        else:
            self._tmpdir = None
        self.proc = subprocess.Popen(
            [sys.executable, str(SCRIPT_DIR / "thinker_mcp_server.py")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,  # S1: avoid pipe deadlock — never drain stderr
            env=self.env,
            text=True,
            encoding='utf-8'
        )
        self.request_id = 0
        # S2: Initialize handshake
        self.send_request("initialize", {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "1.0"}
        })
        # Verify server is still alive after initialize
        if self.proc.poll() is not None:
            raise RuntimeError(f"MCP server exited early with code {self.proc.returncode}")
        # S2: Send notifications/initialized after initialize (required by mcp 2.x)
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
        self.proc.stdin.flush()
    
    def send_request(self, method, params=None):
        self.request_id += 1
        req = {"jsonrpc": "2.0", "id": self.request_id, "method": method}
        if params is not None:
            req["params"] = params
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        
        # Read response line
        while True:
            line = self.proc.stdout.readline()
            if not line:
                return None, "EOF"
            line = line.strip()
            if line.startswith('{'):
                try:
                    resp = json.loads(line)
                    if resp.get("id") == self.request_id:
                        return resp, None
                except json.JSONDecodeError:
                    continue
    
    def close(self):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        # D3: Clean up temp data dir
        if self._tmpdir:
            try:
                shutil.rmtree(self._tmpdir, ignore_errors=True)
            except Exception:
                pass
    
    def __enter__(self):
        return self
    
    def __exit__(self, *args):
        self.close()


def extract_result(resp):
    """Extract actual result from MCP content wrapper. Returns dict or str."""
    if not resp:
        return None
    if "result" in resp:
        result = resp["result"]
        if isinstance(result, dict) and "content" in result:
            for item in result["content"]:
                if item.get("type") == "text":
                    try:
                        parsed = json.loads(item["text"])
                        return parsed if isinstance(parsed, dict) else {"text": parsed}
                    except json.JSONDecodeError:
                        return {"text": item["text"]}
        if isinstance(result, dict):
            return result
        return {"text": str(result)}
    return {"raw": resp}


def _has_error(resp, result=None):
    """Check if response indicates an error. Checks both raw resp and extracted result."""
    if not resp:
        return False
    # Check raw response: isError at result level
    if isinstance(resp, dict):
        r = resp.get("result")
        if isinstance(r, dict) and r.get("isError") is True:
            return True
    # Check extracted result
    if result is None:
        result = extract_result(resp)
    if not result:
        return False
    if isinstance(result, dict):
        return ("error" in result) or (result.get("isError") is True)
    if isinstance(result, str):
        return "error" in result.lower()
    return False


def run_all_tests(verbose=False):
    """Run all contract tests using a single session."""
    
    tests_passed = 0
    tests_failed = 0
    
    # Main session for most tests
    with MCPTestSession() as session:
        # test_initialize (already done in session init)
        try:
            resp, _ = session.send_request("initialize", {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "test", "version": "1.0"}
            })
            assert resp is not None and "result" in resp
            assert resp["result"]["protocolVersion"] == "2024-11-05"
            if verbose: print("initialize: PASS")
            tests_passed += 1
        except Exception as e:
            if verbose: print(f"initialize: FAIL - {e}")
            tests_failed += 1
        
        # S3: test_tools_list — bounded 4 tools exactly
        try:
            resp, _ = session.send_request("tools/list")
            assert resp is not None and "result" in resp
            tools = [t["name"] for t in resp["result"]["tools"]]
            expected = ["taiji_learn", "taiji_ask", "taiji_feel", "taiji_reload"]
            assert sorted(tools) == sorted(expected), f"Expected exactly {expected}, got {tools}"
            # Assert removed tools are absent
            for removed in ["taiji_reconstruct", "taiji_prototype", "taiji_config"]:
                assert removed not in tools, f"Removed tool still exposed: {removed}"
            if verbose: print("tools/list: PASS")
            tests_passed += 1
        except Exception as e:
            if verbose: print(f"tools/list: FAIL - {e}")
            tests_failed += 1
        
        # test_taiji_ask
        try:
            resp, _ = session.send_request("tools/call", {"name": "taiji_ask", "arguments": {"query": "test query", "top_k": 3}})
            result = extract_result(resp)
            assert result is not None
            assert "query" in result
            assert "results" in result
            assert isinstance(result["results"], list)
            if verbose: print("taiji_ask: PASS")
            tests_passed += 1
        except Exception as e:
            if verbose: print(f"taiji_ask: FAIL - {e}")
            tests_failed += 1
        
        # test_taiji_feel
        try:
            resp, _ = session.send_request("tools/call", {"name": "taiji_feel", "arguments": {"text": "test"}})
            result = extract_result(resp)
            assert result is not None
            if verbose: print("taiji_feel: PASS")
            tests_passed += 1
        except Exception as e:
            if verbose: print(f"taiji_feel: FAIL - {e}")
            tests_failed += 1
        
        # S3: test_invalid_tool
        try:
            resp, _ = session.send_request("tools/call", {"name": "taiji_nonexistent", "arguments": {}})
            assert resp is not None
            assert _has_error(resp), f"Expected error for invalid tool: {resp}"
            if verbose: print("invalid_tool_error: PASS")
            tests_passed += 1
        except Exception as e:
            if verbose: print(f"invalid_tool_error: FAIL - {e}")
            tests_failed += 1

        # S3: test_invalid_inputs — empty query and out-of-range top_k
        try:
            resp, _ = session.send_request("tools/call", {"name": "taiji_ask", "arguments": {"query": ""}})
            assert _has_error(resp), f"Expected error for empty query: {resp}"
            if verbose: print("empty_query_error: PASS")
            tests_passed += 1
        except Exception as e:
            if verbose: print(f"empty_query_error: FAIL - {e}")
            tests_failed += 1

        try:
            resp, _ = session.send_request("tools/call", {"name": "taiji_ask", "arguments": {"query": "test", "top_k": 99}})
            assert _has_error(resp), f"Expected error for top_k=99: {resp}"
            if verbose: print("top_k_range_error: PASS")
            tests_passed += 1
        except Exception as e:
            if verbose: print(f"top_k_range_error: FAIL - {e}")
            tests_failed += 1

        # S3: test_taiji_ask 3-state status + feel_score fields
        try:
            resp, _ = session.send_request("tools/call", {"name": "taiji_ask", "arguments": {"query": "test query", "top_k": 3}})
            result = extract_result(resp)
            assert result is not None
            assert "status" in result, "Missing status field"
            assert result["status"] in ("MATCH_FOUND", "LOW_CONFIDENCE", "NO_CONFIDENT_MATCH"), f"Invalid status: {result['status']}"
            assert "results" in result and isinstance(result["results"], list)
            if result["results"]:
                assert "feel_score" in result["results"][0], "Missing feel_score in results"
            if verbose: print("taiji_ask_status: PASS")
            tests_passed += 1
        except Exception as e:
            if verbose: print(f"taiji_ask_status: FAIL - {e}")
            tests_failed += 1

        # S3: test_stdout_clean — use taiji_feel (removed taiji_config)
        try:
            resp, _ = session.send_request("tools/call", {"name": "taiji_feel", "arguments": {"text": "test"}})
            assert resp is not None
            resp_str = json.dumps(resp)
            assert "\x1b[" not in resp_str, "ANSI codes in stdout"
            assert "[Taiji]" not in resp_str, "Log prefix in stdout"
            if verbose: print("stdout_clean: PASS")
            tests_passed += 1
        except Exception as e:
            if verbose: print(f"stdout_clean: FAIL - {e}")
            tests_failed += 1

        # test_taiji_reload
        try:
            resp, _ = session.send_request("tools/call", {"name": "taiji_reload", "arguments": {}})
            result = extract_result(resp)
            assert result is not None
            if verbose: print("taiji_reload: PASS")
            tests_passed += 1
        except Exception as e:
            if verbose: print(f"taiji_reload: FAIL - {e}")
            tests_failed += 1
    
    # test_read_only_mode - needs separate session with env var
    try:
        with MCPTestSession(env={"TAIJI_READ_ONLY": "1"}) as session:
            resp, _ = session.send_request("tools/call", {"name": "taiji_learn", "arguments": {"text": "test read only"}})
            assert resp is not None
            assert _has_error(resp), f"Expected error in read-only mode: {resp}"
            if verbose: print("read_only_mode: PASS")
            tests_passed += 1
    except Exception as e:
        if verbose: print(f"read_only_mode: FAIL - {e}")
        tests_failed += 1
    
    print(f"\nResults: {tests_passed} passed, {tests_failed} failed")
    return tests_failed == 0


def main():
    parser = argparse.ArgumentParser(description="Contract test for thinker_mcp_server.py")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    args = parser.parse_args()
    
    print("Running MCP contract tests...")
    success = run_all_tests(args.verbose)
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()