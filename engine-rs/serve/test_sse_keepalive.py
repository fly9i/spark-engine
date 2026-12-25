#!/usr/bin/env python3
"""Regression tests for SSE keepalives and client-disconnect checks (Issue #24).

Runs entirely offline with a fake monotonic clock and loopback socket pairs (no GPU or weights).
"""
import io
import json
import os
import queue
import socket
import sys
import types
import unittest
from unittest import mock

SERVE_DIR = os.path.dirname(os.path.abspath(__file__))
if SERVE_DIR not in sys.path:
    sys.path.insert(0, SERVE_DIR)

# Allow running in minimal stdlib-only environments without jinja2 / tokenizers installed.
if "jinja2" not in sys.modules:
    try:
        import jinja2  # noqa: F401
    except ImportError:
        sys.modules["jinja2"] = types.ModuleType("jinja2")
if "tokenizers" not in sys.modules:
    try:
        import tokenizers  # noqa: F401
    except ImportError:
        tok_mod = types.ModuleType("tokenizers")
        tok_mod.Tokenizer = object
        sys.modules["tokenizers"] = tok_mod

import openai_server as o  # noqa: E402
import ds41_server as d  # noqa: E402


class FakeClock:
    def __init__(self, start=100.0):
        self.t = float(start)

    def __call__(self):
        return self.t

    def advance(self, dt):
        self.t = round(self.t + dt, 6)


def _make_sse_handler(server_sock):
    """Build a real make_handler(app) instance wired to server_sock without HTTP accept()."""
    app = types.SimpleNamespace(
        metrics=o.Metrics("test-model"),
        mlock=mock.MagicMock(),
        m={"errors": 0},
    )
    H = o.make_handler(app)
    h = object.__new__(H)
    h.connection = server_sock
    h.wfile = server_sock.makefile("wb", buffering=0)
    h.close_connection = False
    h._sse_open = True
    h._last_write = o.time.monotonic()
    return h


def _read_all_nonblocking(sock):
    sock.setblocking(False)
    chunks = []
    while True:
        try:
            data = sock.recv(65536)
            if not data:
                break
            chunks.append(data)
        except BlockingIOError:
            break
    return b"".join(chunks).decode("utf-8")


class SseKeepaliveTests(unittest.TestCase):
    def test_long_dsml_tool_call_buffering_emits_periodic_pings_and_single_valid_call(self):
        clock = FakeClock(100.0)
        srv_sock, cli_sock = socket.socketpair()
        try:
            with mock.patch.object(o.time, "monotonic", clock):
                h = _make_sse_handler(srv_sock)
                eng = o.Engine("/dev/null")
                cancels = []

                open_prefix = (
                    f"{d.DsToolCalls.OPEN}\n"
                    f"<{d._S_DSML} invoke name=\"write_file\">\n"
                    f"<{d._S_DSML} parameter name=\"content\" string=\"true\">"
                )
                close_suffix = (
                    f"</{d._S_DSML} parameter>\n"
                    f"</{d._S_DSML} invoke>\n"
                    f"{d.DsToolCalls.CLOSE}"
                )
                n_body = 160  # 160 * 100 ms = 16.0 s silent buffering window
                token_texts = [open_prefix] + ["x"] * n_body + [close_suffix]
                id_to_text = {i + 1: txt for i, txt in enumerate(token_texts)}

                def fake_send(obj, register=None):
                    if "cancel" in obj:
                        cancels.append(obj["cancel"])
                        return
                    if register is not None:
                        _, q = register
                        for tid in range(1, len(token_texts) + 1):
                            q.put({"id": obj["id"], "delta": [tid]})
                        q.put({"id": obj["id"], "done": True, "token_ids": list(range(1, len(token_texts) + 1))})

                eng._send = fake_send
                tools = [{
                    "type": "function",
                    "function": {
                        "name": "write_file",
                        "parameters": {
                            "type": "object",
                            "properties": {"content": {"type": "string"}},
                        },
                    },
                }]
                tp = d.DsToolCalls(tools)
                alive_calls = 0
                pre_close_content_writes = 0
                pre_close_tool_writes = 0
                emitted_calls = []

                def spy_alive():
                    nonlocal alive_calls
                    alive_calls += 1
                    return h._alive()

                def on_delta(ids):
                    nonlocal pre_close_content_writes, pre_close_tool_writes
                    clock.advance(0.1)
                    tid = ids[0]
                    is_close = (tid == len(token_texts))
                    c, calls = tp.feed(id_to_text[tid])
                    if c:
                        h._sse({"choices": [{"index": 0, "delta": {"content": c}}]})
                        if not is_close:
                            pre_close_content_writes += 1
                    for call in calls:
                        emitted_calls.append(call)
                        h._sse({"choices": [{"index": 0, "delta": {"tool_calls": [call]}}]})
                        if not is_close:
                            pre_close_tool_writes += 1
                    return False

                rec = eng.generate([1], 512, [], on_delta=on_delta, alive=spy_alive)
                self.assertTrue(rec["done"])
                self.assertEqual(cancels, [])
                self.assertEqual(pre_close_content_writes, 0)
                self.assertEqual(pre_close_tool_writes, 0)
                self.assertGreaterEqual(alive_calls, 15)
                self.assertEqual(len(emitted_calls), 1)
                self.assertEqual(emitted_calls[0]["function"]["name"], "write_file")
                self.assertEqual(
                    json.loads(emitted_calls[0]["function"]["arguments"]),
                    {"content": "x" * n_body},
                )

                raw = _read_all_nonblocking(cli_sock)
                pings = raw.count(": ping\n\n")
                self.assertEqual(pings, 3, f"expected 3 pings over 16s silent buffer, got {pings}: {raw!r}")
                # Ensure no partial/unvalidated argument payload leaked before the single tool_calls event.
                data_lines = [ln for ln in raw.splitlines() if ln.startswith("data: ")]
                self.assertEqual(len(data_lines), 1)
        finally:
            try:
                h.wfile.close()
            except Exception:
                pass
            srv_sock.close()
            cli_sock.close()

    def test_client_disconnect_during_buffered_tool_call_cancels_once(self):
        clock = FakeClock(200.0)
        srv_sock, cli_sock = socket.socketpair()
        try:
            with mock.patch.object(o.time, "monotonic", clock):
                h = _make_sse_handler(srv_sock)
                eng = o.Engine("/dev/null")
                cancels = []
                n_deltas = 200

                def fake_send(obj, register=None):
                    if "cancel" in obj:
                        cancels.append((obj["cancel"], clock()))
                        return
                    if register is not None:
                        _, q = register
                        for i in range(n_deltas):
                            q.put({"id": obj["id"], "delta": [42]})
                        q.put({"id": obj["id"], "done": True, "cancelled": True, "token_ids": []})

                eng._send = fake_send
                tools = [{
                    "type": "function",
                    "function": {
                        "name": "write_file",
                        "parameters": {
                            "type": "object",
                            "properties": {"content": {"type": "string"}},
                        },
                    },
                }]
                tp = d.DsToolCalls(tools)
                tp.in_call = True
                seen = 0

                def on_delta(ids):
                    nonlocal seen
                    seen += 1
                    clock.advance(0.1)
                    if seen == 35:
                        cli_sock.close()
                    c, calls = tp.feed("x")
                    self.assertEqual(c, "")
                    self.assertEqual(calls, [])
                    return False

                eng.generate([1], 512, [], on_delta=on_delta, alive=h._alive)
                self.assertEqual(len(cancels), 1, f"expected exactly 1 cancel, got {cancels}")
                # Detected promptly on the 4.0s check (after client closed at 3.5s), not at 20.0s.
                self.assertLessEqual(cancels[0][1] - 200.0, 4.5)
                self.assertLessEqual(seen, 45)
        finally:
            try:
                h.wfile.close()
            except Exception:
                pass
            srv_sock.close()
            cli_sock.close()

    def test_quiet_prefill_pings_and_disconnect_cancels_once(self):
        clock = FakeClock(300.0)
        srv_sock, cli_sock = socket.socketpair()
        try:
            with mock.patch.object(o.time, "monotonic", clock):
                h = _make_sse_handler(srv_sock)
                eng = o.Engine("/dev/null")
                cancels = []
                empty_ticks = 0

                pre_close_raw = []

                class FakePrefillQueue:
                    def __init__(self):
                        self.items = []

                    def put(self, item):
                        self.items.append(item)

                    def get(self, timeout=None):
                        nonlocal empty_ticks
                        if self.items:
                            return self.items.pop(0)
                        step = timeout if timeout is not None else 1.0
                        clock.advance(step)
                        empty_ticks += 1
                        if empty_ticks == 11:
                            pre_close_raw.append(_read_all_nonblocking(cli_sock))
                            cli_sock.close()
                        elif empty_ticks >= 13:
                            return {"id": "req", "done": True, "cancelled": True, "token_ids": []}
                        raise queue.Empty

                def fake_send(obj, register=None):
                    if "cancel" in obj:
                        cancels.append(obj["cancel"])

                eng._send = fake_send
                with mock.patch.object(o.queue, "Queue", FakePrefillQueue):
                    rec = eng.generate([1, 2, 3], 128, [], on_delta=lambda _: False, alive=h._alive)

                self.assertTrue(rec["cancelled"])
                self.assertEqual(len(cancels), 1)
                self.assertEqual(pre_close_raw[0].count(": ping\n\n"), 2)
                self.assertAlmostEqual(h._last_write, 310.0, places=3)
        finally:
            try:
                h.wfile.close()
            except Exception:
                pass
            srv_sock.close()
            cli_sock.close()

    def test_ordinary_text_streaming_emits_no_pings(self):
        clock = FakeClock(400.0)
        srv_sock, cli_sock = socket.socketpair()
        try:
            with mock.patch.object(o.time, "monotonic", clock):
                h = _make_sse_handler(srv_sock)
                eng = o.Engine("/dev/null")
                n_deltas = 120  # 12.0 s of active text streaming

                def fake_send(obj, register=None):
                    if register is not None:
                        _, q = register
                        for _ in range(n_deltas):
                            q.put({"id": obj["id"], "delta": [7]})
                        q.put({"id": obj["id"], "done": True, "token_ids": [7] * n_deltas})

                eng._send = fake_send
                alive_calls = 0

                def spy_alive():
                    nonlocal alive_calls
                    alive_calls += 1
                    return h._alive()

                def on_delta(ids):
                    clock.advance(0.1)
                    h._sse({"choices": [{"index": 0, "delta": {"content": "a"}}]})
                    return False

                rec = eng.generate([1], 256, [], on_delta=on_delta, alive=spy_alive)
                self.assertTrue(rec["done"])
                self.assertGreaterEqual(alive_calls, 11)
                raw = _read_all_nonblocking(cli_sock)
                self.assertEqual(raw.count(": ping\n\n"), 0)
                data_lines = [ln for ln in raw.splitlines() if ln.startswith("data: ")]
                self.assertEqual(len(data_lines), n_deltas)
        finally:
            try:
                h.wfile.close()
            except Exception:
                pass
            srv_sock.close()
            cli_sock.close()


if __name__ == "__main__":
    unittest.main()
