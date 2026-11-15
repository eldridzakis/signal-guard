"""Tests for the local-Ollama Stage 2/3 replication: scripts/local_ollama.py and scripts/local_ollama_analysis.py.

Ollama is a loopback fake (ThreadingHTTPServer on 127.0.0.1, ephemeral ports). Retry sleeps are recorded, not slept.
Isolation: every test runs with DATA_DIR, the preregistration path, the GPU probe, keep-awake and git provenance
replaced, so nothing is written under the repo's Data/ and the results do not depend on the GPU or the checkout.
Tests that need git build throwaway repositories at a freeze commit. A digest of the repo Data/ tree is checked.
Warehouses (about 2 s each) are built once per session and shared by suite runs.

Platform: the replay wrapper refuses on win32 (it uses fork and POSIX path checks). Its refusal tests run everywhere,
with sys.platform patched where the wrapper checks it. The one test that runs the real protocol, config, frozen-input
and git gates end to end is POSIX-only and skipped on win32. The replay computation itself is not exercised here.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import re
import shutil
import socket
import subprocess
import sys
import threading
import types
import warnings
from collections import Counter
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd
import pytest

import scripts
from scripts import analyze_stage2_confirmatory as A2
from scripts import analyze_stage3_confirmatory as A3
from scripts import local_ollama as LO
from scripts import local_ollama_analysis as LA
from scripts import run_deep_exploration_benchmark as RD
from signalguard.deep_exploration_benchmark import FatalLLMConfigError, build_deep_exploration_warehouse

REPO = Path(__file__).resolve().parents[1]
REAL_DATA = REPO / "Data"
LABEL = "local-qwen-32b"
SMALL_LABEL = "local-llama3-8b"
TAG = "qwen3:32b"
DIGEST = "sha256:" + "a" * 64
OLLAMA_VERSION = "0.12.3"
GIT_SHA = "0" * 39 + "1"  # the default provenance when no git repo is involved
TS = "%Y-%m-%dT%H:%M:%S%z"
MSGS = [{"role": "system", "content": "You analyse a credit table."}, {"role": "user", "content": "Begin."}]
SQL = "```sql\nSELECT grade, COUNT(*) AS n FROM train_mart GROUP BY grade\n```"
FINISH = ('```json\n{"action": "finish_analysis", "self_reported_M": 0, "effective_alpha_used": 0.05, '
          '"counting_rationale": "none", "findings": []}\n```')
PREREG_FILLS = ("gate_summary", "ollama_version", "primary_label", "primary_tag", "primary_digest",
                "primary_num_ctx", "secondary_label", "secondary_tag", "secondary_digest", "secondary_num_ctx")
PREREG_TEXT = ("# Local preregistration\n\n**Document Version:** 0.1.0-draft\n\n**Status: draft — not frozen**\n\n"
               + "\n".join(f"TBD-AT-FREEZE:{k}" for k in PREREG_FILLS) + "\n")
_REAL_LOCAL_PLANS = LO.local_plans  # captured before any test patches it
_REAL_GPU_INFO = LO.gpu_info


# =============================================================================
# Helpers: data digest, JSONL, git, fake Ollama
# =============================================================================

def _tree_digest(root: Path) -> dict:
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.relative_to(root).parts[0] != ".git"
    }


_DATA_SNAPSHOT: dict = {}


@pytest.fixture(scope="module", autouse=True)
def _snapshot_repo_data():
    """Digest of the repo Data/ tree before any test in this module runs."""
    _DATA_SNAPSHOT["before"] = _tree_digest(REAL_DATA)
    yield


def _read_jsonl(path: Path) -> list:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, recs: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"".join((json.dumps(r) + "\n").encode("utf-8") for r in recs))


def _append_raw(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((path.read_bytes() if path.exists() else b"") + data)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(root), "-c", "user.name=lo-test", "-c", "user.email=lo-test@example.invalid",
                           *args], check=True, capture_output=True, text=True)


def _head(root: Path) -> str:
    return _git(root, "rev-parse", "HEAD").stdout.strip()


def _provenance(root: Path) -> dict:
    return {"code_git_sha": _head(root), "code_git_dirty": False, "dirty_files": ""}


def chat_payload(content: str, *, done_reason="stop", prompt=120, evals=30) -> dict:
    return {"model": TAG, "message": {"role": "assistant", "content": content}, "done": True,
            "done_reason": done_reason, "prompt_eval_count": prompt, "eval_count": evals,
            "total_duration": 5_000_000, "load_duration": 1_000, "prompt_eval_duration": 2_000, "eval_duration": 3_000}


def session_reply(body: dict):
    """Turn 1 issues SQL. Once the assistant has spoken, the reply is the finish JSON."""
    spoke = any(m["role"] == "assistant" for m in body["messages"])
    return 200, chat_payload(FINISH if spoke else SQL)


class FakeOllama:
    """Loopback stand-in for Ollama: /api/version, /api/tags and /api/chat. Chat replies come from `queue` first, then
    from `default_chat`. A queue entry is (status, dict), (status, bytes) for a raw body, or "drop" to close the
    connection without a response."""

    def __init__(self, models=(TAG,), digest=DIGEST, version=OLLAMA_VERSION):
        self.models, self.digest, self.version = list(models), digest, version
        self.requests: list = []  # (method, path, body or None)
        self.queue: list = []
        self.default_chat = session_reply
        self._lock = threading.Lock()
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):  # keep test output clean
                pass

            def _send(self, status, payload):
                data = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                with fake._lock:
                    fake.requests.append(("GET", self.path, None))
                if self.path == "/api/version":
                    return self._send(200, {"version": fake.version})
                if self.path == "/api/tags":
                    return self._send(200, {"models": [{"name": m, "model": m, "digest": fake.digest} for m in fake.models]})
                return self._send(404, {"error": "unknown route"})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                with fake._lock:
                    fake.requests.append(("POST", self.path, body))
                    reply = fake.queue.pop(0) if fake.queue else fake.default_chat(body)
                if reply == "drop":
                    self.close_connection = True
                    return
                self._send(*reply)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        self._thread = threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)

    def start(self) -> "FakeOllama":
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._thread.is_alive():
            self.httpd.shutdown()
            self._thread.join()
        self.httpd.server_close()

    def chats(self) -> list:
        return [b for m, p, b in self.requests if m == "POST" and p == "/api/chat"]


@pytest.fixture
def fake():
    server = FakeOllama().start()
    yield server
    server.stop()


@pytest.fixture
def sleeps(monkeypatch):
    """Records the retry backoff instead of sleeping."""
    seen: list = []
    monkeypatch.setattr(LO, "time", types.SimpleNamespace(sleep=seen.append))
    return seen


def closed_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _fake_gpu_info(index):
    return {"name": f"TEST GPU {index}", "uuid": f"GPU-test-{index}"}


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    """Every test writes under its own tmp_path, reads no GPU and touches no repo git state unless it sets one up."""
    base = tmp_path / "isolated"
    monkeypatch.setattr(LO, "DATA_DIR", base / "Data" / "local_ollama")
    monkeypatch.setattr(LO, "PREREG_PATH", base / "prereg.md")
    monkeypatch.setattr(LO, "REPO", base / "not-a-repo")
    monkeypatch.setattr(LO, "gpu_info", _fake_gpu_info)
    monkeypatch.setattr(LO, "keep_awake", lambda: contextlib.nullcontext())
    monkeypatch.setattr(RD, "get_git_provenance", lambda *a, **k: {"code_git_sha": GIT_SHA, "code_git_dirty": False,
                                                                   "dirty_files": ""})


def make_chat(fake_server, tmp_path, *, num_ctx=32768, label=LABEL, port=None, gpu=0):
    sidecar = tmp_path / "sidecar.jsonl"
    chat = LO.OllamaChat(port=fake_server.port if port is None else port, tag=TAG, num_ctx=num_ctx, label=label,
                         sidecar_path=sidecar, gpu=gpu)
    return chat, sidecar


# =============================================================================
# Labels and plans
# =============================================================================

@pytest.mark.parametrize("label", ["local-qwen-32b", "local-llama3-70b", "local-phi4-14b", "local-mistral-small"])
def test_check_label_accepts_local_labels(label):
    assert LO.check_label(label) == label


@pytest.mark.parametrize("label", [
    "local-gemma-3-27b", "local-gpt-oss-20b", "local-o1-mini", "local-o3-lite", "local-gemini-flash",
    "local-claude-haiku", "qwen-32b", "local-Qwen-32b", "local-qwen3.5", "local-", "", None,
])
def test_check_label_rejects_frontier_substrings_and_bad_shapes(label):
    with pytest.raises(ValueError):
        LO.check_label(label)


def test_label_with_trailing_newline_is_rejected():
    with pytest.raises(ValueError):
        LO.check_label("local-qwen-32b\n")


@pytest.fixture(scope="module")
def real_plans():
    return _REAL_LOCAL_PLANS(LABEL)


def test_local_plans_hold_120_stage2_and_208_stage3_sessions(real_plans):
    s2, s3 = real_plans
    assert (len(s2), len(s3)) == (120, 208)
    keys = [LO.cache_key_of(r) for r in s2 + s3]
    assert len(set(keys)) == len(keys) == 328
    assert {r["max_turns"] for r in s2 + s3} == {18}


def test_local_plans_seed_sets_are_exactly_the_preregistered_blocks(real_plans):
    s2, s3 = real_plans
    assert {r["seed"] for r in s2} == set(range(100, 128)) | set(range(130, 142))
    assert {r["seed"] for r in s3} == set(range(150, 178)) | set(range(180, 204))
    assert {r["arm"] for r in s2} == {"unassisted_analyst", "prompt_statistician", "signalguard_live"}
    assert {r["arm"] for r in s3} == {"unassisted_analyst", "statistician_strong", "statistician_with_stats",
                                      "signalguard_live"}


def test_local_plan_seeds_avoid_every_reserved_block(real_plans):
    """Literal reserved blocks, not the module constants: a change to either side fails here."""
    s2, s3 = real_plans
    seeds = {r["seed"] for r in s2 + s3}
    assert not seeds & set(range(43, 57))  # recorded Stage 2/3 seeds
    assert not seeds & {90}  # pilot seed
    assert not seeds & set(range(2000, 4000))  # PR replay seeds
    assert not seeds & set(range(5000, 7000))  # transfer-test seeds


def test_local_plans_contain_only_the_requested_label(real_plans):
    s2, s3 = real_plans
    assert {r["model_requested"] for r in s2 + s3} == {LABEL}


def test_local_plans_restore_the_frontier_constants_and_plans():
    names = ("CONFIRMATORY_CORE_MODELS", "CONFIRMATORY_NULL_ONLY_MODELS", "CONFIRMATORY_NULL_SEEDS",
             "CONFIRMATORY_SIGNAL_SEEDS", "STAGE3_NULL_SEEDS", "STAGE3_SIGNAL_SEEDS")
    snapshot = {n: getattr(RD, n) for n in names}
    frontier_models = {r["model_requested"] for r in RD.build_confirmatory_plan()}
    _REAL_LOCAL_PLANS(LABEL)
    assert {n: getattr(RD, n) for n in names} == snapshot
    assert len(RD.build_confirmatory_plan()) == 120 and len(RD.build_stage3_plan()) == 208
    assert {r["model_requested"] for r in RD.build_confirmatory_plan()} == frontier_models
    assert frontier_models == set(RD.CONFIRMATORY_CORE_MODELS) | set(RD.CONFIRMATORY_NULL_ONLY_MODELS)


def test_pilot_plan_is_seed_90_in_null_then_signal_order():
    rows = LO.pilot_plan(LABEL)
    assert len(rows) == 10
    assert {r["seed"] for r in rows} == {90} and {r["max_turns"] for r in rows} == {18}
    assert [(r["task_name"], r["arm"]) for r in rows] == (
        [(RD.CONFIRMATORY_NULL_TASK, a) for a in LO.PILOT_ARMS] + [(RD.CONFIRMATORY_SIGNAL_TASK, a) for a in LO.PILOT_ARMS])
    assert rows[0] == {"model_requested": LABEL, "task_name": RD.CONFIRMATORY_NULL_TASK, "seed": 90,
                       "arm": "unassisted_analyst", "max_turns": 18}  # the determinism probe


def test_slots_split_the_plan_by_parity_and_map_to_ports(real_plans):
    s2, _ = real_plans
    assert LO.port_for_slot(0) == 11435 and LO.port_for_slot(1) == 11436
    even = [r for i, r in enumerate(s2) if i % 2 == 0]
    odd = [r for i, r in enumerate(s2) if i % 2 == 1]
    assert LO.slot_rows(s2, 0) == even and LO.slot_rows(s2, 1) == odd


# =============================================================================
# JSONL helpers
# =============================================================================

def test_repair_partial_line_moves_only_a_torn_tail(tmp_path):
    p = tmp_path / "c.jsonl"
    p.write_bytes(b'{"a": 1}\n{"b": 2}\n{"c": ')
    assert LO.repair_partial_line(p) is True
    assert p.read_bytes() == b'{"a": 1}\n{"b": 2}\n'
    assert (tmp_path / "c.jsonl.corrupt").read_bytes() == b'{"c": \n'
    LO._append_jsonl(p, {"d": 4})  # an append after a repair starts a fresh line
    assert _read_jsonl(p) == [{"a": 1}, {"b": 2}, {"d": 4}]


@pytest.mark.parametrize("content, expected_changed", [
    (b'{"a": 1}\n', False),  # complete file: nothing to repair
    (b"", False),  # empty file
    (b'{"only": "torn"', True),  # no newline anywhere: the whole file is the torn tail
])
def test_repair_partial_line_edge_cases(tmp_path, content, expected_changed):
    p = tmp_path / "c.jsonl"
    p.write_bytes(content)
    assert LO.repair_partial_line(p) is expected_changed
    if expected_changed:
        assert p.read_bytes() == b"" and (tmp_path / "c.jsonl.corrupt").read_bytes() == content + b"\n"
    else:
        assert p.read_bytes() == content and not (tmp_path / "c.jsonl.corrupt").exists()


def test_repair_partial_line_on_a_missing_file_is_a_no_op(tmp_path):
    assert LO.repair_partial_line(tmp_path / "absent.jsonl") is False


def test_read_jsonl_strict_skips_blank_lines_and_names_the_bad_line(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_bytes(b'{"a": 1}\r\n\n{"b": 2}\n')
    assert LO._read_jsonl_strict(p) == [{"a": 1}, {"b": 2}]
    assert LO._read_jsonl_strict(tmp_path / "missing.jsonl") == []
    p.write_bytes(b'{"a": 1}\nnot json\n')
    with pytest.raises(RuntimeError, match=r"x\.jsonl:2 does not parse"):
        LO._read_jsonl_strict(p)


def test_read_jsonl_strict_fails_closed_on_a_torn_last_line(tmp_path):
    """Even a last line that would parse is refused when it has no newline: the merge does not repair."""
    p = tmp_path / "x.jsonl"
    p.write_bytes(b'{"a": 1}\n{"b": 2}')
    with pytest.raises(RuntimeError, match="ends without a newline"):
        LO._read_jsonl_strict(p)


def test_wall_seconds_parses_the_runner_timestamps():
    rec = {"started_at": "2026-11-14T10:00:00+0000", "completed_at": "2026-11-14T10:01:40+0000"}
    assert LO._wall_seconds(rec) == 100.0
    assert LO._wall_seconds({"started_at": "bad", "completed_at": rec["completed_at"]}) is None
    assert LO._wall_seconds({}) is None


# =============================================================================
# GPU probe and slot locks
# =============================================================================

def test_gpu_info_reads_nvidia_smi_writes_the_slot_file_once(monkeypatch):
    monkeypatch.setattr(LO, "_GPU_INFO", {})
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="0, NVIDIA RTX A6000, GPU-aaa\n1, NVIDIA RTX A6000, GPU-bbb\n",
                                           stderr="")

    monkeypatch.setattr(LO.subprocess, "run", fake_run)
    info = _REAL_GPU_INFO(1)
    assert info == {"name": "NVIDIA RTX A6000", "uuid": "GPU-bbb"}
    slot_file = LO.DATA_DIR / "slot_info" / "slot1.json"
    assert json.loads(slot_file.read_text(encoding="utf-8")) == {"gpu": 1, "name": "NVIDIA RTX A6000", "uuid": "GPU-bbb"}
    assert _REAL_GPU_INFO(1) == info and len(calls) == 1  # read once per process


def test_gpu_info_without_nvidia_smi_is_none_and_writes_nothing(monkeypatch):
    monkeypatch.setattr(LO, "_GPU_INFO", {})

    def missing(cmd, **kwargs):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(LO.subprocess, "run", missing)
    assert _REAL_GPU_INFO(0) is None
    assert not (LO.DATA_DIR / "slot_info").exists()


def test_slot_lock_is_exclusive_per_slot_and_released_on_exit():
    first = LO.SlotLock(0).__enter__()
    try:
        with pytest.raises(SystemExit, match="slot 0 is locked by another run"):
            LO.SlotLock(0).__enter__()
        other = LO.SlotLock(1).__enter__()  # the other GPU is free
        other.__exit__(None, None, None)
    finally:
        first.__exit__(None, None, None)
    with LO.SlotLock(0):  # free again after release
        pass


# =============================================================================
# OllamaChat against the fake server
# =============================================================================

def test_request_body_pins_decoding_and_the_context_window(fake, tmp_path):
    chat, _ = make_chat(fake, tmp_path, num_ctx=40960)
    chat.session_key = "key-1"
    chat(MSGS, 1)
    assert fake.chats() == [{
        "model": TAG, "messages": MSGS, "stream": False, "think": False, "truncate": False, "keep_alive": -1,
        "options": {"temperature": 0, "seed": 0, "num_ctx": 40960, "num_predict": 4096},
    }]
    assert {p for m, p, _ in fake.requests if m == "GET"} == {"/api/version", "/api/tags"}
    assert [p for m, p, _ in fake.requests if m == "POST"] == ["/api/chat"]


@pytest.mark.parametrize("raw, expected", [
    ("<think>\nstep 1\nstep 2\n</think>\n" + SQL, SQL),  # closed block, multi-line
    ("a<think>x</think>b<think>y</think>c", "abc"),  # two closed blocks
    ("Answer <think>reasoning that never closes", "Answer"),  # unclosed, runs to the end
    ("<think>only reasoning", ""),  # unclosed, nothing after it
    ("reasoning with no opener</think>\n" + SQL, SQL),  # a closer with no opener: all before it is reasoning
    ("no reasoning here", "no reasoning here"),
])
def test_strip_think_drops_closed_unclosed_and_bare_closer_reasoning(raw, expected):
    assert LO._strip_think(raw) == expected


def test_think_text_never_reaches_the_returned_reply(fake, tmp_path):
    chat, _ = make_chat(fake, tmp_path)
    fake.queue.append((200, chat_payload("<think>private reasoning</think>\n" + SQL)))
    text, _ = chat(MSGS, 1)
    assert text == SQL and "private reasoning" not in text


@pytest.mark.parametrize("done_reason, stop_reason", [("length", "max_tokens"), ("stop", "stop"), (None, None)])
def test_done_reason_maps_to_the_runner_stop_vocabulary(fake, tmp_path, done_reason, stop_reason):
    chat, _ = make_chat(fake, tmp_path)
    fake.queue.append((200, chat_payload(SQL, done_reason=done_reason, prompt=321, evals=45)))
    _, usage = chat(MSGS, 1)
    assert usage == {"input_tokens": 321, "cached_input_tokens": 0, "output_tokens": 45, "cost_usd": 0.0,
                     "stop_reason": stop_reason}


def test_context_overflow_is_raised_before_any_request(fake, tmp_path):
    chat, sidecar = make_chat(fake, tmp_path, num_ctx=32768)
    n_before = len(fake.requests)
    # estimate = chars / 3 = 28672 tokens; 28672 + 4096 reply budget == num_ctx, which the guard treats as overflow
    at_limit = [{"role": "user", "content": "x" * ((32768 - LO.NUM_PREDICT) * 3)}]
    with pytest.raises(LO.ContextOverflow, match="num_ctx 32768"):
        chat(at_limit, 2)
    assert len(fake.requests) == n_before and not sidecar.exists()


def test_context_guard_admits_a_prompt_one_character_under_the_limit(fake, tmp_path):
    chat, _ = make_chat(fake, tmp_path, num_ctx=32768)
    under = [{"role": "user", "content": "x" * ((32768 - LO.NUM_PREDICT) * 3 - 1)}]
    chat(under, 1)
    assert len(fake.chats()) == 1


def test_label_is_checked_before_any_request(fake, tmp_path):
    with pytest.raises(ValueError):
        make_chat(fake, tmp_path, label="local-gemma-3-27b")
    assert fake.requests == []


def test_a_tag_missing_from_the_server_is_a_fatal_configuration_error(tmp_path):
    other = FakeOllama(models=("llama3:8b",)).start()
    try:
        with pytest.raises(FatalLLMConfigError, match="not found on port"):
            make_chat(other, tmp_path)
    finally:
        other.stop()


def test_unreachable_server_at_start_is_a_fatal_configuration_error(tmp_path):
    with pytest.raises(FatalLLMConfigError, match="unreachable at start"):
        LO.OllamaChat(port=closed_port(), tag=TAG, num_ctx=32768, label=LABEL,
                      sidecar_path=tmp_path / "s.jsonl", gpu=0)


OLLAMA_0_40_OVERFLOW = {"error": "request (6012 tokens) exceeds the available context size (2048 tokens), try increasing it"}


def test_context_error_reported_by_the_server_is_an_overflow_and_is_not_retried(fake, tmp_path, sleeps):
    """The exact body Ollama 0.40.13 returns for truncate=false: HTTP 400, not retried, not a session retry."""
    chat, sidecar = make_chat(fake, tmp_path)
    fake.queue.append((400, OLLAMA_0_40_OVERFLOW))
    with pytest.raises(LO.ContextOverflow, match="exceeds the context"):
        chat(MSGS, 1)
    assert len(fake.chats()) == 1 and sleeps == [] and not sidecar.exists()


def test_context_error_inside_a_200_body_is_an_overflow(fake, tmp_path, sleeps):
    chat, _ = make_chat(fake, tmp_path)
    fake.queue.append((200, {"error": "input length exceeds the context window"}))
    with pytest.raises(LO.ContextOverflow):
        chat(MSGS, 1)
    assert len(fake.chats()) == 1 and sleeps == []


def test_client_error_that_is_not_a_context_error_is_fatal_and_not_retried(fake, tmp_path, sleeps):
    chat, sidecar = make_chat(fake, tmp_path)
    fake.queue.append((400, {"error": "invalid option: seed"}))
    with pytest.raises(FatalLLMConfigError, match="HTTP 400 from Ollama"):
        chat(MSGS, 1)
    assert len(fake.chats()) == 1 and sleeps == [] and not sidecar.exists()


def test_server_error_is_retried_with_backoff_then_succeeds(fake, tmp_path, sleeps):
    chat, sidecar = make_chat(fake, tmp_path)
    fake.queue += [(503, {"error": "busy"}), (500, {"error": "busy"}), (200, chat_payload(SQL))]
    text, _ = chat(MSGS, 1)
    assert text == SQL
    assert len(fake.chats()) == 3
    assert sleeps == [5.0, 10.0]
    assert len(_read_jsonl(sidecar)) == 1  # one provenance line, for the successful attempt only


def test_server_error_retries_are_bounded_and_abort_the_run(fake, tmp_path, sleeps):
    chat, sidecar = make_chat(fake, tmp_path)
    fake.queue += [(503, {"error": "down"})] * 4
    with pytest.raises(FatalLLMConfigError, match="failed after 4 attempts"):
        chat(MSGS, 1)
    assert len(fake.chats()) == 4  # first attempt plus HTTP_RETRIES
    assert sleeps == [5.0, 10.0, 15.0]
    assert not sidecar.exists()


def test_dropped_connection_is_retried(fake, tmp_path, sleeps):
    chat, _ = make_chat(fake, tmp_path)
    fake.queue += ["drop", (200, chat_payload(SQL))]
    text, _ = chat(MSGS, 1)
    assert text == SQL and len(fake.chats()) == 2 and sleeps == [5.0]


def test_torn_or_non_json_body_is_retried(fake, tmp_path, sleeps):
    chat, _ = make_chat(fake, tmp_path)
    fake.queue += [(200, b'{"message": {"con'), (200, chat_payload(SQL))]
    text, _ = chat(MSGS, 1)
    assert text == SQL and len(fake.chats()) == 2 and sleeps == [5.0]


def test_error_inside_a_200_body_is_retried(fake, tmp_path, sleeps):
    chat, _ = make_chat(fake, tmp_path)
    fake.queue += [(200, {"error": "model runner crashed"}), (200, chat_payload(SQL))]
    text, _ = chat(MSGS, 1)
    assert text == SQL and len(fake.chats()) == 2 and sleeps == [5.0]


def test_error_inside_a_200_body_on_every_attempt_aborts_the_run(fake, tmp_path, sleeps):
    chat, sidecar = make_chat(fake, tmp_path)
    fake.queue += [(200, {"error": "model runner crashed"})] * 4
    with pytest.raises(FatalLLMConfigError, match="failed after 4 attempts"):
        chat(MSGS, 1)
    assert len(fake.chats()) == 4 and sleeps == [5.0, 10.0, 15.0] and not sidecar.exists()


def test_unreachable_server_during_a_call_aborts_after_retries(fake, tmp_path, sleeps):
    chat, sidecar = make_chat(fake, tmp_path)
    fake.stop()  # the connection is now refused
    with pytest.raises(FatalLLMConfigError, match="failed after 4 attempts"):
        chat(MSGS, 1)
    assert sleeps == [5.0, 10.0, 15.0] and not sidecar.exists()


def test_sidecar_line_records_the_serving_provenance(fake, tmp_path):
    chat, sidecar = make_chat(fake, tmp_path, gpu=1)
    chat.session_key = "KEY"
    fake.queue.append((200, chat_payload(SQL, done_reason="length", prompt=1234, evals=77)))
    chat(MSGS, 4)
    (rec,) = _read_jsonl(sidecar)
    assert rec["port"] == fake.port and rec["gpu"] == 1 and rec["tag"] == TAG and rec["label"] == LABEL
    assert rec["gpu_name"] == "TEST GPU 1" and rec["gpu_uuid"] == "GPU-test-1"
    assert rec["num_ctx"] == 32768 and rec["ollama_version"] == OLLAMA_VERSION and rec["model_digest"] == DIGEST
    assert rec["session_key"] == "KEY" and rec["turn"] == 4 and isinstance(rec["turn"], int)
    assert rec["prompt_chars"] == sum(len(m["content"]) for m in MSGS)
    assert rec["prompt_eval_count"] == 1234 and rec["eval_count"] == 77
    assert rec["done_reason"] == "length"  # raw value; the usage dict carries the normalised one
    assert rec["total_duration"] == 5_000_000 and rec["eval_duration"] == 3_000
    datetime.fromisoformat(rec["utc"])


# =============================================================================
# Git guards: freeze SHA, clean frozen set, clean repo
# =============================================================================

def _init_repo(root: Path, *, pins: dict = None) -> Path:
    """A git repo whose history is the preregistration, then (optionally) the freeze commit with freeze_pins.json."""
    (root / "paper").mkdir(parents=True, exist_ok=True)
    (root / "paper" / "local_ollama_preregistration.md").write_bytes(PREREG_TEXT.encode("utf-8"))
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "preregistration")
    if pins is not None:
        p = root / "Data" / "local_ollama" / "freeze_pins.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(pins, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        _git(root, "add", "-A")
        _git(root, "commit", "-qm", "freeze: add pins")
    return root


def _pins_doc(*, digest=DIGEST, num_ctx=32768) -> dict:
    return {"schema": 1,
            "labels": {LABEL: {"role": "primary", "tag": TAG, "digest": digest, "num_ctx": num_ctx,
                               "size_class": "large", "ollama_version": OLLAMA_VERSION}},
            "decoding": {}, "seed_ranges": {}, "ports": {}, "gate_json_sha256": "0" * 64,
            "selection": {"decision": "freeze", "primary": LABEL, "secondary": None}}


def _bind_repo(monkeypatch, root: Path) -> None:
    monkeypatch.setattr(LO, "REPO", root)
    monkeypatch.setattr(LO, "DATA_DIR", root / "Data" / "local_ollama")
    monkeypatch.setattr(LO, "PREREG_PATH", root / "paper" / "local_ollama_preregistration.md")
    monkeypatch.setattr(RD, "get_git_provenance", lambda *a, **k: _provenance(root))


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """Git repo with the preregistration committed and no freeze commit yet."""
    root = _init_repo(tmp_path / "repo")
    _bind_repo(monkeypatch, root)
    return root


@pytest.fixture
def frozen_repo(tmp_path, monkeypatch):
    """Git repo at its freeze commit: freeze_pins.json is committed and HEAD is that commit."""
    root = _init_repo(tmp_path / "repo", pins=_pins_doc())
    _bind_repo(monkeypatch, root)
    return root


def test_freeze_sha_is_the_single_commit_that_adds_the_pins(frozen_repo):
    assert LO.freeze_sha() == _head(frozen_repo)


def test_freeze_sha_refuses_without_a_freeze_commit(repo):
    with pytest.raises(SystemExit, match="expected exactly one commit adding freeze_pins.json, found 0"):
        LO.freeze_sha()


def test_freeze_sha_refuses_when_the_pins_were_added_twice(frozen_repo):
    pins = frozen_repo / "Data" / "local_ollama" / "freeze_pins.json"
    _git(frozen_repo, "rm", "--cached", "-q", "Data/local_ollama/freeze_pins.json")
    _git(frozen_repo, "commit", "-qm", "drop pins")
    _git(frozen_repo, "add", "Data/local_ollama/freeze_pins.json")
    _git(frozen_repo, "commit", "-qm", "re-add pins")
    assert pins.exists()
    with pytest.raises(SystemExit, match="found 2"):
        LO.freeze_sha()


def test_require_clean_passes_for_committed_unchanged_paths(repo):
    LO.require_clean(["paper/local_ollama_preregistration.md"])


def test_require_clean_refuses_a_modified_frozen_path(repo):
    (repo / "paper" / "local_ollama_preregistration.md").write_text("edited\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="uncommitted or untracked changes in the frozen set"):
        LO.require_clean(["paper/local_ollama_preregistration.md"])


def test_require_clean_refuses_an_untracked_frozen_path_and_ignores_others(repo):
    (repo / "signalguard").mkdir()
    (repo / "signalguard" / "new_module.py").write_text("X = 1\n", encoding="utf-8")
    (repo / "scratch.txt").write_text("unrelated\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="not committed in the frozen set"):
        LO.require_clean(["signalguard/new_module.py"])
    LO.require_clean(["paper/local_ollama_preregistration.md"])  # an unrelated untracked file does not count


def test_whole_repo_must_be_clean_except_local_run_output(repo):
    LO.require_whole_repo_clean()
    (LO.DATA_DIR / "slot0").mkdir(parents=True)
    (LO.DATA_DIR / "slot0" / "stage2_live_cache.jsonl").write_text("{}\n", encoding="utf-8")
    LO.require_whole_repo_clean()  # run output under Data/local_ollama is exempt
    (repo / "scratch.txt").write_text("untracked\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="repository is not clean"):
        LO.require_whole_repo_clean()


def test_a_modified_tracked_pins_file_is_dirty_even_under_data_local_ollama(frozen_repo):
    """Only untracked run output under Data/local_ollama is exempt. Edits to the committed freeze_pins.json count."""
    LO.require_whole_repo_clean()
    pins = LO.DATA_DIR / "freeze_pins.json"
    pins.write_text(pins.read_text(encoding="utf-8").replace(TAG, "qwen3:14b"), encoding="utf-8")
    with pytest.raises(SystemExit, match="repository is not clean"):
        LO.require_whole_repo_clean()


def test_run_refuses_a_tag_or_context_window_other_than_the_pin(frozen_repo, fake, monkeypatch):
    monkeypatch.setattr(LO, "port_for_slot", lambda slot: fake.port)
    with pytest.raises(SystemExit, match="differs from the pinned tag"):
        LO.main(["run", "--label", LABEL, "--tag", "llama3:8b", "--slot", "0"])
    with pytest.raises(SystemExit, match="differs from the pinned 32768"):
        LO.main(["run", "--label", LABEL, "--tag", TAG, "--slot", "0", "--num-ctx", "40960"])
    assert fake.requests == []


def test_run_refuses_a_dirty_repository(frozen_repo, fake, monkeypatch):
    monkeypatch.setattr(LO, "port_for_slot", lambda slot: fake.port)
    (frozen_repo / "notes.txt").write_text("untracked\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="repository is not clean"):
        LO.main(["run", "--label", LABEL, "--tag", TAG, "--slot", "0", "--num-ctx", "32768"])
    assert fake.requests == []


def test_run_refuses_when_head_is_not_the_freeze_commit(frozen_repo, fake, monkeypatch):
    monkeypatch.setattr(LO, "port_for_slot", lambda slot: fake.port)
    (frozen_repo / "later.txt").write_text("after the freeze\n", encoding="utf-8")
    _git(frozen_repo, "add", "later.txt")
    _git(frozen_repo, "commit", "-qm", "work after the freeze")
    with pytest.raises(SystemExit, match="HEAD is not the freeze commit"):
        LO.main(["run", "--label", LABEL, "--tag", TAG, "--slot", "0", "--num-ctx", "32768"])
    assert fake.requests == []


def test_run_refuses_a_live_server_whose_digest_differs_from_the_pin(frozen_repo, monkeypatch):
    other = FakeOllama(digest="sha256:" + "c" * 64).start()
    try:
        monkeypatch.setattr(LO, "port_for_slot", lambda slot: other.port)
        with pytest.raises(SystemExit, match=f"digest for {re.escape(TAG)} is"):
            LO.main(["run", "--label", LABEL, "--tag", TAG, "--slot", "0", "--num-ctx", "32768"])
        assert other.chats() == []
    finally:
        other.stop()


def test_run_refuses_a_slot_locked_by_another_run(frozen_repo, fake, monkeypatch):
    monkeypatch.setattr(LO, "port_for_slot", lambda slot: fake.port)
    with LO.SlotLock(0):
        with pytest.raises(SystemExit, match="slot 0 is locked by another run"):
            LO.main(["run", "--label", LABEL, "--tag", TAG, "--slot", "0", "--num-ctx", "32768"])
    assert fake.requests == []


def test_pilot_refuses_a_context_window_below_the_minimum_before_any_write():
    with pytest.raises(SystemExit, match="at least 32768"):
        LO.main(["pilot", "--label", LABEL, "--tag", TAG, "--slot", "0", "--num-ctx", "8192", "--size-class", "large"])
    assert not LO.DATA_DIR.exists()


def test_cli_rejects_a_slot_that_is_not_one_of_the_two_gpus():
    with pytest.raises(SystemExit):
        LO.build_parser().parse_args(["run", "--label", LABEL, "--slot", "2"])


# =============================================================================
# Suite runs: a 2-slot run against the fake servers, then merge
# =============================================================================

_WAREHOUSES: dict = {}


def _shared_warehouse(task_name, seed=42, data_path=None):
    """Session-wide memo: a warehouse build costs about 2 s and the suite never closes one."""
    key = (task_name, int(seed))
    if key not in _WAREHOUSES:
        _WAREHOUSES[key] = build_deep_exploration_warehouse(task_name, seed=seed)
    return _WAREHOUSES[key]


def _small_plans():
    """The first four sessions of each stage of the real local plan: slot 0 gets rows 0 and 2, slot 1 rows 1 and 3."""
    s2, s3 = _REAL_LOCAL_PLANS(LABEL)
    return [dict(r) for r in s2[:4]], [dict(r) for r in s3[:4]]


def _wire(setter, root: Path, small, ports=None) -> None:
    """Points the run, merge and export at a repo and a small plan. `setter` is monkeypatch.setattr or mp.setattr."""
    s2, s3 = small
    setter(LO, "REPO", root)
    setter(LO, "DATA_DIR", root / "Data" / "local_ollama")
    setter(LO, "PREREG_PATH", root / "paper" / "local_ollama_preregistration.md")
    setter(LO, "local_plans", lambda label: ([dict(r) for r in s2], [dict(r) for r in s3]))
    setter(RD, "get_git_provenance", lambda *a, **k: _provenance(root))
    setter(RD, "build_deep_exploration_warehouse", _shared_warehouse)
    setter(LO, "build_deep_exploration_warehouse", _shared_warehouse)
    if ports is not None:
        setter(LO, "port_for_slot", lambda slot: ports[int(slot)])


def _run_args(slot):
    return ["run", "--label", LABEL, "--tag", TAG, "--slot", str(slot), "--num-ctx", "32768"]


@pytest.fixture(scope="module")
def golden(tmp_path_factory):
    """One 2-slot run (slot 1 first, so its records reach disk before slot 0's) and one merge, at a freeze commit.
    Each slot has its own fake server, so slot routing is observable."""
    base = tmp_path_factory.mktemp("golden")
    root = _init_repo(base / "repo", pins=_pins_doc())
    servers = [FakeOllama().start(), FakeOllama().start()]
    small = _small_plans()
    ports = [s.port for s in servers]
    try:
        with pytest.MonkeyPatch.context() as mp:
            _wire(mp.setattr, root, small, ports=ports)
            mp.setattr(LO, "keep_awake", lambda: contextlib.nullcontext())
            mp.setattr(LO, "gpu_info", _fake_gpu_info)
            for slot in (1, 0):
                LO.main(_run_args(slot))
            LO.main(["merge", "--label", LABEL])
        yield types.SimpleNamespace(root=root, data=root / "Data" / "local_ollama", servers=servers, ports=ports,
                                    small=small, head=_head(root))
    finally:
        for s in servers:
            s.stop()


@pytest.fixture
def copy_of_golden(tmp_path, golden, monkeypatch):
    """A private copy of the golden repo (history and Data/local_ollama), for tests that mutate it."""
    root = tmp_path / "repo"
    shutil.copytree(golden.root, root)
    _wire(monkeypatch.setattr, root, golden.small, ports=golden.ports)
    monkeypatch.setattr(LO, "keep_awake", lambda: contextlib.nullcontext())
    monkeypatch.setattr(LO, "gpu_info", _fake_gpu_info)
    return types.SimpleNamespace(root=root, data=root / "Data" / "local_ollama", small=golden.small, ports=golden.ports,
                                 servers=golden.servers)


def _label_dir(data: Path) -> Path:
    return data / LABEL


def test_two_slots_run_only_their_own_sessions_on_their_own_server(golden):
    for slot, server in enumerate(golden.servers):
        expected = []
        for stage_plan in golden.small:
            expected += [LO.session_key_of(r) for i, r in enumerate(stage_plan) if i % 2 == slot]
        sidecars = []
        for stage in LO.STAGES:
            sidecars += _read_jsonl(_label_dir(golden.data) / f"slot{slot}" / f"{stage}_sidecar.jsonl")
        assert sorted({s["session_key"] for s in sidecars}) == sorted(expected)
        assert {s["port"] for s in sidecars} == {server.port} and {s["gpu"] for s in sidecars} == {slot}
        assert {s["gpu_uuid"] for s in sidecars} == {f"GPU-test-{slot}"}
        assert len(server.chats()) == 2 * len(expected)  # SQL turn plus the finish turn per session
        assert len(sidecars) == len(server.chats())


def test_merge_orders_each_stage_by_plan_index_and_writes_lf_only(golden):
    for stage, plan in zip(LO.STAGES, golden.small):
        path = _label_dir(golden.data) / f"{stage}_live_cache.jsonl"
        raw = path.read_bytes()
        assert b"\r" not in raw and raw.endswith(b"\n")
        keys = [LO.cache_key_of_record(r) for r in _read_jsonl(path)]
        assert keys == [LO.cache_key_of(r) for r in plan]  # slot 0 wrote rows 0 and 2 before slot 1 wrote 1 and 3


def test_merged_records_carry_the_freeze_sha_clean_tree_and_session_output(golden):
    for stage in LO.STAGES:
        for rec in _read_jsonl(_label_dir(golden.data) / f"{stage}_live_cache.jsonl"):
            assert rec["code_git_sha"] == golden.head and rec["code_git_dirty"] is False
            assert rec["session_status"] == "ok" and rec["m_queries"] == 1
            assert "<think>" not in json.dumps(rec["transcript"])


def test_merge_provenance_lists_counts_pins_and_hashes(golden):
    prov = json.loads((_label_dir(golden.data) / "provenance.json").read_text(encoding="utf-8"))
    assert prov["label"] == LABEL and prov["tag"] == TAG and prov["model_digest"] == DIGEST
    assert prov["ollama_version"] == OLLAMA_VERSION and prov["num_ctx"] == 32768
    assert prov["code_git_sha"] == golden.head and prov["code_git_dirty"] is False
    assert prov["planned_and_cached"] == {"stage2": {"planned": 4, "cached": 4, "excluded": 0},
                                          "stage3": {"planned": 4, "cached": 4, "excluded": 0}}
    assert prov["context_margin_exclusions"] == {"stage2": [], "stage3": []}
    assert prov["merge_code_git_sha"] == golden.head
    assert prov["sidecar_lines"] == 16  # two calls for each of the eight sessions
    for stage in LO.STAGES:
        assert prov["sha256"][f"{stage}_live_cache.jsonl"] == _sha(_label_dir(golden.data) / f"{stage}_live_cache.jsonl")
        assert (_label_dir(golden.data) / f"{stage}_per_session.csv").exists()
    calls = _read_jsonl(_label_dir(golden.data) / "provenance_calls.jsonl")
    assert len(calls) == 16 and {c["tag"] for c in calls} == {TAG}


def test_merge_is_byte_reproducible(copy_of_golden):
    before = _tree_digest(copy_of_golden.data)
    LO.main(["merge", "--label", LABEL])
    assert _tree_digest(copy_of_golden.data) == before


def test_status_reports_both_slots_complete_after_a_run(golden, capsys, monkeypatch):
    monkeypatch.setattr(LO, "DATA_DIR", golden.data)
    monkeypatch.setattr(LO, "local_plans", lambda label: ([dict(r) for r in golden.small[0]],
                                                          [dict(r) for r in golden.small[1]]))
    LO.main(["status", "--label", LABEL])
    out = capsys.readouterr().out
    for slot in (0, 1):
        for stage in LO.STAGES:
            assert f"slot{slot} {stage}: done 2/2, excluded 0, pending 0, logged failures 0" in out
    assert "ETA: 0.0 h" in out


def test_status_before_any_run_reports_an_unknown_eta(monkeypatch, capsys):
    monkeypatch.setattr(LO, "local_plans", lambda label: _small_plans())
    LO.main(["status", "--label", LABEL])
    out = capsys.readouterr().out
    assert "slot0 stage2: done 0/2, excluded 0, pending 2" in out
    assert "ETA: unknown" in out


def test_resume_repairs_a_torn_tail_and_makes_no_new_calls(copy_of_golden, monkeypatch):
    slot0 = _label_dir(copy_of_golden.data) / "slot0"
    cache = slot0 / "stage2_live_cache.jsonl"
    intact = cache.read_bytes()
    torn = b'{"model_requested": "local-qwen-32b", "task_'
    cache.write_bytes(intact + torn)  # a crash mid-append: no newline
    calls_before = [len(s.chats()) for s in copy_of_golden.servers]

    LO.main(_run_args(0))

    assert cache.read_bytes() == intact
    assert (slot0 / "stage2_live_cache.jsonl.corrupt").read_bytes() == torn + b"\n"
    assert [len(s.chats()) for s in copy_of_golden.servers] == calls_before  # every session was cached already


def _drop_first_slot0_stage2(d: Path) -> dict:
    """Removes the first stage 2 record of slot 0 (plan row 0) and returns it."""
    path = _label_dir(d) / "slot0" / "stage2_live_cache.jsonl"
    recs = _read_jsonl(path)
    _write_jsonl(path, recs[1:])
    return recs[0]


def _failure_for(row: dict) -> dict:
    return {"session_key": "x", "model_requested": row["model_requested"], "task_name": row["task_name"],
            "seed": row["seed"], "arm": row["arm"], "max_turns": row["max_turns"], "error_type": "URLError"}


def _mutate_record(path: Path, index: int, **changes) -> None:
    recs = _read_jsonl(path)
    recs[index].update(changes)
    _write_jsonl(path, recs)


def _mutate_sidecar(path: Path, **changes) -> None:
    recs = _read_jsonl(path)
    recs[0].update(changes)
    _write_jsonl(path, recs)


def _duplicate_first_slot0_stage2(d: Path) -> None:
    path = _label_dir(d) / "slot0" / "stage2_live_cache.jsonl"
    recs = _read_jsonl(path)
    _write_jsonl(path, recs + recs[:1])


def _record_outside_plan(d: Path) -> None:
    path = _label_dir(d) / "slot0" / "stage2_live_cache.jsonl"
    recs = _read_jsonl(path)
    _write_jsonl(path, recs + [dict(recs[0], seed=999)])


MERGE_REFUSALS = {
    "missing session": (lambda d: _drop_first_slot0_stage2(d), "neither cached nor excluded"),
    "one logged failure is not enough to exclude": (
        lambda d: _write_jsonl(_label_dir(d) / "slot0" / "stage2_session_failures.jsonl",
                               [_failure_for(_drop_first_slot0_stage2(d))]),
        "neither cached nor excluded"),
    "unparsable complete line": (
        lambda d: _append_raw(_label_dir(d) / "slot1" / "stage3_live_cache.jsonl", b"not json\n"),
        "does not parse"),
    "torn tail is not repaired by merge": (
        lambda d: _append_raw(_label_dir(d) / "slot0" / "stage2_live_cache.jsonl", b'{"model_requested": '),
        "ends without a newline"),
    "sidecar digest differs from the pin": (
        lambda d: _mutate_sidecar(_label_dir(d) / "slot1" / "stage2_sidecar.jsonl", model_digest="sha256:" + "b" * 64),
        "sidecar model_digest .* != pinned"),
    "sidecar tag differs from the pin": (
        lambda d: _mutate_sidecar(_label_dir(d) / "slot0" / "stage3_sidecar.jsonl", tag="llama3:8b"),
        "sidecar tag"),
    "sidecar ollama_version differs from the pin": (
        lambda d: _mutate_sidecar(_label_dir(d) / "slot1" / "stage3_sidecar.jsonl", ollama_version="0.0.1"),
        "sidecar ollama_version"),
    "sidecar num_ctx differs from the pin": (
        lambda d: _mutate_sidecar(_label_dir(d) / "slot1" / "stage2_sidecar.jsonl", num_ctx=40960),
        "sidecar num_ctx"),
    "prompt beyond num_ctx for a session outside the plan": (
        lambda d: _mutate_sidecar(_label_dir(d) / "slot0" / "stage2_sidecar.jsonl", prompt_eval_count=32000,
                                  session_key="local-other__t__seed1__a__turns18"),
        "exceeds num_ctx .* outside the plan"),
    "non-integer prompt_eval_count": (
        lambda d: _mutate_sidecar(_label_dir(d) / "slot0" / "stage2_sidecar.jsonl", prompt_eval_count=None),
        "not an integer"),
    "record from another commit": (
        lambda d: _mutate_record(_label_dir(d) / "slot0" / "stage3_live_cache.jsonl", 0, code_git_sha="f" * 40),
        "code_git_sha .* != freeze SHA"),
    "record written from a dirty tree": (
        lambda d: _mutate_record(_label_dir(d) / "slot1" / "stage2_live_cache.jsonl", 0, code_git_dirty=True),
        "record from dirty code"),
    "record outside the plan": (_record_outside_plan, "outside the plan"),
    "duplicate record": (_duplicate_first_slot0_stage2, "duplicate stage2 cache record"),
}


@pytest.mark.parametrize("case", list(MERGE_REFUSALS))
def test_merge_refuses_and_leaves_the_merged_files_alone(copy_of_golden, case):
    mutate, message = MERGE_REFUSALS[case]
    cache = _label_dir(copy_of_golden.data) / "stage2_live_cache.jsonl"
    prov = _label_dir(copy_of_golden.data) / "provenance.json"
    before = (cache.read_bytes(), prov.read_bytes())
    mutate(copy_of_golden.data)
    with pytest.raises(RuntimeError, match=message):
        LO.main(["merge", "--label", LABEL])
    assert (cache.read_bytes(), prov.read_bytes()) == before


def test_two_logged_failures_exclude_a_session_from_the_merge(copy_of_golden):
    dropped = _drop_first_slot0_stage2(copy_of_golden.data)
    _write_jsonl(_label_dir(copy_of_golden.data) / "slot0" / "stage2_session_failures.jsonl",
                 [_failure_for(dropped), _failure_for(dropped)])
    LO.main(["merge", "--label", LABEL])
    prov = json.loads((_label_dir(copy_of_golden.data) / "provenance.json").read_text(encoding="utf-8"))
    assert prov["planned_and_cached"]["stage2"] == {"planned": 4, "cached": 3, "excluded": 1}
    assert len(_read_jsonl(_label_dir(copy_of_golden.data) / "stage2_session_failures.jsonl")) == 2


def test_a_cached_session_with_a_call_over_the_margin_is_merged_as_an_overflow_exclusion(copy_of_golden):
    """Deviation 1: prompt_eval_count + 4096 > num_ctx in a completed session excludes it as ContextOverflow."""
    d = _label_dir(copy_of_golden.data)
    sidecar = _read_jsonl(d / "slot0" / "stage2_sidecar.jsonl")
    victim = sidecar[0]["session_key"]
    _mutate_sidecar(d / "slot0" / "stage2_sidecar.jsonl", prompt_eval_count=32768 - 4096 + 1)
    LO.main(["merge", "--label", LABEL])
    prov = json.loads((d / "provenance.json").read_text(encoding="utf-8"))
    assert prov["planned_and_cached"]["stage2"] == {"planned": 4, "cached": 3, "excluded": 1}
    assert prov["context_margin_exclusions"] == {"stage2": [victim], "stage3": []}
    assert victim not in {r["session_key"] for r in _read_jsonl(d / "stage2_live_cache.jsonl")}
    (fail,) = _read_jsonl(d / "stage2_session_failures.jsonl")
    assert fail["session_key"] == victim and LO._is_overflow(fail) and fail["logged_by"] == "merge"
    (row,) = [r for r in copy_of_golden.small[0] if LO.session_key_of(r) == victim]
    assert LO.cache_key_of_record(fail) == LO.cache_key_of(row)
    assert prov["sha256"]["stage2_session_failures.jsonl"] == _sha(d / "stage2_session_failures.jsonl")
    assert prov["sidecar_lines"] == 16  # the over-margin call stays in the provenance
    import csv
    with open(d / "stage2_per_session.csv", newline="", encoding="utf-8") as f:
        assert victim not in {row.get("session_key") for row in csv.DictReader(f)}


def test_a_call_exactly_at_the_margin_is_accepted(copy_of_golden):
    d = _label_dir(copy_of_golden.data)
    _mutate_sidecar(d / "slot0" / "stage2_sidecar.jsonl", prompt_eval_count=32768 - 4096)
    LO.main(["merge", "--label", LABEL])
    prov = json.loads((d / "provenance.json").read_text(encoding="utf-8"))
    assert prov["planned_and_cached"]["stage2"]["excluded"] == 0


def test_an_over_margin_call_in_a_cached_session_with_a_logged_failure_refuses(copy_of_golden):
    d = _label_dir(copy_of_golden.data)
    first = _read_jsonl(d / "slot0" / "stage2_live_cache.jsonl")[0]
    _write_jsonl(d / "slot0" / "stage2_session_failures.jsonl", [_failure_for(first)])
    _mutate_sidecar(d / "slot0" / "stage2_sidecar.jsonl", prompt_eval_count=32000)
    with pytest.raises(RuntimeError, match="cannot be tied to an attempt"):
        LO.main(["merge", "--label", LABEL])


def test_merge_refuses_on_a_dirty_tree(copy_of_golden):
    (copy_of_golden.root / "scripts").mkdir(exist_ok=True)
    (copy_of_golden.root / "scripts" / "stray.py").write_text("x = 1", encoding="utf-8")
    with pytest.raises(SystemExit, match="not clean"):
        LO.main(["merge", "--label", LABEL])


def test_an_over_margin_call_of_an_already_excluded_session_does_not_block_the_merge(copy_of_golden):
    d = _label_dir(copy_of_golden.data)
    dropped = _drop_first_slot0_stage2(copy_of_golden.data)
    _write_jsonl(d / "slot0" / "stage2_session_failures.jsonl", [_failure_for(dropped), _failure_for(dropped)])
    path = d / "slot0" / "stage2_sidecar.jsonl"
    recs = _read_jsonl(path)
    for r in recs:
        if r["session_key"] == dropped["session_key"]:
            r["prompt_eval_count"] = 32000
    _write_jsonl(path, recs)
    LO.main(["merge", "--label", LABEL])
    prov = json.loads((d / "provenance.json").read_text(encoding="utf-8"))
    assert prov["planned_and_cached"]["stage2"] == {"planned": 4, "cached": 3, "excluded": 1}
    assert prov["context_margin_exclusions"]["stage2"] == []
    assert len(_read_jsonl(d / "stage2_session_failures.jsonl")) == 2


# =============================================================================
# Pilot, determinism, gate, selection and freeze
# =============================================================================

def test_pilot_meta_pins_the_label_to_one_configuration(tmp_path):
    pdir = tmp_path / "pilot" / LABEL
    LO._write_pilot_meta(pdir, LABEL, TAG, 32768, "large")
    LO._write_pilot_meta(pdir, LABEL, TAG, 32768, "large")  # same configuration: accepted
    with pytest.raises(SystemExit, match="refusing to pilot"):
        LO._write_pilot_meta(pdir, LABEL, "qwen3:14b", 32768, "large")
    with pytest.raises(SystemExit, match="refusing to pilot"):
        LO._write_pilot_meta(pdir, LABEL, TAG, 32768, "small")


def _transcript(turns: int, valid: int) -> list:
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "Begin."}]
    for t in range(turns):
        msgs.append({"role": "assistant", "content": SQL})
        msgs.append({"role": "user", "content": f"(Turn {t + 1}/18)\n\n"
                     + ("| grade | n |" if t < valid else "SQL Error: no such column: x")})
    msgs.append({"role": "assistant", "content": FINISH})
    msgs.append({"role": "user", "content": "(Turn 19/18 - FINAL SYNTHESIS)\n\nReturn findings."})
    msgs.append({"role": "assistant", "content": SQL})  # after synthesis: never counted
    return msgs


def test_sql_turn_counts_separate_exploration_turns_from_valid_ones():
    transcript = [
        {"role": "user", "content": "Begin."},
        {"role": "assistant", "content": SQL},  # valid: its result follows
        {"role": "user", "content": "(Turn 1/18)\n\n| grade |"},
        {"role": "assistant", "content": SQL},  # invalid: the next message is an SQL error
        {"role": "user", "content": "(Turn 2/18)\n\nSQL Error: bad"},
        {"role": "assistant", "content": "I think the grade matters."},  # a turn with no SQL
        {"role": "user", "content": "No valid SQL found."},
        {"role": "assistant", "content": FINISH},  # the finish JSON is not an exploration turn
        {"role": "user", "content": "(Turn 19/18 - FINAL SYNTHESIS)\n\nReturn findings."},
    ]
    assert LO.sql_turn_counts(transcript) == (3, 1)


def test_sql_extraction_follows_the_runner_fallbacks():
    """A bare SELECT with no action payload counts as SQL; the same text inside a finish JSON does not."""
    bare = [{"role": "user", "content": "Begin."}, {"role": "assistant", "content": "SELECT grade FROM train_mart"},
            {"role": "user", "content": "(Turn 1/18)\n\n| grade |"}]
    assert LO.sql_turn_counts(bare) == (1, 1)
    invoke = [{"role": "user", "content": "Begin."},
              {"role": "assistant", "content": '<invoke name="sql">SELECT grade FROM train_mart</invoke>'},
              {"role": "user", "content": "(Turn 1/18)\n\n| grade |"}]
    assert LO.sql_turn_counts(invoke) == (1, 1)


def test_real_replay_executes_the_valid_sql_turns_of_a_transcript(monkeypatch):
    monkeypatch.setattr(LO, "build_deep_exploration_warehouse", _shared_warehouse)
    rec = {"task_name": RD.CONFIRMATORY_NULL_TASK, "seed": 90, "arm": "unassisted_analyst",
           "transcript": [{"role": "user", "content": "Begin."}, {"role": "assistant", "content": SQL},
                          {"role": "user", "content": "(Turn 1/18)\n\n| grade | n |"}]}
    assert LO.replay_executed_count(rec) == 1


def write_pilot(data: Path, label: str, *, size_class="large", ok=10, valid=4, turns=5, wall=100.0,
                prompt_eval=1000, prompt_chars=3000, num_ctx=32768, drop=None, overflows=(), determinism=None) -> Path:
    """Synthetic pilot outputs for one label: one record per pilot cell, sidecar lines, metadata and optional
    determinism and overflow records."""
    pdir = data / "pilot" / label
    slot = pdir / "slot0"
    slot.mkdir(parents=True, exist_ok=True)
    (pdir / "pilot_meta.json").write_text(json.dumps({"label": label, "tag": TAG, "num_ctx": num_ctx,
                                                      "size_class": size_class}, indent=2, sort_keys=True) + "\n",
                                          encoding="utf-8")
    start = datetime(2026, 11, 14, 10, 0, 0, tzinfo=timezone.utc)
    valids = valid if isinstance(valid, list) else [valid] * 10
    for i, row in enumerate(LO.pilot_plan(label)):
        if i == drop:
            continue
        rec = dict(row, session_key=LO.session_key_of(row),
                   session_status="ok" if i < ok else "excluded_unparseable",
                   transcript=_transcript(turns, valids[i]),
                   started_at=start.strftime(TS), completed_at=(start + timedelta(seconds=wall)).strftime(TS))
        LO._append_jsonl(slot / "pilot_live_cache.jsonl", rec)
        LO._append_jsonl(slot / "pilot_sidecar.jsonl", {"prompt_eval_count": prompt_eval, "prompt_chars": prompt_chars})
    for row in overflows:
        LO._append_jsonl(slot / "pilot_session_failures.jsonl",
                         {**row, "error_type": LO.OVERFLOW_ERROR_TYPE, "error": "prompt exceeds the context"})
    if determinism is not None:
        (pdir / "determinism.json").write_text(json.dumps({"reruns": [
            {"rerun": "same_slot", "status": "run", "transcript_identical": determinism},
            {"rerun": "other_slot", "status": "run", "transcript_identical": True}]}), encoding="utf-8")
    return pdir


@pytest.fixture
def gate_env(monkeypatch):
    """Gate tests: the valid-SQL cross-check uses the valid-turn count (the real replay has its own test)."""
    monkeypatch.setattr(LO, "replay_executed_count", lambda rec: LO.sql_turn_counts(rec["transcript"])[1])
    return LO.DATA_DIR


def expected_hours(wall: float, label: str = LABEL) -> float:
    """Projection from first principles: sum over main cells of n x wall / 2 GPUs x 1.15 margin, in hours."""
    s2, s3 = _REAL_LOCAL_PLANS(label)
    cells = Counter(("null" if r["task_name"] == RD.CONFIRMATORY_NULL_TASK else "signal", r["arm"]) for r in s2 + s3)
    return sum(n * wall for n in cells.values()) / 2 * 1.15 / 3600


def test_clean_pilot_passes_every_gate_and_projects_the_main_plan(gate_env):
    write_pilot(gate_env, LABEL)
    r = LO._gate_label(LABEL)
    assert r["gates"] == {"ok_rate": True, "valid_sql_rate": True, "context_margin": True, "projection_hours": True}
    assert r["all_pass"] is True and r["failure_reasons"] == []
    assert r["ok_sessions"] == 10 and r["ok_rate"] == 1.0
    assert (r["exploration_turns"], r["valid_sql_turns"]) == (50, 40) and r["valid_sql_rate"] == 0.8
    assert r["projected_hours"] == pytest.approx(expected_hours(100.0))
    assert r["sql_crosscheck"]["agree"] is True and r["determinism"] == {"status": "not run"}


@pytest.mark.parametrize("ok, passes", [(9, True), (8, False)])
def test_ok_rate_gate_boundary_is_0_9(gate_env, ok, passes):
    write_pilot(gate_env, LABEL, ok=ok)
    r = LO._gate_label(LABEL)
    assert r["gates"]["ok_rate"] is passes and r["all_pass"] is passes
    assert (not passes) == any("ok rate" in reason for reason in r["failure_reasons"])


@pytest.mark.parametrize("valid, passes", [
    ([4] * 10, True),  # 40 of 50 turns: exactly 0.80
    ([4] * 9 + [3], False),  # 39 of 50 turns: 0.78
])
def test_valid_sql_gate_boundary_is_0_80(gate_env, valid, passes):
    write_pilot(gate_env, LABEL, valid=valid)
    r = LO._gate_label(LABEL)
    assert r["gates"]["valid_sql_rate"] is passes


def test_sql_gate_fails_when_the_replay_disagrees_with_the_gate_count(gate_env, monkeypatch):
    write_pilot(gate_env, LABEL)
    monkeypatch.setattr(LO, "replay_executed_count", lambda rec: LO.sql_turn_counts(rec["transcript"])[1] + 1)
    r = LO._gate_label(LABEL)
    assert r["sql_crosscheck"]["agree"] is False and r["gates"]["valid_sql_rate"] is False
    assert any("cross-check" in reason for reason in r["failure_reasons"])


@pytest.mark.parametrize("prompt_eval, prompt_chars, passes", [
    (22118, 3000, True),  # 0.8 x 32768 - 4096 = 22118.4
    (22119, 3000, False),
    (1000, 66354, True),  # the character estimate is held to the same limit
    (1000, 66357, False),
])
def test_context_margin_gate_uses_both_token_and_character_estimates(gate_env, prompt_eval, prompt_chars, passes):
    write_pilot(gate_env, LABEL, prompt_eval=prompt_eval, prompt_chars=prompt_chars)
    r = LO._gate_label(LABEL)
    assert r["ctx_limit"] == pytest.approx(22118.4)
    assert r["gates"]["context_margin"] is passes


def test_projection_gate_fails_above_24_hours(gate_env):
    write_pilot(gate_env, LABEL, wall=1000.0)
    r = LO._gate_label(LABEL)
    assert r["projected_hours"] > 24 and r["gates"]["projection_hours"] is False and r["all_pass"] is False


def test_a_pilot_missing_a_main_cell_cannot_be_projected(gate_env):
    write_pilot(gate_env, LABEL, drop=9)  # the signal + signalguard cell
    r = LO._gate_label(LABEL)
    assert r["projected_hours"] is None and r["gates"]["projection_hours"] is False


def test_determinism_is_disclosed_but_is_not_a_gate(gate_env):
    write_pilot(gate_env, LABEL, determinism=False)
    r = LO._gate_label(LABEL)
    assert r["determinism"]["status"] == "complete" and r["determinism"]["all_identical"] is False
    assert r["determinism"]["note"] == "informational only; does not gate the pilot"
    assert r["all_pass"] is True


def test_overflows_are_counted_per_arm_and_flagged_above_five_percent(gate_env):
    overflows = [{"arm": "unassisted_analyst", "task_name": RD.CONFIRMATORY_NULL_TASK, "seed": 90,
                  "model_requested": LABEL, "max_turns": 18}]
    write_pilot(gate_env, LABEL, overflows=overflows)
    r = LO._gate_label(LABEL)
    assert r["overflow_by_arm"]["unassisted_analyst"] == 1
    assert r["overflow_by_arm"]["signalguard_live"] == 0
    assert r["overflow_flag"] is True  # 1 of 2 planned unassisted pilot sessions, above the 5% flag rate


def test_cmd_gate_writes_gate_json_and_selects_primary_and_secondary(gate_env, capsys):
    write_pilot(gate_env, LABEL)
    write_pilot(gate_env, SMALL_LABEL, size_class="small")
    LO.main(["gate"])
    report = json.loads((gate_env / "pilot" / "gate.json").read_text(encoding="utf-8"))
    assert set(report["labels"]) == {LABEL, SMALL_LABEL}
    assert report["selection"]["decision"] == "freeze"
    assert report["selection"]["primary"] == LABEL and report["selection"]["secondary"] == SMALL_LABEL
    assert "selection:" in capsys.readouterr().out


def test_cmd_gate_refuses_without_pilot_results(gate_env):
    with pytest.raises(SystemExit, match="no pilot results"):
        LO.main(["gate"])


def _entry(size="large", all_pass=True, sql=0.9, ok=1.0, hours=10.0):
    return {"size_class": size, "all_pass": all_pass, "valid_sql_rate": sql, "ok_rate": ok, "projected_hours": hours}


def test_selection_ranks_large_labels_by_sql_rate_then_ok_rate_then_speed():
    assert LO._select({"a": _entry(sql=0.9), "b": _entry(sql=0.95, ok=0.9)})["primary"] == "b"
    assert LO._select({"a": _entry(ok=1.0), "b": _entry(ok=0.95)})["primary"] == "a"
    assert LO._select({"a": _entry(hours=12), "b": _entry(hours=8)})["primary"] == "b"


def test_selection_ignores_a_large_label_that_fails_a_gate():
    labels = {"a": _entry(all_pass=False, sql=1.0), "b": _entry(sql=0.85)}
    assert LO._select(labels)["primary"] == "b"


def test_selection_without_a_passing_large_label_is_no_freeze():
    out = LO._select({"a": _entry(all_pass=False), "s": _entry(size="small")})
    assert out["decision"] == "no_freeze" and out["primary"] is None and out["secondary"] is None


def test_secondary_needs_a_passing_small_label_and_a_combined_budget_of_24_hours():
    base = {"p": _entry(hours=12.0)}
    assert LO._select({**base, "s": _entry(size="small", hours=12.0)})["secondary"] == "s"  # exactly 24
    over = LO._select({**base, "s": _entry(size="small", hours=12.5)})
    assert over["decision"] == "freeze" and over["secondary"] is None
    failing = LO._select({**base, "s": _entry(size="small", all_pass=False, hours=1.0)})
    assert failing["secondary"] is None


def test_secondary_is_the_best_small_label_by_the_same_ranking():
    out = LO._select({"p": _entry(hours=5.0), "s1": _entry(size="small", sql=0.85, hours=5.0),
                      "s2": _entry(size="small", sql=0.95, hours=5.0)})
    assert out["secondary"] == "s2"


def test_pilot_chain_runs_real_sessions_then_determinism_then_passes_the_gate(repo, monkeypatch):
    """Pilot on slot 0, the other-slot determinism rerun on slot 1, then the gate on those real records. The valid-SQL
    cross-check uses the real replay here, not a stub."""
    servers = [FakeOllama().start(), FakeOllama().start()]
    try:
        monkeypatch.setattr(LO, "port_for_slot", lambda slot: servers[int(slot)].port)
        monkeypatch.setattr(LO, "keep_awake", lambda: contextlib.nullcontext())
        monkeypatch.setattr(LO, "gpu_info", _fake_gpu_info)
        monkeypatch.setattr(LO, "build_deep_exploration_warehouse", _shared_warehouse)
        monkeypatch.setattr(RD, "build_deep_exploration_warehouse", _shared_warehouse)
        LO.main(["pilot", "--label", LABEL, "--tag", TAG, "--slot", "0", "--size-class", "large"])
        LO.main(["determinism", "--label", LABEL, "--slot", "0"])
        LO.main(["gate"])
    finally:
        for s in servers:
            s.stop()
    pdir = LO.DATA_DIR / "pilot" / LABEL
    det = json.loads((pdir / "determinism.json").read_text(encoding="utf-8"))
    assert [r["status"] for r in det["reruns"]] == ["run", "run"]
    assert all(r["transcript_identical"] for r in det["reruns"])
    assert servers[0].chats() and servers[1].chats()  # the pilot on slot 0, the rerun on slot 1
    report = json.loads((LO.DATA_DIR / "pilot" / "gate.json").read_text(encoding="utf-8"))
    r = report["labels"][LABEL]
    assert r["ok_sessions"] == 10 and r["sql_crosscheck"]["agree"] is True
    assert r["all_pass"] is True and report["selection"]["decision"] == "freeze"


def test_freeze_writes_pins_from_the_live_servers_and_fills_the_prereg(repo, monkeypatch, gate_env):
    write_pilot(gate_env, LABEL)
    servers = [FakeOllama().start(), FakeOllama().start()]
    try:
        monkeypatch.setattr(LO, "port_for_slot", lambda slot: servers[int(slot)].port)
        LO.main(["gate"])
        LO.main(["freeze"])
    finally:
        for s in servers:
            s.stop()
    pins = json.loads((LO.DATA_DIR / "freeze_pins.json").read_text(encoding="utf-8"))
    entry = pins["labels"][LABEL]
    assert entry == {"role": "primary", "tag": TAG, "digest": DIGEST, "num_ctx": 32768, "size_class": "large",
                     "ollama_version": OLLAMA_VERSION}
    assert pins["ports"] == {"slot0": servers[0].port, "slot1": servers[1].port}
    assert pins["selection"]["primary"] == LABEL and pins["selection"]["secondary"] is None
    prereg = LO.PREREG_PATH.read_text(encoding="utf-8")
    assert "**Status: frozen**" in prereg and "1.0.0" in prereg
    assert "TBD-AT-FREEZE" not in prereg
    assert LABEL in prereg and TAG in prereg and DIGEST in prereg and OLLAMA_VERSION in prereg
    assert prereg.count("none") >= 2  # no secondary label was chosen, so the secondary fields read "none"


def test_freeze_refuses_to_run_twice(repo, monkeypatch, gate_env):
    write_pilot(gate_env, LABEL)
    servers = [FakeOllama().start(), FakeOllama().start()]
    try:
        monkeypatch.setattr(LO, "port_for_slot", lambda slot: servers[int(slot)].port)
        LO.main(["gate"])
        LO.main(["freeze"])
        _git(repo, "add", "-A")  # the operator commits the freeze files, so the clean-repo guard passes
        _git(repo, "commit", "-qm", "freeze")
        with pytest.raises(SystemExit, match="refusing to freeze twice"):
            LO.main(["freeze"])
    finally:
        for s in servers:
            s.stop()


def test_freeze_refuses_without_a_passing_gate(repo, gate_env):
    with pytest.raises(SystemExit, match="no pilot/gate.json"):
        LO.main(["freeze"])
    gate_env.joinpath("pilot").mkdir(parents=True)
    gate_env.joinpath("pilot", "gate.json").write_text(json.dumps({
        "labels": {}, "selection": {"decision": "no_freeze", "primary": None, "secondary": None,
                                    "reason": "no large (~30B) label passed every gate"}}), encoding="utf-8")
    with pytest.raises(SystemExit, match="the gate did not pass; no freeze"):
        LO.main(["freeze"])


def test_freeze_refuses_when_the_two_servers_disagree_on_the_digest(repo, monkeypatch, gate_env):
    write_pilot(gate_env, LABEL)
    servers = [FakeOllama().start(), FakeOllama(digest="sha256:" + "d" * 64).start()]
    try:
        monkeypatch.setattr(LO, "port_for_slot", lambda slot: servers[int(slot)].port)
        LO.main(["gate"])
        with pytest.raises(SystemExit, match="differs across servers"):
            LO.main(["freeze"])
    finally:
        for s in servers:
            s.stop()
    assert not (gate_env / "freeze_pins.json").exists()


def test_freeze_refuses_a_prereg_with_a_placeholder_it_cannot_fill(repo, monkeypatch, gate_env):
    write_pilot(gate_env, LABEL)
    LO.PREREG_PATH.write_text(PREREG_TEXT + "TBD-AT-FREEZE:mystery_field\n", encoding="utf-8")
    _git(repo, "commit", "-qam", "prereg edited before freeze")  # keeps the clean-repo guard out of the way
    servers = [FakeOllama().start(), FakeOllama().start()]
    try:
        monkeypatch.setattr(LO, "port_for_slot", lambda slot: servers[int(slot)].port)
        LO.main(["gate"])
        with pytest.raises(SystemExit, match=r"unfilled placeholders remain in the prereg: \['TBD-AT-FREEZE:mystery_field'\]"):
            LO.main(["freeze"])
    finally:
        for s in servers:
            s.stop()


# =============================================================================
# Analysis wrappers: stage2 and stage3 on synthetic per-session CSVs, and compare
# =============================================================================

def _stage2_frame(plan):
    rows = []
    for i, r in enumerate(plan):
        rows.append({"model_requested": r["model_requested"], "task_name": r["task_name"], "seed": r["seed"],
                     "arm": r["arm"], "session_status": "ok", "code_git_dirty": False, "code_git_sha": GIT_SHA,
                     "n_reported": int(r["arm"] == "unassisted_analyst" and i % 3 == 0),
                     "unique_signal_recall": ((i * 5) % 7) / 6, "m_queries": 4 + i % 3})
    return pd.DataFrame(rows)


def _stage3_frame(plan):
    rows = []
    for i, r in enumerate(plan):
        sig = r["task_name"] == A3.SIGNAL_TASK
        flagged = int(not sig and i % 5 == 0)
        rows.append({
            "session_key": LO.session_key_of(r), "model_requested": r["model_requested"], "task_name": r["task_name"],
            "seed": r["seed"], "arm": r["arm"], "session_status": "ok", "code_git_sha": GIT_SHA, "code_git_dirty": False,
            "n_reported": flagged if not sig else 3, "n_false_discoveries": flagged, "exact_dgp_fdr": float(flagged),
            "decision_time_bonf_pass_frac": 0.5, "m_evaluated": 100, "self_reported_M": 50.0,
            "counting_rationale": f"rationale {r['arm']}", "unique_signal_recall": ((i * 3) % 7) / 6 if sig else 0.0,
            "n_unique_signals_recovered": int(((i * 3) % 7)) if sig else 0, "m_queries": 4 + i % 3,
        })
    return pd.DataFrame(rows)


@pytest.fixture
def local_inputs(tmp_path, monkeypatch, real_plans):
    """Synthetic per-session CSVs for the label (under the isolated DATA_DIR); the require_clean guard is the one
    thing stubbed here, because the stage wrappers' own git guard has its own test."""
    monkeypatch.setattr(LO, "require_clean", lambda paths: None)
    d = LO.DATA_DIR / LABEL
    d.mkdir(parents=True)
    s2, s3 = real_plans
    _stage2_frame(s2).to_csv(d / "stage2_per_session.csv", index=False)
    _stage3_frame(s3).to_csv(d / "stage3_per_session.csv", index=False)
    pd.DataFrame(columns=["session_key", "controller_name"]).to_csv(d / "stage3_controller_replay.csv", index=False)
    return d


def test_stage_wrappers_refuse_when_the_frozen_set_is_not_committed(tmp_path, monkeypatch):
    git_root = tmp_path / "repo"
    git_root.mkdir()
    _git(git_root, "init", "-q")  # no commits: no frozen path is tracked
    monkeypatch.setattr(LO, "REPO", git_root)
    with pytest.raises(SystemExit, match="not committed in the frozen set"):
        LA.main(["stage2", "--label", LABEL])
    assert not (LO.DATA_DIR / LABEL / "analysis").exists()


def test_stage2_wrapper_analyses_the_local_plan_and_restores_frontier_constants(local_inputs):
    before = (A2.NULL_SEEDS, A2.SIGNAL_SEEDS, A2.CORE_MODELS)
    LA.main(["stage2", "--label", LABEL])
    assert (A2.NULL_SEEDS, A2.SIGNAL_SEEDS, A2.CORE_MODELS) == before
    out = local_inputs / "analysis"
    res = json.loads((out / "stage2_confirmatory_results.json").read_text(encoding="utf-8"))
    assert "H1" in res and "H2" in res
    assert (out / "stage2_confirmatory_results.md").exists()
    assert res["H2"]["n_pairs"] == 12  # 12 signal seeds, one model: one pair per (model, seed)


def test_stage3_wrapper_analyses_the_local_plan_and_restores_frontier_constants(local_inputs):
    names = ("NULL_SEEDS", "SIGNAL_SEEDS", "ALL_MODELS", "CORE_MODELS", "PLAN_MODELS", "MODEL_STYLE")
    before = {n: getattr(A3, n) for n in names}
    before_copy = {n: (dict(v) if isinstance(v, dict) else v) for n, v in before.items()}
    LA.main(["stage3", "--label", LABEL])
    assert {n: getattr(A3, n) for n in names} == before_copy
    assert (local_inputs / "analysis" / "stage3_confirmatory_results.json").exists()


def test_stage_wrappers_are_byte_reproducible(local_inputs):
    LA.main(["stage2", "--label", LABEL])
    LA.main(["stage3", "--label", LABEL])
    out = local_inputs / "analysis"
    first = {p.name: p.read_bytes() for p in out.iterdir()}
    LA.main(["stage2", "--label", LABEL])
    LA.main(["stage3", "--label", LABEL])
    assert {p.name: p.read_bytes() for p in out.iterdir()} == first


def test_stage_wrappers_refuse_missing_inputs_and_write_no_results(monkeypatch):
    monkeypatch.setattr(LO, "require_clean", lambda paths: None)
    with pytest.raises(SystemExit, match="missing .*stage2_per_session.csv; run the earlier step first"):
        LA.main(["stage2", "--label", LABEL])
    with pytest.raises(SystemExit, match="missing .*stage3_per_session.csv"):
        LA.main(["stage3", "--label", LABEL])
    assert not list((LO.DATA_DIR / LABEL / "analysis").glob("*_results.json"))


def test_compare_writes_descriptive_tables_under_the_label_directory(local_inputs):
    LA.main(["stage2", "--label", LABEL])
    LA.main(["stage3", "--label", LABEL])
    (local_inputs / "replay").mkdir()
    (local_inputs / "replay" / "guardrail_test_results.json").write_text(json.dumps({"primaries": {}}), encoding="utf-8")
    LA.main(["compare", "--label", LABEL])
    out = local_inputs / "compare"
    result = json.loads((out / "compare.json").read_text(encoding="utf-8"))
    assert set(result["studies"]) == {"Stage 2", "Stage 3"}
    assert [r["arm"] for r in result["studies"]["Stage 2"]["local"]] == list(LA.ARMS2)
    assert all(r["overflow_count"] == 0 and r["overflow_flag"] is False for r in result["studies"]["Stage 2"]["local"])
    assert all(v["candidate"] is None for v in result["replay_primaries"]["local"].values())  # no local replay yet
    md = (out / "compare.md").read_text(encoding="utf-8")
    assert "## Stage 2" in md and "## Replay primaries (transfer test)" in md
    first = (out / "compare.json").read_bytes()
    LA.main(["compare", "--label", LABEL])
    assert (out / "compare.json").read_bytes() == first


# =============================================================================
# Replay wrapper: refusals (run everywhere) and the POSIX-only real gates
# =============================================================================

def test_replay_refuses_on_win32_before_touching_anything(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    with pytest.raises(SystemExit, match="replay refuses on win32"):
        LA.cmd_replay(argparse.Namespace(label=LABEL, limit=None, jobs=1))
    assert not LO.DATA_DIR.exists()


def test_replay_rejects_a_non_positive_limit(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")  # reach the limit check on every platform
    with pytest.raises(SystemExit, match="--limit must be positive"):
        LA.cmd_replay(argparse.Namespace(label=LABEL, limit=0, jobs=1))


PROTOCOL_REL = Path("paper") / "local_ollama_preregistration.md"
CONFIG_REL = Path("Data") / "guardrail_frozen_config.json"


def _replay_module(monkeypatch, root: Path, *, script: Path = REPO / "scripts" / "replay_guardrails.py", stub=True):
    """The real replay_guardrails.py, loaded as a private module whose REPO is a throwaway repo. Its git checks and the
    wrappers' frozen-set checks run in that repo. With stub=True the protocol gate and the frozen-input check are
    replaced by passes, for tests that are not about them: the real protocol_frozen passes a backslash path to git on
    Windows, so it refuses every run there."""
    spec = importlib.util.spec_from_file_location("replay_guardrails_refusal_test", script)
    R = importlib.util.module_from_spec(spec)
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.setattr(sys, "path", list(sys.path))  # the script prepends its REPO to sys.path
    with warnings.catch_warnings():  # the script filters all warnings at import
        spec.loader.exec_module(R)
    R.REPO = root
    R.PROTOCOL = root / PROTOCOL_REL
    if stub:
        R.protocol_frozen = lambda: (True, "protocol frozen (stubbed)")
        R.check_frozen_inputs = lambda cfg: {"git_head": _head(root), "config_sha256": "stub", "code_sha256": {}}
    monkeypatch.setattr(LA, "REPO", root)
    monkeypatch.setattr(LA, "PROTOCOL_LOCAL", root / PROTOCOL_REL)
    monkeypatch.setattr(LO, "REPO", root)
    monkeypatch.setattr(LO, "DATA_DIR", root / "Data" / "local_ollama")
    return R


def _studies(root: Path) -> dict:
    d = root / "Data" / "local_ollama" / LABEL
    return {"Local Stage 2": d / "stage2_live_cache.jsonl", "Local Stage 3": d / "stage3_live_cache.jsonl"}


def _commit_protocol(root: Path, lines: str) -> None:
    (root / PROTOCOL_REL).parent.mkdir(parents=True, exist_ok=True)
    (root / PROTOCOL_REL).write_bytes(("# protocol\n" + lines).encode("utf-8"))
    _git(root, "add", str(PROTOCOL_REL))
    _git(root, "commit", "-qm", "protocol")


def _pins(root: Path, *, stage2_sha=None, stage2_lines=1) -> str:
    """Protocol body pinning both local studies and the frozen config. Overrides break one pin at a time."""
    st = _studies(root)
    lines = f"local_stage2_jsonl_sha256: {stage2_sha or _sha(st['Local Stage 2'])}\n" * stage2_lines
    lines += f"local_stage3_jsonl_sha256: {_sha(st['Local Stage 3'])}\n"
    lines += f"frozen_config_sha256: {_sha(root / CONFIG_REL)}\n"
    return lines


@pytest.fixture
def replay_repo(tmp_path):
    """Throwaway git repo with the local studies, the two local scripts and a frozen config, all committed. The protocol
    is written by each test with the pins it needs."""
    root = tmp_path / "repo"
    (root / "scripts").mkdir(parents=True)
    for name in ("local_ollama.py", "local_ollama_analysis.py"):
        shutil.copy2(REPO / "scripts" / name, root / "scripts" / name)
    study = root / "Data" / "local_ollama" / LABEL
    study.mkdir(parents=True)
    (study / "stage2_live_cache.jsonl").write_bytes(b'{"session_key": "s2"}\n')
    (study / "stage3_live_cache.jsonl").write_bytes(b'{"session_key": "s3"}\n')
    (root / CONFIG_REL).write_bytes(b'{"replicates": {"test_passes": 2}, "kappa": 1.0}\n')
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "local studies and scripts")
    return root


def test_local_protocol_check_passes_when_pins_match_and_inputs_are_committed(replay_repo, monkeypatch):
    _commit_protocol(replay_repo, _pins(replay_repo))
    R = _replay_module(monkeypatch, replay_repo)
    R.config_matches_protocol = lambda: (True, "stub")
    LA._check_local_protocol(R, _studies(replay_repo))  # no exception


@pytest.mark.parametrize("count", [0, 2])
def test_local_protocol_must_pin_each_local_study_exactly_once(replay_repo, monkeypatch, count):
    _commit_protocol(replay_repo, _pins(replay_repo, stage2_lines=count))
    R = _replay_module(monkeypatch, replay_repo)
    R.config_matches_protocol = lambda: (True, "stub")
    with pytest.raises(SystemExit, match=f"exactly one local_stage2_jsonl_sha256 line; found {count}"):
        LA._check_local_protocol(R, _studies(replay_repo))


def test_study_bytes_that_differ_from_the_pinned_sha_refuse(replay_repo, monkeypatch):
    _commit_protocol(replay_repo, _pins(replay_repo, stage2_sha=hashlib.sha256(b"other bytes").hexdigest()))
    R = _replay_module(monkeypatch, replay_repo)
    R.config_matches_protocol = lambda: (True, "stub")
    with pytest.raises(SystemExit, match="stage2_live_cache.jsonl sha256 differs from the protocol"):
        LA._check_local_protocol(R, _studies(replay_repo))


@pytest.mark.parametrize("case, message", [
    ("untracked study", "not committed in the frozen set"),
    ("untracked script", "not committed in the frozen set"),
    ("modified study", "uncommitted or untracked changes in the frozen set"),
])
def test_uncommitted_or_modified_inputs_refuse(replay_repo, monkeypatch, case, message):
    """The local inputs must be committed and clean (cmd_replay and the stage wrappers call require_clean on the
    frozen set). The pins match the files on disk here, so each refusal comes from the git check alone."""
    if case == "untracked study":
        _git(replay_repo, "rm", "--cached", "-q", "Data/local_ollama/" + LABEL + "/stage2_live_cache.jsonl")
    elif case == "untracked script":
        _git(replay_repo, "rm", "--cached", "-q", "scripts/local_ollama_analysis.py")
    else:
        # the pins name the bytes the file has now; HEAD still holds the older committed bytes
        _studies(replay_repo)["Local Stage 3"].write_bytes(b'{"session_key": "s3-edited"}\n')
    _commit_protocol(replay_repo, _pins(replay_repo))  # stages only the protocol file
    R = _replay_module(monkeypatch, replay_repo)
    R.config_matches_protocol = lambda: (True, "stub")
    LA._check_local_protocol(R, _studies(replay_repo))  # the pins alone do not refuse: the bytes match
    inputs = ["Data/local_ollama/" + LABEL + "/stage2_live_cache.jsonl",
              "Data/local_ollama/" + LABEL + "/stage3_live_cache.jsonl",
              "scripts/local_ollama.py", "scripts/local_ollama_analysis.py"]
    with pytest.raises(SystemExit, match=message):
        LO.require_clean(inputs)


def test_an_existing_test_artefact_refuses_before_any_test_work(replay_repo, monkeypatch):
    _commit_protocol(replay_repo, _pins(replay_repo))
    R = _replay_module(monkeypatch, replay_repo)
    R.config_matches_protocol = lambda: (True, "stub")
    monkeypatch.setattr(LO, "require_clean", lambda paths: None)  # the frozen set is checked by its own test
    artefact = replay_repo / "Data" / "local_ollama" / LABEL / "replay" / "guardrail_test_results.json"
    artefact.parent.mkdir(parents=True)
    artefact.write_text("output of an earlier run\n", encoding="utf-8")
    monkeypatch.setattr(scripts, "replay_guardrails", R, raising=False)  # cmd_replay imports the module by name
    monkeypatch.setattr(sys, "platform", "linux")  # the win32 check comes first in cmd_replay
    with pytest.raises(SystemExit, match="refusing replay: local test artefacts already exist "
                                         "\\(run once only\\): test_json"):
        LA.cmd_replay(argparse.Namespace(label=LABEL, limit=None, jobs=1))
    assert artefact.read_text(encoding="utf-8") == "output of an earlier run\n"


def test_frontier_checks_run_with_smoke_off_even_for_a_smoke_run(replay_repo, monkeypatch):
    """cmd_replay reads the frontier config and checks the frozen inputs before any local path is patched in, so both
    run with SMOKE False even when --limit is set. The later local steps are not reached here."""
    _commit_protocol(replay_repo, _pins(replay_repo))
    R = _replay_module(monkeypatch, replay_repo)
    seen = {}
    real_load_config = R.load_config

    def load_config():
        seen["load_config"] = R.SMOKE
        return real_load_config()

    def check_frozen_inputs(cfg):
        seen["check_frozen_inputs"] = R.SMOKE
        return {"git_head": _head(replay_repo), "config_sha256": "stub", "code_sha256": {}}

    def stop_before_pass1(*a, **k):
        raise SystemExit("stopped before pass 1")  # the stub sessions cannot be replayed

    R.load_config = load_config
    R.check_frozen_inputs = check_frozen_inputs
    R.run_pass1 = stop_before_pass1
    R.SMOKE = True  # a smoke run's global state on entry
    monkeypatch.setattr(LO, "require_clean", lambda paths: None)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(scripts, "replay_guardrails", R, raising=False)
    try:
        LA.cmd_replay(argparse.Namespace(label=LABEL, limit=1, jobs=1))
    except SystemExit as exc:
        assert "frontier" not in str(exc), exc  # a frontier refusal would mean the frontier inputs were not usable
    assert seen == {"load_config": False, "check_frozen_inputs": False}
    assert R.SMOKE is True  # the global is restored after the frontier block


def test_smoke_replay_reads_the_frozen_config_it_is_pinned_to(replay_repo, monkeypatch):
    _commit_protocol(replay_repo, _pins(replay_repo))
    R = _replay_module(monkeypatch, replay_repo)
    R.protocol_frozen = lambda: (True, "stub")  # the real config_matches_protocol stays in place
    R._set_globals(smoke=True)  # what cmd_replay does inside its patch for --limit
    LA._check_local_protocol(R, _studies(replay_repo))


@pytest.fixture
def real_gate_root(tmp_path, monkeypatch):
    """A repo at a freeze commit that passes every real replay gate: the whole frozen set (signalguard, the frozen
    scripts, the protocol, the frozen config and split, and the local studies) committed and clean. The replay script
    is loaded from this copy, so its paths resolve here. The frozen-input pins are computed from the copied files."""
    root = tmp_path / "repo"
    shutil.copytree(REPO / "signalguard", root / "signalguard", ignore=shutil.ignore_patterns("__pycache__"))
    (root / "scripts").mkdir(parents=True)
    for name in ("replay_guardrails.py", "local_ollama.py", "local_ollama_analysis.py",
                 "run_deep_exploration_benchmark.py", "analyze_stage2_confirmatory.py",
                 "analyze_stage3_confirmatory.py"):
        shutil.copy2(REPO / "scripts" / name, root / "scripts" / name)
    data = root / "Data"
    data.mkdir()
    for name in ("guardrail_priors_A.json", "guardrail_priors_B.json", "guardrail_elicitation_prompts.json",
                 "guardrail_schema_dump.json"):
        shutil.copy2(REAL_DATA / name, data / name)
    (data / "stage2_live_cache.jsonl").write_bytes(b'{"session_key": "frontier-s2"}\n')
    (data / "stage3_live_cache.jsonl").write_bytes(b'{"session_key": "frontier-s3"}\n')
    (data / "guardrail_session_split.csv").write_text("session_key,split\nA,dev\nB,test\n", encoding="utf-8")
    study = data / "local_ollama" / LABEL
    study.mkdir(parents=True)
    (study / "stage2_live_cache.jsonl").write_bytes(b'{"session_key": "s2"}\n')
    (study / "stage3_live_cache.jsonl").write_bytes(b'{"session_key": "s3"}\n')
    pins = {
        "session_split": _sha(data / "guardrail_session_split.csv"),
        "priors_A": _sha(data / "guardrail_priors_A.json"), "priors_B": _sha(data / "guardrail_priors_B.json"),
        "prompts_bundle_file": _sha(data / "guardrail_elicitation_prompts.json"),
        "schema_dump": _sha(data / "guardrail_schema_dump.json"),
        "stage2_jsonl": _sha(data / "stage2_live_cache.jsonl"), "stage3_jsonl": _sha(data / "stage3_live_cache.jsonl"),
        "prompts_bundle_bundle_sha256": json.loads((data / "guardrail_elicitation_prompts.json").read_text())["bundle_sha256"],
    }
    (root / CONFIG_REL).write_text(json.dumps({"replicates": {"test_passes": 2}, "kappa": 1.0, "sha256": pins}) + "\n",
                                   encoding="utf-8")
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "frozen set, inputs and config")
    _commit_protocol(root, _pins(root))
    return root


@pytest.mark.skipif(sys.platform == "win32",
                    reason="protocol_frozen() passes a backslash path to git show on Windows, so the real protocol gate "
                           "refuses every run there; this runs in WSL")
def test_real_gates_refuse_an_existing_test_artefact_on_posix(real_gate_root, monkeypatch):
    """The real cmd_replay with the real protocol, config, frozen-input and git checks. Reaching the sentinel means
    every earlier gate passed, so this is also the positive control for the protocol gate."""
    R = _replay_module(monkeypatch, real_gate_root, script=real_gate_root / "scripts" / "replay_guardrails.py", stub=False)
    artefact = real_gate_root / "Data" / "local_ollama" / LABEL / "replay" / "guardrail_test_results.json"
    artefact.parent.mkdir(parents=True)
    artefact.write_text("output of an earlier run\n", encoding="utf-8")
    monkeypatch.setattr(scripts, "replay_guardrails", R, raising=False)
    with pytest.raises(SystemExit, match="local test artefacts already exist \\(run once only\\): test_json"):
        LA.cmd_replay(argparse.Namespace(label=LABEL, limit=None, jobs=1))


# =============================================================================
# Repo Data/ is untouched by this module
# =============================================================================

def test_repo_data_dir_is_unchanged_by_the_local_ollama_tests():
    assert "before" in _DATA_SNAPSHOT, "snapshot fixture did not run"
    assert _tree_digest(REAL_DATA) == _DATA_SNAPSHOT["before"]
