from __future__ import annotations

import asyncio
import json
import signal
from pathlib import Path

import pytest

from aeview.harness import antigravity as agy_mod
from aeview.harness import get_adapter
from aeview.harness.antigravity import AntigravityAdapter, _cleanup_conversation, _kill
from aeview.harness.base import AUTH_PROBE_TIMEOUT, AdapterError
from aeview.process import TIMED_OUT, ProcResult
from aeview.schema import duplicate_groups_json_schema

_REVIEW = {"verdict": "approve", "summary": "ok", "findings": [], "next_steps": []}


def _init_event(conv_id: str = "conv-123") -> dict:
    return {
        "event": "init",
        "conversation_id": conv_id,
        "init": {"model": "gemini-4-neon", "permission_mode": "request-review"},
    }


def _result_event(
    payload: dict | None = _REVIEW,
    *,
    status: str = "SUCCESS",
    response: str = "reviewed",
    error: str | None = None,
    usage: dict | None = None,
    conv_id: str = "conv-123",
) -> dict:
    body: dict = {
        "conversation_id": conv_id,
        "status": status,
        "response": response,
        "usage": usage
        if usage is not None
        else {"input_tokens": 120, "output_tokens": 35, "total_tokens": 155},
    }
    if payload is not None:
        body["structured_output"] = payload
    if error is not None:
        body["error"] = error
    return {"event": "result", "result": body}


def _jsonl(*events: dict) -> bytes:
    return b"".join(json.dumps(e).encode() + b"\n" for e in events)


class _Sink:
    def __init__(self) -> None:
        self.written = bytearray()
        self.closed = False

    def write(self, data: bytes) -> None:
        self.written.extend(data)

    async def drain(self) -> None:
        return None

    def close(self) -> None:
        self.closed = True

    async def wait_closed(self) -> None:
        return None


class _ByteStream:
    def __init__(self, data: bytes) -> None:
        self._data = data
        self._sent = False

    async def read(self, _n: int = -1) -> bytes:
        if self._sent:
            return b""
        self._sent = True
        return self._data


class _FakeProc:
    def __init__(self, stdout: bytes, stderr: bytes = b"", returncode: int | None = 0) -> None:
        self.stdin = _Sink()
        self.stdout = _ByteStream(stdout)
        self.stderr = _ByteStream(stderr)
        self.returncode = returncode
        self.pid = 5151

    async def wait(self) -> int:
        return self.returncode if self.returncode is not None else 0


def _ok_proc(
    payload: dict | None = _REVIEW,
    *,
    conv_id: str = "conv-123",
    usage: dict | None = None,
    response: str = "reviewed",
) -> _FakeProc:
    return _FakeProc(
        _jsonl(
            _init_event(conv_id),
            {"event": "step_update", "step_update": {"step_index": 0, "state": "DONE"}},
            _result_event(payload, conv_id=conv_id, usage=usage, response=response),
        )
    )


@pytest.fixture
def spawn(monkeypatch):
    """Replace create_subprocess_exec with a queue of canned processes; capture calls + schemas."""
    calls: list[dict] = []
    queue: list[_FakeProc] = []

    async def fake_exec(*argv, **kwargs):
        argv_list = list(argv)
        schema_snapshot = None
        if "--json-schema" in argv_list:
            schema_file = Path(argv_list[argv_list.index("--json-schema") + 1])
            if schema_file.exists():
                schema_snapshot = json.loads(schema_file.read_text(encoding="utf-8"))
        calls.append({"argv": argv_list, "kwargs": kwargs, "schema": schema_snapshot})
        if queue:
            return queue.pop(0)
        # Default clean exit for trailing `agy conversations clean` calls when unqueued.
        if len(argv_list) >= 3 and argv_list[1:3] == ["conversations", "clean"]:
            return _FakeProc(b"", returncode=0)
        raise AssertionError(f"spawn queue empty for argv={argv_list}")

    monkeypatch.setattr("asyncio.create_subprocess_exec", fake_exec)
    monkeypatch.setattr("aeview.harness.antigravity.which", lambda name: f"/bin/{name}")
    return calls, queue


# --- registry / config ----------------------------------------------------------------


def test_registry_and_binary_override():
    adapter = get_adapter("antigravity")
    assert isinstance(adapter, AntigravityAdapter)
    assert adapter.name == "antigravity"
    assert adapter.schema_support == "validated"
    assert adapter.binary == "agy"
    assert get_adapter("antigravity", "/opt/agy").binary == "/opt/agy"
    assert AntigravityAdapter("").binary == "agy"


# --- argv / settings / schema / stdin -------------------------------------------------


async def test_argv_settings_schema_and_stdin(spawn, tmp_path):
    calls, queue = spawn
    proc = _ok_proc()
    queue.append(proc)
    log = tmp_path / "inst" / "review.log"

    out = await AntigravityAdapter().run("REVIEW PROMPT", "gemini-4-neon", tmp_path, log, "high")
    assert out.review.verdict == "approve"
    assert out.usage.input_tokens == 120
    assert out.usage.output_tokens == 35
    assert out.usage.cost_usd == 0.0
    assert out.raw == "reviewed"

    run_call = calls[0]
    argv = run_call["argv"]
    assert argv[0] == "/bin/agy"
    assert argv[argv.index("--model") + 1] == "gemini-4-neon"
    assert argv[argv.index("--input-format") + 1] == "stream-json"
    assert argv[argv.index("--output-format") + 1] == "stream-json"
    assert argv[argv.index("--effort") + 1] == "high"
    assert "--disable-slash-commands" in argv
    assert run_call["kwargs"]["cwd"] == str(tmp_path)
    assert run_call["kwargs"]["start_new_session"] is True

    # Read-anywhere / write-nowhere session settings.
    settings = json.loads(argv[argv.index("--settings") + 1])
    assert settings["toolPermission"] == "request-review"
    assert settings["allowNonWorkspaceAccess"] is True
    assert settings["enableTerminalSandbox"] is True
    deny = set(settings["permissions"]["deny"])
    assert {
        "write_file(*)",
        "write_file(/)",
        "command(*)",
        "read_url(*)",
        "execute_url(*)",
        "mcp(*)",
        "unsandboxed(*)",
    } <= deny

    # Schema file was present during invocation and deleted afterwards.
    assert "verdict" in run_call["schema"]["properties"]
    schema_path = Path(argv[argv.index("--json-schema") + 1])
    assert not schema_path.exists()

    # Prompt sent as single NDJSON user event on stdin.
    sent = json.loads(proc.stdin.written.decode("utf-8").strip())
    assert sent == {"event": "user", "message": {"content": "REVIEW PROMPT"}}
    assert proc.stdin.closed is True

    # Saved conversation was cleaned up after the run.
    assert calls[1]["argv"] == ["/bin/agy", "conversations", "clean", "--yes", "--", "conv-123"]


async def test_default_and_none_thinking_omit_effort(spawn, tmp_path):
    calls, queue = spawn
    queue.append(_ok_proc())
    queue.append(_FakeProc(b""))  # clean
    queue.append(_ok_proc())
    queue.append(_FakeProc(b""))  # clean

    await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "l1", "default")
    await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "l2", None)
    assert "--effort" not in calls[0]["argv"]
    assert "--effort" not in calls[2]["argv"]


async def test_invalid_thinking_fails_fast_without_spawning(spawn, tmp_path):
    calls, _ = spawn
    with pytest.raises(AdapterError, match="invalid") as ei:
        await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "log", "ultra")
    assert ei.value.transient is False
    assert calls == []


async def test_binary_override_used_for_run_and_cleanup(spawn, tmp_path):
    calls, queue = spawn
    queue.append(_ok_proc())
    await AntigravityAdapter("/opt/custom-agy").run("p", "gemini-4-neon", tmp_path, tmp_path / "l")
    assert calls[0]["argv"][0] == "/bin/opt/custom-agy" or calls[0]["argv"][0].endswith(
        "/opt/custom-agy"
    )
    assert calls[1]["argv"][0] == calls[0]["argv"][0]


async def test_run_structured_accepts_dedup_schema(spawn, tmp_path):
    calls, queue = spawn
    groups = {"duplicate_groups": [{"survivor": "f1", "duplicates": ["f2"]}]}
    queue.append(_ok_proc(groups))
    out = await AntigravityAdapter().run_structured(
        "P", duplicate_groups_json_schema(), "gemini-4-neon", tmp_path, tmp_path / "log"
    )
    assert out.payload == groups
    assert "duplicate_groups" in calls[0]["schema"]["properties"]
    assert "verdict" not in calls[0]["schema"].get("properties", {})


# --- errors & validation --------------------------------------------------------------


async def test_missing_binary_is_non_transient(monkeypatch, tmp_path):
    monkeypatch.setattr("aeview.harness.antigravity.which", lambda _name: None)
    with pytest.raises(AdapterError, match="antigravity binary not found") as ei:
        await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "log")
    assert ei.value.transient is False


async def test_spawn_os_error_is_non_transient(monkeypatch, tmp_path):
    async def fail_exec(*_a, **_k):
        raise PermissionError("cannot execute")

    monkeypatch.setattr("asyncio.create_subprocess_exec", fail_exec)
    monkeypatch.setattr("aeview.harness.antigravity.which", lambda name: f"/bin/{name}")
    with pytest.raises(AdapterError, match="failed to start") as ei:
        await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "log")
    assert ei.value.transient is False


async def test_schema_file_write_oserror_is_normalized(monkeypatch, tmp_path):
    monkeypatch.setattr("aeview.harness.antigravity.which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(
        "aeview.harness.antigravity.tempfile.mkstemp",
        lambda **_k: (_ for _ in ()).throw(OSError("disk full")),
    )
    with pytest.raises(AdapterError, match="schema file") as ei:
        await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "log")
    assert ei.value.transient is False


async def test_nonzero_exit_prefers_result_error_and_classifies_transient(spawn, tmp_path):
    _, queue = spawn
    err_stream = _jsonl(
        _init_event("conv-err"),
        _result_event(None, status="ERROR", error="rate limit exceeded", conv_id="conv-err"),
    )
    queue.append(_FakeProc(err_stream, stderr=b"generic stderr", returncode=1))
    with pytest.raises(AdapterError, match="rate limit exceeded") as ei:
        await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "log")
    assert ei.value.transient is True


async def test_nonzero_exit_timed_out_code_is_fail_fast(spawn, tmp_path):
    _, queue = spawn
    queue.append(_FakeProc(b"", stderr=b"timed out waiting", returncode=TIMED_OUT))
    with pytest.raises(AdapterError, match="timed out") as ei:
        await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "log")
    assert ei.value.transient is False


async def test_nonzero_exit_generic_is_non_transient_and_cleans_schema(spawn, tmp_path):
    calls, queue = spawn
    queue.append(_FakeProc(b"", stderr=b"invalid model selection", returncode=1))
    with pytest.raises(AdapterError, match="invalid model selection") as ei:
        await AntigravityAdapter().run("p", "bad-model", tmp_path, tmp_path / "log")
    assert ei.value.transient is False
    schema_path = Path(calls[0]["argv"][calls[0]["argv"].index("--json-schema") + 1])
    assert not schema_path.exists()


async def test_result_status_error_on_rc0_classifies_transient(spawn, tmp_path):
    _, queue = spawn
    stream = _jsonl(
        _init_event(),
        _result_event(None, status="ERROR", error="service overloaded, try again"),
    )
    queue.append(_FakeProc(stream, returncode=0))
    with pytest.raises(AdapterError, match="overloaded") as ei:
        await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "log")
    assert ei.value.transient is True


async def test_missing_result_event_is_non_transient(spawn, tmp_path):
    _, queue = spawn
    queue.append(_FakeProc(_jsonl(_init_event()), returncode=0))
    with pytest.raises(AdapterError, match="no result event") as ei:
        await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "log")
    assert ei.value.transient is False


async def test_missing_structured_output_is_non_transient(spawn, tmp_path):
    _, queue = spawn
    queue.append(_FakeProc(_jsonl(_init_event(), _result_event(None)), returncode=0))
    with pytest.raises(AdapterError, match="structured_output") as ei:
        await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "log")
    assert ei.value.transient is False


async def test_schema_invalid_structured_output_logs_error_and_fails(spawn, tmp_path):
    _, queue = spawn
    queue.append(_ok_proc({"summary": "missing verdict"}))
    log = tmp_path / "review.log"
    with pytest.raises(AdapterError, match="schema validation") as ei:
        await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, log)
    assert ei.value.transient is False
    lines = [json.loads(ln) for ln in log.read_text().splitlines()]
    assert lines[-1]["kind"] == "error"


async def test_broken_pipe_on_stdin_surfaces_child_exit(spawn, tmp_path):
    class _Broken(_Sink):
        def write(self, data: bytes) -> None:
            del data
            raise BrokenPipeError("broken")

    _, queue = spawn
    proc = _FakeProc(b"", stderr=b"rate limit hit, try again", returncode=1)
    proc.stdin = _Broken()
    queue.append(proc)
    with pytest.raises(AdapterError, match="rate limit") as ei:
        await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "log")
    assert ei.value.transient is True


async def test_unexpected_stream_error_is_normalized(spawn, tmp_path):
    class _BoomStream:
        async def read(self, _n: int = -1) -> bytes:
            raise RuntimeError("backend capacity exhausted")

    _, queue = spawn
    proc = _FakeProc(b"")
    proc.stdout = _BoomStream()  # type: ignore[assignment]
    queue.append(proc)
    with pytest.raises(AdapterError, match="capacity") as ei:
        await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "log")
    assert ei.value.transient is True


# --- JSONL streaming & log ------------------------------------------------------------


async def test_jsonl_reassembles_chunks_and_tolerates_non_json_lines(spawn, tmp_path):
    payload = b"banner line\n" + _jsonl(_init_event(), _result_event()).rstrip(b"\n")
    chunks = [payload[i : i + 9] for i in range(0, len(payload), 9)]

    class _Chunked:
        def __init__(self) -> None:
            self._chunks = list(chunks)

        async def read(self, _n: int = -1) -> bytes:
            return self._chunks.pop(0) if self._chunks else b""

    _, queue = spawn
    proc = _FakeProc(b"")
    proc.stdout = _Chunked()  # type: ignore[assignment]
    queue.append(proc)
    log = tmp_path / "review.log"
    out = await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, log)
    assert out.review.verdict == "approve"
    lines = [json.loads(ln) for ln in log.read_text().splitlines()]
    assert lines[0]["kind"] == "meta"
    assert lines[0]["event"] == {"harness": "antigravity", "model": "gemini-4-neon"}
    assert any(
        ln["kind"] == "event" and ln["event"].get("type") == "aeview.non_json" for ln in lines
    )
    assert lines[-1]["kind"] == "result"


# --- timeout / cancellation / kill / cleanup ------------------------------------------


async def test_timeout_fails_fast_and_cleans_up_conversation(monkeypatch, tmp_path):
    calls: list[list[str]] = []
    seen_signals: list[signal.Signals] = []
    init_bytes = _jsonl(_init_event("conv-timeout"))

    class _SlowProc(_FakeProc):
        def __init__(self) -> None:
            super().__init__(init_bytes, returncode=None)

        async def wait(self) -> int:
            await asyncio.sleep(10)
            return 0

    hang: _SlowProc | None = None

    async def fake_exec(*argv, **_k):
        nonlocal hang
        argv_list = list(argv)
        calls.append(argv_list)
        if len(argv_list) >= 3 and argv_list[1:3] == ["conversations", "clean"]:
            return _FakeProc(b"", returncode=0)
        hang = _SlowProc()
        return hang

    def fake_signal(_pid, sig):
        seen_signals.append(sig)
        if hang is not None:
            hang.returncode = -sig

    monkeypatch.setattr("asyncio.create_subprocess_exec", fake_exec)
    monkeypatch.setattr("aeview.harness.antigravity.which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(agy_mod, "_signal_group", fake_signal)

    log = tmp_path / "review.log"
    with pytest.raises(AdapterError, match="timed out") as ei:
        await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, log, timeout=0.05)
    assert ei.value.transient is False
    assert signal.SIGTERM in seen_signals
    assert calls[-1] == ["/bin/agy", "conversations", "clean", "--yes", "--", "conv-timeout"]
    lines = [json.loads(ln) for ln in log.read_text().splitlines()]
    assert lines[-1]["kind"] == "error"


async def test_cancelled_error_propagates_and_signals_group(monkeypatch, tmp_path):
    started = asyncio.Event()
    seen_signals: list[signal.Signals] = []
    cleanup_called = False

    class _Hang(_FakeProc):
        def __init__(self) -> None:
            super().__init__(_jsonl(_init_event("conv-cancel")), returncode=None)

        async def wait(self) -> int:
            started.set()
            await asyncio.sleep(30)
            return self.returncode if self.returncode is not None else 0

    hang: _Hang | None = None

    async def fake_exec(*argv, **_k):
        nonlocal hang, cleanup_called
        if len(argv) >= 3 and list(argv[1:3]) == ["conversations", "clean"]:
            cleanup_called = True
            return _FakeProc(b"", returncode=0)
        hang = _Hang()
        return hang

    def fake_signal(_pid, sig):
        seen_signals.append(sig)
        if hang is not None:
            hang.returncode = -sig

    monkeypatch.setattr("asyncio.create_subprocess_exec", fake_exec)
    monkeypatch.setattr("aeview.harness.antigravity.which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(agy_mod, "_signal_group", fake_signal)

    task = asyncio.create_task(
        AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "log")
    )
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert signal.SIGTERM in seen_signals
    assert cleanup_called is False


async def test_kill_escalates_when_term_is_ignored(monkeypatch):
    seen: list[signal.Signals] = []

    def fake_signal(_pid, sig):
        seen.append(sig)

    async def expire(_awaitable, timeout=None):
        raise TimeoutError

    proc = _FakeProc(b"", returncode=None)
    monkeypatch.setattr(agy_mod, "_signal_group", fake_signal)
    monkeypatch.setattr(agy_mod.asyncio, "wait_for", expire)
    await _kill(proc)  # type: ignore[arg-type]
    assert seen == [signal.SIGTERM, signal.SIGKILL]


async def test_cleanup_ignores_invalid_ids_and_never_raises(monkeypatch):
    called = False

    async def boom_exec(*_a, **_k):
        nonlocal called
        called = True
        raise OSError("clean failed")

    monkeypatch.setattr("asyncio.create_subprocess_exec", boom_exec)
    for bad in ("", "--all", "../other", "a/b", "a..b", "*", "conv id", ".hidden"):
        await _cleanup_conversation("/bin/agy", bad)
    assert called is False

    # Valid id invokes clean; failures are suppressed.
    await _cleanup_conversation("/bin/agy", "conv-123")
    assert called is True


async def test_non_lifecycle_event_conversation_id_is_ignored(spawn, tmp_path):
    calls, queue = spawn
    stream = _jsonl(
        _init_event("real-conv-id"),
        {"event": "step_update", "conversation_id": "../evil", "step_update": {}},
        {"event": "custom", "conversation_id": "other-id"},
        _result_event(conv_id="real-conv-id"),
    )
    queue.append(_FakeProc(stream))
    await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "log")
    assert calls[1]["argv"] == ["/bin/agy", "conversations", "clean", "--yes", "--", "real-conv-id"]


async def test_malformed_usage_fields_default_to_zero(spawn, tmp_path):
    _, queue = spawn
    queue.append(
        _ok_proc(
            usage={
                "input_tokens": "not-a-number",
                "output_tokens": {"nested": 5},
            }
        )
    )
    out = await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "log")
    assert out.review.verdict == "approve"
    assert out.usage.input_tokens == 0
    assert out.usage.output_tokens == 0

    # Boolean values must not coerce to 1.
    queue.append(_ok_proc(usage={"input_tokens": True, "output_tokens": False}))
    out2 = await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "log2")
    assert out2.usage.input_tokens == 0
    assert out2.usage.output_tokens == 0


async def test_unexpected_exception_in_run_structured_is_normalized_and_logged(
    monkeypatch, tmp_path
):
    monkeypatch.setattr("aeview.harness.antigravity.which", lambda name: f"/bin/{name}")
    log = tmp_path / "review.log"
    # Non-JSON-serializable schema triggers TypeError in json.dump inside _write_schema_file.
    bad_schema = {"type": "object", "bad": object()}
    with pytest.raises(AdapterError, match="antigravity run failed") as ei:
        await AntigravityAdapter().run_structured("p", bad_schema, "gemini-4-neon", tmp_path, log)
    assert ei.value.transient is False
    lines = [json.loads(ln) for ln in log.read_text().splitlines()]
    assert lines[-1]["kind"] == "error"


async def test_invoke_cancels_sibling_pipe_tasks_when_one_raises(spawn, tmp_path):
    stderr_cancelled = False

    class _BoomStdout:
        async def read(self, _n: int = -1) -> bytes:
            await asyncio.sleep(0)
            raise RuntimeError("stdout exploded")

    class _HangingStderr:
        async def read(self, _n: int = -1) -> bytes:
            nonlocal stderr_cancelled
            try:
                await asyncio.sleep(30)
                return b""
            except asyncio.CancelledError:
                stderr_cancelled = True
                raise

    _, queue = spawn
    proc = _FakeProc(b"")
    proc.stdout = _BoomStdout()  # type: ignore[assignment]
    proc.stderr = _HangingStderr()  # type: ignore[assignment]
    queue.append(proc)

    with pytest.raises(AdapterError, match="stdout exploded"):
        await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "log")
    assert stderr_cancelled is True


async def test_writer_closed_before_conversation_cleanup(monkeypatch, tmp_path):
    cleanup_started = asyncio.Event()
    writer_closed_at_cleanup: list[bool] = []
    orig_writer_cls = agy_mod.EventLogWriter

    class _TrackingWriter(orig_writer_cls):
        def __init__(self, *a, **k) -> None:
            super().__init__(*a, **k)
            self.was_closed = False
            created_writers.append(self)

        def close(self) -> None:
            self.was_closed = True
            super().close()

    created_writers: list[_TrackingWriter] = []

    async def slow_cleanup(_bin: str, _cid: str) -> None:
        writer_closed_at_cleanup.append(created_writers[-1].was_closed)
        cleanup_started.set()
        await asyncio.sleep(30)

    async def fake_exec(*_a, **_k):
        return _ok_proc()

    monkeypatch.setattr(agy_mod, "EventLogWriter", _TrackingWriter)
    monkeypatch.setattr(agy_mod, "_cleanup_conversation", slow_cleanup)
    monkeypatch.setattr("asyncio.create_subprocess_exec", fake_exec)
    monkeypatch.setattr("aeview.harness.antigravity.which", lambda name: f"/bin/{name}")

    task = asyncio.create_task(
        AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "log")
    )
    await cleanup_started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert writer_closed_at_cleanup == [True]


# --- preflight ------------------------------------------------------------------------


def test_preflight_fails_when_agy_missing(monkeypatch):
    monkeypatch.setattr("aeview.harness.antigravity.which", lambda _name: None)
    pf = AntigravityAdapter().preflight()
    assert pf.status == "fail"
    assert "agy" in pf.detail


def test_preflight_warns_when_present_and_version_ok(monkeypatch):
    calls: list = []

    def fake_run(args, timeout=None):
        calls.append((list(args), timeout))
        return ProcResult(0, "1.5.20\n", "")

    monkeypatch.setattr("aeview.harness.antigravity.which", lambda name: f"/bin/{name}")
    monkeypatch.setattr("aeview.harness.antigravity.run_sync", fake_run)
    pf = AntigravityAdapter().preflight()
    assert pf.status == "warn"
    assert "auth not verifiable" in pf.detail
    assert calls == [(["/bin/agy", "--version"], AUTH_PROBE_TIMEOUT)]


def test_preflight_warns_when_version_fails(monkeypatch):
    monkeypatch.setattr("aeview.harness.antigravity.which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(
        "aeview.harness.antigravity.run_sync", lambda *a, **k: ProcResult(1, "", "boom")
    )
    pf = AntigravityAdapter().preflight()
    assert pf.status == "warn"
    assert "could not run --version" in pf.detail
