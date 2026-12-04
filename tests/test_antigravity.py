from __future__ import annotations

import asyncio
import json
import signal
import sys
import tempfile
from pathlib import Path

import pytest

from aeview.harness import antigravity as agy_mod
from aeview.harness import get_adapter, subproc
from aeview.harness.antigravity import AntigravityAdapter, _cleanup_conversation
from aeview.harness.base import AUTH_PROBE_TIMEOUT, AdapterError
from aeview.harness.eventlog import EventLogWriter
from aeview.harness.subproc import kill_group, read_jsonl
from aeview.process import TIMED_OUT, ProcResult
from aeview.schema import duplicate_groups_json_schema

_REVIEW = {"verdict": "approve", "summary": "ok", "findings": [], "next_steps": []}
_OMIT = object()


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
    usage: object = _OMIT,
    conv_id: str = "conv-123",
) -> dict:
    body: dict = {
        "conversation_id": conv_id,
        "status": status,
        "response": response,
    }
    if usage is _OMIT:
        body["usage"] = {"input_tokens": 120, "output_tokens": 35, "total_tokens": 155}
    elif usage is not None:
        body["usage"] = usage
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
        self._wrote = asyncio.Event()

    def write(self, data: bytes) -> None:
        self.written.extend(data)
        self._wrote.set()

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
        self.terminated = False
        self.killed = False

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.killed = True

    async def wait(self) -> int:
        return self.returncode if self.returncode is not None else 0


def _ok_proc(
    payload: dict | None = _REVIEW,
    *,
    conv_id: str = "conv-123",
    usage: object = _OMIT,
    response: str = "reviewed",
    returncode: int = 0,
) -> _FakeProc:
    return _FakeProc(
        _jsonl(
            _init_event(conv_id),
            {"event": "step_update", "step_update": {"step_index": 0, "state": "DONE"}},
            _result_event(payload, conv_id=conv_id, usage=usage, response=response),
        ),
        returncode=returncode,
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
    monkeypatch.setattr(subproc, "signal_group", lambda _pid, _sig: False)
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
    prompt = 'Review "quoted" C:\\dir\\file\nsecond line'

    out = await AntigravityAdapter().run(prompt, "gemini-4-neon", tmp_path, log, "high")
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
    assert run_call["kwargs"]["env"] is None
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

    # Prompt sent as a single NDJSON line with special JSON characters properly escaped.
    raw_stdin = proc.stdin.written.decode("utf-8")
    assert raw_stdin.endswith("\n")
    assert raw_stdin.count("\n") == 1
    assert json.loads(raw_stdin) == {"event": "user", "message": {"content": prompt}}
    assert proc.stdin.closed is True

    # Saved conversation was cleaned up after the run.
    assert calls[1]["argv"] == ["/bin/agy", "conversations", "clean", "--yes", "--", "conv-123"]


async def test_stdin_is_fed_concurrently_with_stdout(spawn, tmp_path):
    # A child that emits stdout only after reading stdin would deadlock if stdin were drained
    # sequentially after stdout (or vice versa on a >64 KB inline diff). Wait on stdin's write
    # event before yielding stdout and pin the PIPE spawn kwargs.
    calls, queue = spawn
    payload = _jsonl(_init_event(), _result_event())
    proc = _FakeProc(b"")

    class _WaitForStdin(_ByteStream):
        def __init__(self) -> None:
            super().__init__(payload)

        async def read(self, _n: int = -1) -> bytes:
            await proc.stdin._wrote.wait()
            return await super().read(_n)

    proc.stdout = _WaitForStdin()
    queue.append(proc)

    out = await AntigravityAdapter().run("REVIEW PROMPT", "gemini-4-neon", tmp_path, tmp_path / "l")
    assert out.review.verdict == "approve"
    assert calls[0]["kwargs"]["stdin"] == asyncio.subprocess.PIPE
    assert calls[0]["kwargs"]["stdout"] == asyncio.subprocess.PIPE
    assert calls[0]["kwargs"]["stderr"] == asyncio.subprocess.PIPE
    assert b"REVIEW PROMPT" in bytes(proc.stdin.written)
    assert proc.stdin.closed is True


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


async def test_binary_override_used_for_run_and_cleanup(spawn, monkeypatch, tmp_path):
    calls, queue = spawn
    which_calls: list[str] = []

    def identity_which(name: str) -> str:
        which_calls.append(name)
        return name

    monkeypatch.setattr("aeview.harness.antigravity.which", identity_which)
    queue.append(_ok_proc())
    await AntigravityAdapter("/opt/custom-agy").run("p", "gemini-4-neon", tmp_path, tmp_path / "l")
    assert which_calls == ["/opt/custom-agy"]
    assert calls[0]["argv"][0] == "/opt/custom-agy"
    assert calls[1]["argv"][0] == "/opt/custom-agy"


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


async def test_spawn_file_not_found_error_reports_binary_not_found(monkeypatch, tmp_path):
    async def fail_exec(*_a, **_k):
        raise FileNotFoundError("vanished")

    monkeypatch.setattr("asyncio.create_subprocess_exec", fail_exec)
    monkeypatch.setattr("aeview.harness.antigravity.which", lambda name: f"/bin/{name}")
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


async def test_schema_file_mkstemp_oserror_is_normalized(monkeypatch, tmp_path):
    monkeypatch.setattr("aeview.harness.antigravity.which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(
        "aeview.harness.antigravity.tempfile.mkstemp",
        lambda **_k: (_ for _ in ()).throw(OSError("disk full")),
    )
    with pytest.raises(AdapterError, match="create schema file") as ei:
        await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "log")
    assert ei.value.transient is False


async def test_schema_file_dump_oserror_unlinks_tempfile_and_normalizes(monkeypatch, tmp_path):
    created: list[Path] = []
    real_mkstemp = tempfile.mkstemp

    def tracking_mkstemp(**kwargs):
        fd, raw_path = real_mkstemp(dir=tmp_path, **kwargs)
        created.append(Path(raw_path))
        return fd, raw_path

    def fail_dump(*_a, **_k):
        raise OSError("no space left on device")

    monkeypatch.setattr("aeview.harness.antigravity.which", lambda name: f"/bin/{name}")
    monkeypatch.setattr("aeview.harness.antigravity.tempfile.mkstemp", tracking_mkstemp)
    monkeypatch.setattr("aeview.harness.antigravity.json.dump", fail_dump)
    with pytest.raises(AdapterError, match="write schema file") as ei:
        await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "log")
    assert ei.value.transient is False
    assert len(created) == 1
    assert not created[0].exists()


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


async def test_nonzero_exit_beats_present_success_result(spawn, tmp_path):
    _, queue = spawn
    queue.append(_ok_proc(returncode=1))
    with pytest.raises(AdapterError, match="antigravity exited 1") as ei:
        await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "log")
    assert ei.value.transient is False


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


async def test_result_status_error_on_rc0_falls_back_to_stderr(spawn, tmp_path):
    _, queue = spawn
    stream = _jsonl(_init_event(), _result_event(None, status="ERROR"))
    queue.append(_FakeProc(stream, stderr=b"rate limit exceeded\n", returncode=0))
    with pytest.raises(AdapterError, match="rate limit exceeded") as ei:
        await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "log")
    assert ei.value.transient is True


async def test_result_status_error_with_structured_output_still_fails(spawn, tmp_path):
    _, queue = spawn
    stream = _jsonl(
        _init_event(),
        _result_event(_REVIEW, status="ERROR", error="schema reprompt exhausted"),
    )
    queue.append(_FakeProc(stream, returncode=0))
    with pytest.raises(AdapterError, match="schema reprompt exhausted") as ei:
        await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "log")
    assert ei.value.transient is False


async def test_last_result_event_wins_over_earlier_error(spawn, tmp_path):
    _, queue = spawn
    stream = _jsonl(
        _init_event(),
        _result_event(None, status="ERROR", error="transient retry"),
        _result_event(_REVIEW, status="SUCCESS", response="final ok"),
    )
    queue.append(_FakeProc(stream, returncode=0))
    out = await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "log")
    assert out.review.verdict == "approve"
    assert out.raw == "final ok"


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


@pytest.mark.parametrize("exc_type", [BrokenPipeError, ConnectionResetError])
async def test_broken_pipe_on_stdin_surfaces_child_exit(spawn, tmp_path, exc_type):
    class _Broken(_Sink):
        def write(self, data: bytes) -> None:
            del data
            raise exc_type("pipe closed")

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
    seen_signals: list[int] = []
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
        if sig == 0:
            return hang is not None and hang.returncode is None
        seen_signals.append(sig)
        if hang is not None:
            hang.returncode = -sig
        return True

    monkeypatch.setattr("asyncio.create_subprocess_exec", fake_exec)
    monkeypatch.setattr("aeview.harness.antigravity.which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(subproc, "signal_group", fake_signal)

    log = tmp_path / "review.log"
    with pytest.raises(AdapterError, match="timed out") as ei:
        await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, log, timeout=0.05)
    assert ei.value.transient is False
    assert signal.SIGTERM in seen_signals
    assert calls[-1] == ["/bin/agy", "conversations", "clean", "--yes", "--", "conv-timeout"]
    lines = [json.loads(ln) for ln in log.read_text().splitlines()]
    assert lines[-1]["kind"] == "error"


async def test_cancelled_error_propagates_signals_group_and_cleans_up(monkeypatch, tmp_path):
    started = asyncio.Event()
    seen_signals: list[int] = []
    cleanup_calls: list[list[str]] = []

    class _Hang(_FakeProc):
        def __init__(self) -> None:
            super().__init__(_jsonl(_init_event("conv-cancel")), returncode=None)

        async def wait(self) -> int:
            started.set()
            await asyncio.sleep(30)
            return self.returncode if self.returncode is not None else 0

    hang: _Hang | None = None

    async def fake_exec(*argv, **_k):
        nonlocal hang
        argv_list = list(argv)
        if len(argv_list) >= 3 and argv_list[1:3] == ["conversations", "clean"]:
            cleanup_calls.append(argv_list)
            return _FakeProc(b"", returncode=0)
        hang = _Hang()
        return hang

    def fake_signal(_pid, sig):
        if sig == 0:
            return hang is not None and hang.returncode is None
        seen_signals.append(sig)
        if hang is not None:
            hang.returncode = -sig
        return True

    monkeypatch.setattr("asyncio.create_subprocess_exec", fake_exec)
    monkeypatch.setattr("aeview.harness.antigravity.which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(subproc, "signal_group", fake_signal)

    task = asyncio.create_task(
        AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "log")
    )
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert signal.SIGTERM in seen_signals
    assert cleanup_calls == [["/bin/agy", "conversations", "clean", "--yes", "--", "conv-cancel"]]


async def test_kill_escalates_when_term_is_ignored(monkeypatch):
    seen: list[int] = []

    def fake_signal(_pid, sig):
        if sig == 0:
            return signal.SIGKILL not in seen
        seen.append(sig)
        return True

    async def expire(_awaitable, timeout=None):
        raise TimeoutError

    proc = _FakeProc(b"", returncode=None)
    monkeypatch.setattr(subproc, "signal_group", fake_signal)
    monkeypatch.setattr(subproc.asyncio, "wait_for", expire)
    await kill_group(proc, grace=0.01)  # type: ignore[arg-type]
    assert seen == [signal.SIGTERM, signal.SIGKILL]


async def test_kill_escalates_when_parent_exits_on_term_but_child_survives(monkeypatch):
    seen: list[int] = []
    child_alive = True

    def fake_signal(_pid, sig):
        nonlocal child_alive
        if sig == 0:
            return child_alive
        seen.append(sig)
        if sig == signal.SIGTERM:
            # Parent exits immediately on SIGTERM, but a descendant stays alive in the group.
            proc.returncode = -15
        elif sig == signal.SIGKILL:
            child_alive = False
        return True

    proc = _FakeProc(b"", returncode=None)
    monkeypatch.setattr(subproc, "signal_group", fake_signal)
    await kill_group(proc, grace=0.02)  # type: ignore[arg-type]
    assert seen == [signal.SIGTERM, signal.SIGKILL]


async def test_kill_skips_already_reaped_process(monkeypatch):
    # Once proc.returncode is set, kill_group must return immediately without probing or
    # signaling the PID (the OS may have already recycled it for another process group).
    called = False

    def fail_signal(_pid, _sig):
        nonlocal called
        called = True
        return True

    proc = _FakeProc(b"", returncode=0)
    monkeypatch.setattr(subproc, "signal_group", fail_signal)
    await kill_group(proc, grace=0.02)  # type: ignore[arg-type]
    assert called is False
    assert proc.terminated is False
    assert proc.killed is False


async def test_kill_re_raises_cancelled_error_during_surviving_descendant_grace(monkeypatch):
    seen: list[int] = []
    sleeping = asyncio.Event()
    child_alive = True

    def fake_signal(_pid, sig):
        nonlocal child_alive
        if sig == 0:
            return child_alive
        seen.append(sig)
        if sig == signal.SIGTERM:
            proc.returncode = -15
        elif sig == signal.SIGKILL:
            child_alive = False
        return True

    orig_sleep = asyncio.sleep

    async def slow_sleep(_delay: float) -> None:
        sleeping.set()
        await orig_sleep(30)

    proc = _FakeProc(b"", returncode=None)
    monkeypatch.setattr(subproc, "signal_group", fake_signal)
    monkeypatch.setattr(subproc.asyncio, "sleep", slow_sleep)

    task = asyncio.create_task(kill_group(proc, grace=10.0))  # type: ignore[arg-type]
    await sleeping.wait()
    task.cancel("stop now")
    with pytest.raises(asyncio.CancelledError, match="stop now"):
        await task
    assert seen == [signal.SIGTERM, signal.SIGKILL]


async def test_kill_falls_back_to_terminate_and_kill_when_killpg_term_fails(monkeypatch):
    # If killpg(SIGTERM) returns False (e.g. ESRCH before setsid or EPERM) while the parent is
    # still running, kill_group falls back to proc.terminate(), bounds the wait, and escalates
    # to SIGKILL + proc.kill().
    seen: list[int] = []

    class _StubbornProc(_FakeProc):
        def __init__(self) -> None:
            super().__init__(b"", returncode=None)
            self.wait_done = asyncio.Event()

        def kill(self) -> None:
            super().kill()
            self.returncode = -9
            self.wait_done.set()

        async def wait(self) -> int:
            await self.wait_done.wait()
            return self.returncode if self.returncode is not None else 0

    def fake_signal(_pid, sig):
        if sig != 0:
            seen.append(sig)
        return False

    proc = _StubbornProc()
    monkeypatch.setattr(subproc, "signal_group", fake_signal)
    await kill_group(proc, grace=0.02)  # type: ignore[arg-type]
    assert proc.terminated is True
    assert proc.killed is True
    assert seen == [signal.SIGTERM, signal.SIGKILL]


async def test_kill_reaps_already_vanished_group_without_sigkill(monkeypatch):
    # Race: child already exited and its process group vanished (killpg->False), but proc.wait()
    # has not reaped returncode yet. kill_group must reap without sending SIGKILL.
    waited = False
    seen: list[int] = []

    class _JustExitedProc(_FakeProc):
        def __init__(self) -> None:
            super().__init__(b"", returncode=None)

        async def wait(self) -> int:
            nonlocal waited
            waited = True
            self.returncode = 0
            return 0

    def fake_signal(_pid, sig):
        if sig != 0:
            seen.append(sig)
        return False

    proc = _JustExitedProc()
    monkeypatch.setattr(subproc, "signal_group", fake_signal)
    await kill_group(proc, grace=0.02)  # type: ignore[arg-type]
    assert waited is True
    assert proc.killed is False
    assert seen == [signal.SIGTERM]


async def test_kill_cancels_during_vanished_group_reap_and_preserves_error(monkeypatch):
    waiting = asyncio.Event()

    class _SlowReapProc(_FakeProc):
        def __init__(self) -> None:
            super().__init__(b"", returncode=None)

        def kill(self) -> None:
            super().kill()
            self.returncode = -9

        async def wait(self) -> int:
            waiting.set()
            if self.returncode is not None:
                return self.returncode
            await asyncio.sleep(30)
            return 0

    proc = _SlowReapProc()
    monkeypatch.setattr(subproc, "signal_group", lambda _pid, _sig: False)
    task = asyncio.create_task(kill_group(proc, grace=10.0))  # type: ignore[arg-type]
    await waiting.wait()
    task.cancel("reap cancelled")
    with pytest.raises(asyncio.CancelledError, match="reap cancelled"):
        await task
    assert proc.killed is True


async def test_read_jsonl_tees_valid_non_dict_json_without_calling_on_event(tmp_path):
    raw = b'[1, 2]\n42\n"hello"\ntrue\n' + _jsonl(_init_event("conv-ok"), _result_event())
    stream = _ByteStream(raw)
    log = tmp_path / "review.log"
    writer = EventLogWriter(log, harness="antigravity", model="gemini-4-neon")
    received: list[dict] = []
    try:
        await read_jsonl(stream, writer, received.append)  # type: ignore[arg-type]
    finally:
        writer.close()

    assert len(received) == 2
    assert all(isinstance(item, dict) for item in received)
    logged_events = [
        json.loads(ln)["event"]
        for ln in log.read_text().splitlines()
        if json.loads(ln)["kind"] == "event"
    ]
    assert [1, 2] in logged_events
    assert 42 in logged_events
    assert "hello" in logged_events
    assert True in logged_events


async def test_real_signal_group_contract():
    # Exercises real subproc.signal_group (no monkeypatch) against a nonexistent pgid and a real
    # start_new_session=True child process.
    assert subproc.signal_group(999_999_999, 0) is False
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        "import time; time.sleep(30)",
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        assert subproc.signal_group(proc.pid, 0) is True
        await kill_group(proc, grace=1.0)
        assert proc.returncode is not None
        assert subproc.signal_group(proc.pid, 0) is False
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()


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


async def test_cleanup_timeout_kills_hung_clean_subprocess(monkeypatch, tmp_path):
    clean_kwargs: list[dict] = []
    clean_signals: list[int] = []

    class _HungClean(_FakeProc):
        def __init__(self) -> None:
            super().__init__(b"", returncode=None)
            self.pid = 7777

        async def wait(self) -> int:
            await asyncio.sleep(10)
            return self.returncode if self.returncode is not None else 0

    hung: _HungClean | None = None

    async def fake_exec(*argv, **kwargs):
        nonlocal hung
        if len(argv) >= 3 and list(argv[1:3]) == ["conversations", "clean"]:
            clean_kwargs.append(kwargs)
            hung = _HungClean()
            return hung
        return _ok_proc()

    def fake_signal(pid, sig):
        if pid != 7777:
            return False
        if sig == 0:
            return hung is not None and hung.returncode is None
        clean_signals.append(sig)
        if hung is not None:
            hung.returncode = -sig
        return True

    monkeypatch.setattr(agy_mod, "_CLEANUP_TIMEOUT", 0.02)
    monkeypatch.setattr("asyncio.create_subprocess_exec", fake_exec)
    monkeypatch.setattr("aeview.harness.antigravity.which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(subproc, "signal_group", fake_signal)

    out = await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "log")
    assert out.review.verdict == "approve"
    assert clean_kwargs and clean_kwargs[0]["start_new_session"] is True
    assert signal.SIGTERM in clean_signals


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


async def test_usage_coerces_numeric_strings_and_floats(spawn, tmp_path):
    _, queue = spawn
    queue.append(_ok_proc(usage={"input_tokens": "120", "output_tokens": 35.0}))
    out = await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "log")
    assert out.review.verdict == "approve"
    assert out.usage.input_tokens == 120
    assert out.usage.output_tokens == 35
    assert out.usage.cost_usd == 0.0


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


async def test_missing_or_non_dict_usage_falls_back_to_zeroed_usage(spawn, tmp_path):
    _, queue = spawn
    # `usage=None` omits the usage key entirely.
    queue.append(_ok_proc(usage=None))
    out1 = await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "log1")
    assert out1.review.verdict == "approve"
    assert out1.usage.input_tokens == 0
    assert out1.usage.output_tokens == 0
    assert out1.usage.cost_usd == 0.0

    # Non-dict usage value (e.g. a string) also falls back cleanly.
    queue.append(_ok_proc(usage="unavailable"))
    out2 = await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "log2")
    assert out2.review.verdict == "approve"
    assert out2.usage.input_tokens == 0
    assert out2.usage.output_tokens == 0
    assert out2.usage.cost_usd == 0.0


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


async def test_communicate_jsonl_does_not_swallow_cancel_after_child_exit(spawn, tmp_path):
    _, queue = spawn

    class _CancelOnWait(_FakeProc):
        async def wait(self) -> int:
            task = asyncio.current_task()
            assert task is not None
            task.cancel("late cancel")
            return 0

    proc = _CancelOnWait(_jsonl(_init_event(), _result_event()), returncode=0)
    queue.append(proc)
    writer = EventLogWriter(tmp_path / "review.log", harness="antigravity", model="gemini-4-neon")

    async def runner() -> None:
        await subproc.communicate_jsonl(
            ["/bin/agy"],
            cwd=tmp_path,
            stdin_text="p\n",
            writer=writer,
            on_event=lambda _e: None,
            label="antigravity",
        )
        # Cancellation requested right as proc.wait() returned must still be pending, not
        # swallowed by communicate_jsonl's finally block.
        await asyncio.sleep(0)

    try:
        with pytest.raises(asyncio.CancelledError, match="late cancel"):
            await asyncio.create_task(runner())
    finally:
        writer.close()


async def test_communicate_jsonl_propagates_cancel_during_pending_task_drain(spawn, tmp_path):
    draining = asyncio.Event()
    stderr_finished = False
    task_ref: list[asyncio.Task[tuple[int, str]]] = []

    class _BoomStdout:
        async def read(self, _n: int = -1) -> bytes:
            await asyncio.sleep(0)
            raise RuntimeError("stdout exploded")

    class _SlowCancelStderr:
        async def read(self, _n: int = -1) -> bytes:
            nonlocal stderr_finished
            try:
                await asyncio.sleep(30)
                return b""
            except asyncio.CancelledError:
                draining.set()
                # Cancel outer communicate_jsonl task while it is draining pending I/O tasks.
                task_ref[0].cancel("cancel during drain")
                await asyncio.sleep(0)
                stderr_finished = True
                raise

    _, queue = spawn
    proc = _FakeProc(b"")
    proc.stdout = _BoomStdout()  # type: ignore[assignment]
    proc.stderr = _SlowCancelStderr()  # type: ignore[assignment]
    queue.append(proc)
    writer = EventLogWriter(tmp_path / "review.log", harness="antigravity", model="gemini-4-neon")
    try:
        task = asyncio.create_task(
            subproc.communicate_jsonl(
                ["/bin/agy"],
                cwd=tmp_path,
                stdin_text="p\n",
                writer=writer,
                on_event=lambda _e: None,
                label="antigravity",
            )
        )
        task_ref.append(task)
        with pytest.raises(asyncio.CancelledError, match="cancel during drain"):
            await task
        assert draining.is_set()
        assert stderr_finished is True
    finally:
        writer.close()


async def test_communicate_jsonl_kills_surviving_descendant_after_leader_exits(
    monkeypatch, tmp_path
):
    # Real subprocess: leader spawns a SIGTERM-ignoring descendant that inherits stdout, then the
    # leader exits immediately so asyncio sets proc.returncode while communicate_jsonl stays blocked
    # on stdout. Cancelling/timing out must still kill the surviving process group.
    child_ready = asyncio.Event()
    captured: list[asyncio.subprocess.Process] = []
    real_exec = asyncio.create_subprocess_exec
    real_kill_group = subproc.kill_group

    async def capturing_exec(*args, **kwargs):
        proc = await real_exec(*args, **kwargs)
        captured.append(proc)
        return proc

    async def fast_kill_group(proc, *, grace=2.0, check_group=False):
        await real_kill_group(proc, grace=min(grace, 0.05), check_group=check_group)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", capturing_exec)
    monkeypatch.setattr(subproc, "kill_group", fast_kill_group)

    child_script = (
        "import json, signal, sys, time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "print(json.dumps({'event': 'child_ready'}), flush=True); "
        "time.sleep(30)"
    )
    leader_script = (
        "import subprocess, sys; "
        f"subprocess.Popen([sys.executable, '-c', {child_script!r}], "
        "stdout=sys.stdout, stderr=sys.stderr); "
        "sys.exit(0)"
    )

    def on_event(ev: dict) -> None:
        if ev.get("event") == "child_ready":
            child_ready.set()

    writer = EventLogWriter(tmp_path / "review.log", harness="antigravity", model="gemini-4-neon")
    task = asyncio.create_task(
        subproc.communicate_jsonl(
            [sys.executable, "-c", leader_script],
            cwd=tmp_path,
            stdin_text="",
            writer=writer,
            on_event=on_event,
            label="antigravity",
        )
    )
    try:
        await asyncio.wait_for(child_ready.wait(), timeout=5.0)
        proc = captured[0]
        # Wait until asyncio reaps the exited leader while the descendant still holds stdout open.
        for _ in range(100):
            if proc.returncode is not None:
                break
            await asyncio.sleep(0.02)
        assert proc.returncode == 0
        assert subproc.signal_group(proc.pid, 0) is True

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        # Descendant must have been escalated to SIGKILL and removed from the process group.
        for _ in range(50):
            if not subproc.signal_group(proc.pid, 0):
                break
            await asyncio.sleep(0.02)
        assert subproc.signal_group(proc.pid, 0) is False
    finally:
        if captured:
            subproc.signal_group(captured[0].pid, signal.SIGKILL)
        writer.close()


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
    monkeypatch.setattr(subproc, "signal_group", lambda _pid, _sig: False)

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
