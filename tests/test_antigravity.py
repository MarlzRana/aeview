from __future__ import annotations

import asyncio
import json
import signal
import tempfile
from pathlib import Path

import pytest

from aeview.config import AntigravityHarnessSettings, Settings
from aeview.harness import antigravity as agy_mod
from aeview.harness import get_adapter, subproc
from aeview.harness.antigravity import (
    BUILTIN_ALLOWED_DOMAINS,
    AntigravityAdapter,
    _cleanup_conversation,
    resolve_allowed_domains,
    review_dirs,
)
from aeview.harness.base import AUTH_PROBE_TIMEOUT, AdapterError
from aeview.process import TIMED_OUT, ProcResult
from aeview.schema import duplicate_groups_json_schema
from conftest import FakeByteStream, FakeProc, FakeSink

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


def _ok_proc(
    payload: dict | None = _REVIEW,
    *,
    conv_id: str = "conv-123",
    usage: object = _OMIT,
    response: str = "reviewed",
    returncode: int = 0,
) -> FakeProc:
    return FakeProc(
        _jsonl(
            _init_event(conv_id),
            {"event": "step_update", "step_update": {"step_index": 0, "state": "DONE"}},
            _result_event(payload, conv_id=conv_id, usage=usage, response=response),
        ),
        returncode=returncode,
    )


@pytest.fixture
def spawn(aeview_home, monkeypatch):
    """Replace create_subprocess_exec with a queue of canned processes; capture calls + schemas."""
    del aeview_home
    calls: list[dict] = []
    queue: list[FakeProc] = []

    async def fake_exec(*argv, **kwargs):
        argv_list = list(argv)
        schema_snapshot = None
        if "--json-schema" in argv_list:
            schema_file = Path(argv_list[argv_list.index("--json-schema") + 1])
            if schema_file.exists():
                schema_snapshot = json.loads(schema_file.read_text(encoding="utf-8"))
        srt_settings_snapshot = None
        if argv_list and argv_list[0].endswith("srt") and "--settings" in argv_list:
            srt_file = Path(argv_list[argv_list.index("--settings") + 1])
            if srt_file.exists():
                srt_settings_snapshot = json.loads(srt_file.read_text(encoding="utf-8"))
        calls.append(
            {
                "argv": argv_list,
                "kwargs": kwargs,
                "schema": schema_snapshot,
                "srt_settings": srt_settings_snapshot,
            }
        )
        if queue:
            return queue.pop(0)
        # Default clean exit for trailing `agy conversations clean` calls when unqueued.
        if len(argv_list) >= 3 and argv_list[1:3] == ["conversations", "clean"]:
            return FakeProc(b"", returncode=0)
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
    tmp_dir, srt_settings_path = review_dirs(log)
    resolved_tmp = tmp_dir.resolve()
    assert argv[:5] == ["/bin/srt", "--settings", str(srt_settings_path), "--", "env"]
    agy_idx = argv.index("/bin/agy")
    env_assignments = argv[5:agy_idx]
    assert f"TMPDIR={resolved_tmp}" in env_assignments
    assert f"TMP={resolved_tmp}" in env_assignments
    assert f"TEMP={resolved_tmp}" in env_assignments

    agy_argv = argv[agy_idx:]
    assert agy_argv[0] == "/bin/agy"
    assert agy_argv[agy_argv.index("--model") + 1] == "gemini-4-neon"
    assert agy_argv[agy_argv.index("--input-format") + 1] == "stream-json"
    assert agy_argv[agy_argv.index("--output-format") + 1] == "stream-json"
    assert agy_argv[agy_argv.index("--effort") + 1] == "high"
    assert "--disable-slash-commands" in agy_argv
    assert run_call["kwargs"]["cwd"] == str(tmp_path)
    assert run_call["kwargs"]["env"] is None
    assert run_call["kwargs"]["start_new_session"] is True

    # Outer SRT sandbox settings: PTY + local binding + Google API domains + scoped write holes.
    srt = run_call["srt_settings"]
    assert srt["allowPty"] is True
    assert srt["network"] == {
        "allowedDomains": list(BUILTIN_ALLOWED_DOMAINS),
        "deniedDomains": [],
        "allowLocalBinding": True,
        "allowAllUnixSockets": True,
    }
    agy_home = (Path.home() / ".gemini" / "antigravity-cli").resolve()
    assert srt["filesystem"]["denyRead"] == []
    assert srt["filesystem"]["allowRead"] == []
    assert srt["filesystem"]["allowWrite"] == [f"{agy_home}/", f"{resolved_tmp}/"]
    assert srt["filesystem"]["denyWrite"] == [
        str(agy_home / "settings.json"),
        str(agy_home / "antigravity-oauth-token"),
        f"{agy_home / 'builtin'}/",
        f"{agy_home / 'plugins'}/",
    ]
    assert f"{agy_home / 'bin'}/" not in srt["filesystem"]["denyWrite"]

    # Inner agy session settings: allow read-only shell inside srt; deny writes/URLs/MCP.
    settings = json.loads(agy_argv[agy_argv.index("--settings") + 1])
    assert settings["toolPermission"] == "always-proceed"
    assert settings["allowNonWorkspaceAccess"] is True
    assert settings["enableTerminalSandbox"] is False
    deny = set(settings["permissions"]["deny"])
    assert deny == {
        "write_file(*)",
        "write_file(/)",
        "read_url(*)",
        "execute_url(*)",
        "mcp(*)",
    }

    # Schema file was present during invocation and deleted afterwards.
    assert "verdict" in run_call["schema"]["properties"]
    schema_path = Path(agy_argv[agy_argv.index("--json-schema") + 1])
    assert not schema_path.exists()

    # Prompt sent verbatim as a single NDJSON line with special JSON characters properly escaped.
    raw_stdin = proc.stdin.written.decode("utf-8")
    assert raw_stdin.endswith("\n")
    assert raw_stdin.count("\n") == 1
    assert json.loads(raw_stdin) == {"event": "user", "message": {"content": prompt}}
    assert proc.stdin.closed is True

    # Saved conversation was cleaned up after the run (directly via agy, outside srt).
    assert calls[1]["argv"] == ["/bin/agy", "conversations", "clean", "--yes", "--", "conv-123"]


def test_resolve_allowed_domains_extra_and_only():
    assert resolve_allowed_domains(AntigravityHarnessSettings()) == list(BUILTIN_ALLOWED_DOMAINS)
    assert resolve_allowed_domains(
        AntigravityHarnessSettings(
            extra_sandbox_allowed_domains=["googleapis.com", "proxy.internal"]
        )
    ) == [*BUILTIN_ALLOWED_DOMAINS, "proxy.internal"]
    assert resolve_allowed_domains(
        AntigravityHarnessSettings(
            extra_sandbox_allowed_domains=["ignored.internal"],
            only_sandbox_allowed_domains=["only.internal"],
        )
    ) == ["only.internal"]
    assert (
        resolve_allowed_domains(AntigravityHarnessSettings(only_sandbox_allowed_domains=[])) == []
    )


async def test_srt_settings_reads_harness_settings_and_wipes_stale_tmp(
    spawn, aeview_home, tmp_path
):
    _, queue = spawn
    settings_file = aeview_home / "settings.json"
    settings_file.parent.mkdir(parents=True, exist_ok=True)
    settings_file.write_text(
        json.dumps(
            {
                "harnessSettings": {
                    "antigravity": {"extraSandboxAllowedDomains": ["corp-gateway.internal"]}
                }
            }
        ),
        encoding="utf-8",
    )
    log = tmp_path / "inst" / "review.log"
    tmp_dir, srt_settings_path = review_dirs(log)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    stale = tmp_dir / "leftover.txt"
    stale.write_text("stale", encoding="utf-8")

    queue.append(_ok_proc())
    await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, log)
    assert not stale.exists()
    srt = json.loads(srt_settings_path.read_text(encoding="utf-8"))
    assert "corp-gateway.internal" in srt["network"]["allowedDomains"]


async def test_ssl_cert_file_injected_only_when_unset_and_system_bundle_exists(
    spawn, monkeypatch, tmp_path
):
    calls, queue = spawn
    bundle = tmp_path / "cert.pem"
    bundle.write_text("dummy", encoding="utf-8")
    monkeypatch.setattr(agy_mod, "_SYSTEM_SSL_CERT_FILE", bundle)

    # Unset SSL_CERT_FILE + existing bundle -> injected on inner env argv.
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    queue.append(_ok_proc())
    await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "r1" / "review.log")
    assert f"SSL_CERT_FILE={bundle}" in calls[0]["argv"]

    # Already set SSL_CERT_FILE -> not overridden.
    monkeypatch.setenv("SSL_CERT_FILE", "/custom/ca.pem")
    queue.append(_ok_proc())
    await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "r2" / "review.log")
    assert not any(arg.startswith("SSL_CERT_FILE=") for arg in calls[2]["argv"])

    # Unset SSL_CERT_FILE + missing bundle -> omitted.
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.setattr(agy_mod, "_SYSTEM_SSL_CERT_FILE", tmp_path / "missing.pem")
    queue.append(_ok_proc())
    await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "r3" / "review.log")
    assert not any(arg.startswith("SSL_CERT_FILE=") for arg in calls[4]["argv"])


def test_settings_parses_antigravity_harness_settings_camel_case():
    s = Settings.model_validate(
        {
            "harnessSettings": {
                "antigravity": {
                    "extraSandboxAllowedDomains": ["a.internal"],
                    "onlySandboxAllowedDomains": ["b.internal"],
                }
            }
        }
    )
    assert s.harness_settings.antigravity.extra_sandbox_allowed_domains == ["a.internal"]
    assert s.harness_settings.antigravity.only_sandbox_allowed_domains == ["b.internal"]


async def test_stdin_is_fed_concurrently_with_stdout(spawn, tmp_path):
    # A child that emits stdout only after reading stdin would deadlock if stdin were drained
    # sequentially after stdout (or vice versa on a >64 KB inline diff). Wait on stdin's write
    # event before yielding stdout and pin the PIPE spawn kwargs.
    calls, queue = spawn
    payload = _jsonl(_init_event(), _result_event())
    proc = FakeProc(b"")

    class _WaitForStdin(FakeByteStream):
        def __init__(self) -> None:
            super().__init__(payload)

        async def read(self, _n: int = -1) -> bytes:
            await proc.stdin.wrote.wait()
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
    queue.append(FakeProc(b""))  # clean
    queue.append(_ok_proc())
    queue.append(FakeProc(b""))  # clean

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
    assert which_calls == ["/opt/custom-agy", "srt"]
    assert calls[0]["argv"][0] == "srt"
    assert "/opt/custom-agy" in calls[0]["argv"]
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


async def test_missing_srt_is_non_transient(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "aeview.harness.antigravity.which",
        lambda name: None if name == "srt" else f"/bin/{name}",
    )
    with pytest.raises(AdapterError, match="srt not found") as ei:
        await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "log")
    assert ei.value.transient is False


async def test_spawn_file_not_found_error_reports_binary_not_found(
    aeview_home, monkeypatch, tmp_path
):
    del aeview_home

    async def fail_exec(*_a, **_k):
        raise FileNotFoundError("vanished")

    monkeypatch.setattr("asyncio.create_subprocess_exec", fail_exec)
    monkeypatch.setattr("aeview.harness.antigravity.which", lambda name: f"/bin/{name}")
    with pytest.raises(AdapterError, match="antigravity binary not found") as ei:
        await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "log")
    assert ei.value.transient is False


async def test_spawn_os_error_is_non_transient(aeview_home, monkeypatch, tmp_path):
    del aeview_home

    async def fail_exec(*_a, **_k):
        raise PermissionError("cannot execute")

    monkeypatch.setattr("asyncio.create_subprocess_exec", fail_exec)
    monkeypatch.setattr("aeview.harness.antigravity.which", lambda name: f"/bin/{name}")
    with pytest.raises(AdapterError, match="failed to start") as ei:
        await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "log")
    assert ei.value.transient is False


async def test_schema_file_mkstemp_oserror_is_normalized(aeview_home, monkeypatch, tmp_path):
    del aeview_home
    monkeypatch.setattr("aeview.harness.antigravity.which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(
        "aeview.harness.antigravity.tempfile.mkstemp",
        lambda **_k: (_ for _ in ()).throw(OSError("disk full")),
    )
    with pytest.raises(AdapterError, match="create schema file") as ei:
        await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "log")
    assert ei.value.transient is False


async def test_schema_file_dump_oserror_unlinks_tempfile_and_normalizes(
    aeview_home, monkeypatch, tmp_path
):
    del aeview_home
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
    queue.append(FakeProc(err_stream, stderr=b"generic stderr", returncode=1))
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
    queue.append(FakeProc(b"", stderr=b"timed out waiting", returncode=TIMED_OUT))
    with pytest.raises(AdapterError, match="timed out") as ei:
        await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "log")
    assert ei.value.transient is False


async def test_nonzero_exit_generic_is_non_transient_and_cleans_schema(spawn, tmp_path):
    calls, queue = spawn
    queue.append(FakeProc(b"", stderr=b"invalid model selection", returncode=1))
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
    queue.append(FakeProc(stream, returncode=0))
    with pytest.raises(AdapterError, match="overloaded") as ei:
        await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "log")
    assert ei.value.transient is True


async def test_result_status_error_on_rc0_falls_back_to_stderr(spawn, tmp_path):
    _, queue = spawn
    stream = _jsonl(_init_event(), _result_event(None, status="ERROR"))
    queue.append(FakeProc(stream, stderr=b"rate limit exceeded\n", returncode=0))
    with pytest.raises(AdapterError, match="rate limit exceeded") as ei:
        await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "log")
    assert ei.value.transient is True


async def test_result_status_error_with_structured_output_still_fails(spawn, tmp_path):
    _, queue = spawn
    stream = _jsonl(
        _init_event(),
        _result_event(_REVIEW, status="ERROR", error="schema reprompt exhausted"),
    )
    queue.append(FakeProc(stream, returncode=0))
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
    queue.append(FakeProc(stream, returncode=0))
    out = await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "log")
    assert out.review.verdict == "approve"
    assert out.raw == "final ok"


async def test_missing_result_event_is_non_transient(spawn, tmp_path):
    _, queue = spawn
    queue.append(FakeProc(_jsonl(_init_event()), returncode=0))
    with pytest.raises(AdapterError, match="no result event") as ei:
        await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "log")
    assert ei.value.transient is False


@pytest.mark.parametrize("bad_result", ["not-a-dict", None])
async def test_non_dict_result_value_raises_no_result_event_and_cleans_init_conversation(
    spawn, tmp_path, bad_result
):
    calls, queue = spawn
    stream = _jsonl(
        _init_event("conv-init-only"),
        {"event": "result", "result": bad_result},
    )
    queue.append(FakeProc(stream, returncode=0))
    with pytest.raises(AdapterError, match="no result event") as ei:
        await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "log")
    assert ei.value.transient is False
    assert calls[1]["argv"] == [
        "/bin/agy",
        "conversations",
        "clean",
        "--yes",
        "--",
        "conv-init-only",
    ]


async def test_missing_structured_output_is_non_transient(spawn, tmp_path):
    _, queue = spawn
    queue.append(FakeProc(_jsonl(_init_event(), _result_event(None)), returncode=0))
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
    class _Broken(FakeSink):
        def write(self, data: bytes) -> None:
            del data
            raise exc_type("pipe closed")

    _, queue = spawn
    proc = FakeProc(b"", stderr=b"rate limit hit, try again", returncode=1)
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
    proc = FakeProc(b"")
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
    proc = FakeProc(b"")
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


async def test_timeout_fails_fast_and_cleans_up_conversation(aeview_home, monkeypatch, tmp_path):
    del aeview_home
    calls: list[list[str]] = []
    seen_signals: list[int] = []
    init_bytes = _jsonl(_init_event("conv-timeout"))

    class _SlowProc(FakeProc):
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
            return FakeProc(b"", returncode=0)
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


async def test_cancelled_error_propagates_signals_group_and_cleans_up(
    aeview_home, monkeypatch, tmp_path
):
    del aeview_home
    started = asyncio.Event()
    seen_signals: list[int] = []
    cleanup_calls: list[list[str]] = []

    class _Hang(FakeProc):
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
            return FakeProc(b"", returncode=0)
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


async def test_cleanup_timeout_kills_hung_clean_subprocess(aeview_home, monkeypatch, tmp_path):
    del aeview_home
    clean_kwargs: list[dict] = []
    clean_signals: list[int] = []

    class _HungClean(FakeProc):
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
    queue.append(FakeProc(stream))
    await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "log")
    assert calls[1]["argv"] == ["/bin/agy", "conversations", "clean", "--yes", "--", "real-conv-id"]


@pytest.mark.parametrize(
    ("events", "expected_id"),
    [
        (
            [
                _init_event("from-init"),
                {"event": "result", "result": {"status": "SUCCESS", "structured_output": _REVIEW}},
            ],
            "from-init",
        ),
        (
            [
                {"event": "init", "init": {"model": "gemini-4-neon"}},
                {
                    "event": "result",
                    "result": {
                        "conversation_id": "from-nested-result",
                        "status": "SUCCESS",
                        "structured_output": _REVIEW,
                    },
                },
            ],
            "from-nested-result",
        ),
        (
            [
                {"event": "init", "init": {"model": "gemini-4-neon"}},
                {
                    "event": "result",
                    "conversation_id": "from-top-result",
                    "result": {"status": "SUCCESS", "structured_output": _REVIEW},
                },
            ],
            "from-top-result",
        ),
        (
            [
                {"event": "init", "init": {"model": "gemini-4-neon"}},
                {
                    "event": "result",
                    "conversation_id": "from-top-result",
                    "result": {
                        "conversation_id": "from-nested-result",
                        "status": "SUCCESS",
                        "structured_output": _REVIEW,
                    },
                },
            ],
            "from-nested-result",
        ),
    ],
)
async def test_cleanup_extracts_conversation_id_from_each_source(
    spawn, tmp_path, events, expected_id
):
    calls, queue = spawn
    queue.append(FakeProc(_jsonl(*events)))
    await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "log")
    assert calls[1]["argv"] == ["/bin/agy", "conversations", "clean", "--yes", "--", expected_id]


async def test_non_string_or_missing_response_defaults_raw_to_empty(spawn, tmp_path):
    _, queue = spawn
    non_str_stream = _jsonl(
        _init_event(),
        {
            "event": "result",
            "result": {
                "conversation_id": "conv-123",
                "status": "SUCCESS",
                "response": {"unexpected": True},
                "structured_output": _REVIEW,
            },
        },
    )
    queue.append(FakeProc(non_str_stream))
    out1 = await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "log1")
    assert out1.raw == ""

    missing_stream = _jsonl(
        _init_event(),
        {
            "event": "result",
            "result": {
                "conversation_id": "conv-123",
                "status": "SUCCESS",
                "structured_output": _REVIEW,
            },
        },
    )
    queue.append(FakeProc(missing_stream))
    out2 = await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "log2")
    assert out2.raw == ""


async def test_usage_coerces_numeric_strings_and_floats(spawn, tmp_path):
    _, queue = spawn
    queue.append(_ok_proc(usage={"input_tokens": "120", "output_tokens": 35.0}))
    out = await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "log")
    assert out.review.verdict == "approve"
    assert out.usage.input_tokens == 120
    assert out.usage.output_tokens == 35
    assert out.usage.cost_usd == 0.0

    # Decimal strings (e.g. "35.0") also coerce cleanly instead of defaulting to 0.
    queue.append(_ok_proc(usage={"input_tokens": "120.0", "output_tokens": "35.9"}))
    out2 = await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "log2")
    assert out2.usage.input_tokens == 120
    assert out2.usage.output_tokens == 35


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

    # Non-finite floats and strings (Infinity -> OverflowError, NaN -> ValueError) default to 0.
    queue.append(_ok_proc(usage={"input_tokens": float("inf"), "output_tokens": float("nan")}))
    out3 = await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "log3")
    assert out3.usage.input_tokens == 0
    assert out3.usage.output_tokens == 0

    queue.append(_ok_proc(usage={"input_tokens": "inf", "output_tokens": "nan"}))
    out4 = await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "log4")
    assert out4.usage.input_tokens == 0
    assert out4.usage.output_tokens == 0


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
    aeview_home, monkeypatch, tmp_path
):
    del aeview_home
    monkeypatch.setattr("aeview.harness.antigravity.which", lambda name: f"/bin/{name}")
    log = tmp_path / "review.log"
    # Non-JSON-serializable schema triggers TypeError in json.dump inside _schema_file.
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
    proc = FakeProc(b"")
    proc.stdout = _BoomStdout()  # type: ignore[assignment]
    proc.stderr = _HangingStderr()  # type: ignore[assignment]
    queue.append(proc)

    with pytest.raises(AdapterError, match="stdout exploded"):
        await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "log")
    assert stderr_cancelled is True


async def test_writer_closed_before_conversation_cleanup(aeview_home, monkeypatch, tmp_path):
    del aeview_home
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


def test_preflight_fails_when_srt_missing(monkeypatch):
    monkeypatch.setattr(
        "aeview.harness.antigravity.which",
        lambda name: None if name == "srt" else f"/bin/{name}",
    )
    pf = AntigravityAdapter().preflight()
    assert pf.status == "fail"
    assert "srt" in pf.detail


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
