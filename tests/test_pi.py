from __future__ import annotations

import asyncio
import json
import signal
from pathlib import Path

import pytest

from aeview.config import PiHarnessSettings, Settings
from aeview.harness import get_adapter
from aeview.harness.base import AdapterError
from aeview.harness.pi import (
    BUILTIN_ALLOWED_DOMAINS,
    PiAdapter,
    _last_assistant_text,
    _seed_agent_dir,
    _stream_error,
    _usage_from_events,
    resolve_allowed_domains,
    review_dirs,
)
from aeview.harness.prompt_schema import RETRY_SUFFIX
from aeview.process import ProcResult

_REVIEW = {"verdict": "approve", "summary": "ok", "findings": [], "next_steps": []}


def _message_end(
    text: str, *, usage: dict | None = None, stop: str = "stop", error: str | None = None
) -> dict:
    message = {
        "role": "assistant",
        "content": [{"type": "text", "text": text}],
        "stopReason": stop,
    }
    if usage is not None:
        message["usage"] = usage
    if error is not None:
        message["errorMessage"] = error
    return {"type": "message_end", "message": message}


class _FakeProc:
    """Minimal asyncio subprocess stand-in: stdin is a sink, stdout/stderr are byte streams."""

    def __init__(self, stdout: bytes, stderr: bytes = b"", returncode: int = 0) -> None:
        self.stdin = _Sink()
        self.stdout = _ByteStream(stdout)
        self.stderr = _ByteStream(stderr)
        self.returncode = returncode
        self.pid = 4242
        self.killed = False
        self.terminated = False
        self.signals: list[str] = []

    def terminate(self) -> None:
        self.terminated = True
        self.signals.append("term")
        if self.returncode is None:
            self.returncode = -15

    def kill(self) -> None:
        self.killed = True
        self.signals.append("kill")
        if self.returncode is None:
            self.returncode = -9

    async def wait(self) -> int:
        return self.returncode if self.returncode is not None else 0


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


@pytest.fixture
def spawn(monkeypatch):
    """Replace create_subprocess_exec with a queue of canned processes; capture argv."""
    calls: list[dict] = []
    queue: list[_FakeProc] = []

    async def fake_exec(*argv, **kwargs):
        calls.append({"argv": list(argv), "kwargs": kwargs})
        if not queue:
            raise AssertionError("spawn queue empty")
        return queue.pop(0)

    monkeypatch.setattr("asyncio.create_subprocess_exec", fake_exec)
    # Don't require real binaries on PATH or signal real OS PIDs for run tests.
    monkeypatch.setattr("aeview.harness.pi.which", lambda name: f"/bin/{name}")
    monkeypatch.setattr("aeview.harness.subproc.signal_group", lambda _pid, _sig: False)
    return calls, queue


def _jsonl(*events: dict) -> bytes:
    return b"".join(json.dumps(e).encode() + b"\n" for e in events)


def _ok_proc(payload: dict | None = None, *, usage: dict | None = None) -> _FakeProc:
    body = json.dumps(payload if payload is not None else _REVIEW)
    u = usage or {"input": 10, "output": 4, "cost": {"total": 0.02}}
    return _FakeProc(_jsonl(_message_end(body, usage=u)))


# --- allowlist resolution -------------------------------------------------------------


def test_resolve_allowed_domains_default_is_builtin():
    assert resolve_allowed_domains(PiHarnessSettings()) == list(BUILTIN_ALLOWED_DOMAINS)


def test_resolve_allowed_domains_extra_unions():
    s = PiHarnessSettings(extra_sandbox_allowed_domains=["my-proxy.internal", "api.x.ai"])
    out = resolve_allowed_domains(s)
    assert out[-1] == "my-proxy.internal"
    assert out.count("api.x.ai") == 1  # already in built-in; not duplicated
    assert "api.anthropic.com" in out


def test_resolve_allowed_domains_only_replaces_and_ignores_extra():
    s = PiHarnessSettings(
        extra_sandbox_allowed_domains=["should-be-ignored.example"],
        only_sandbox_allowed_domains=["only.example"],
    )
    assert resolve_allowed_domains(s) == ["only.example"]


def test_resolve_allowed_domains_only_empty_is_no_network():
    s = PiHarnessSettings(only_sandbox_allowed_domains=[])
    assert resolve_allowed_domains(s) == []


def test_settings_harness_settings_roundtrip():
    s = Settings.model_validate(
        {
            "harnessSettings": {
                "pi": {
                    "extraSandboxAllowedDomains": ["proxy.internal"],
                    "onlySandboxAllowedDomains": None,
                },
                "claude": {"ignored": True},  # extra="ignore" on the bag
            }
        }
    )
    assert s.harness_settings.pi.extra_sandbox_allowed_domains == ["proxy.internal"]
    assert s.harness_settings.pi.only_sandbox_allowed_domains is None


def test_pi_harness_settings_rejects_unknown_key():
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        PiHarnessSettings.model_validate({"notAField": 1})


# --- paths / isolation ----------------------------------------------------------------


def test_review_dirs_are_siblings_of_the_log(tmp_path):
    log = tmp_path / "reviewers" / "default" / "pi-xai-grok" / "review.log"
    session_dir, agent_dir, tmp_dir, settings_path = review_dirs(log)
    assert session_dir == log.parent / "pi-session"
    assert agent_dir == log.parent / "pi-agent"
    assert tmp_dir == log.parent / "pi-tmp"
    assert settings_path == log.parent / "srt-settings.json"


def test_two_reviews_get_distinct_session_dirs(tmp_path):
    a = tmp_path / "run" / "reviewers" / "default" / "pi-a" / "review.log"
    b = tmp_path / "run" / "reviewers" / "default" / "pi-b" / "review.log"
    sa, aa, ta, _ = review_dirs(a)
    sb, ab, tb, _ = review_dirs(b)
    assert sa != sb and aa != ab and ta != tb
    assert sa.parent != sb.parent


# --- spawn / argv / sandbox -----------------------------------------------------------


async def test_argv_and_srt_settings(spawn, aeview_home, tmp_path):
    calls, queue = spawn
    queue.append(_ok_proc())
    log = tmp_path / "inst" / "review.log"
    log.parent.mkdir()
    out = await PiAdapter().run("REVIEW", "xai/grok-4.6", tmp_path, log, thinking="high")
    assert out.review.verdict == "approve"

    argv = calls[0]["argv"]
    assert argv[0] == "/bin/srt"
    assert argv[1:4] == ["--settings", str(log.parent / "srt-settings.json"), "--"]
    assert argv[4] == "env"
    assert argv[5] == f"TMPDIR={log.parent / 'pi-tmp'}"
    assert argv[8] == "/bin/pi"
    assert argv[9:12] == ["-p", "--mode", "json"]
    assert "--session-dir" in argv and argv[argv.index("--session-dir") + 1] == str(
        log.parent / "pi-session"
    )
    assert argv[argv.index("--session-id") + 1] == "aeview"
    tools = argv[argv.index("--tools") + 1]
    assert tools == "read,grep,find,ls,bash"
    assert "edit" not in tools
    assert "write" not in tools
    assert argv[argv.index("--model") + 1] == "xai/grok-4.6"
    assert argv[argv.index("--thinking") + 1] == "high"
    from aeview.harness.pi import _SYSTEM_PROMPT

    assert argv[argv.index("--system-prompt") + 1] == _SYSTEM_PROMPT
    for flag in (
        "--no-extensions",
        "--no-skills",
        "--no-prompt-templates",
        "--no-themes",
        "--no-context-files",
        "--no-approve",
    ):
        assert flag in argv
    assert calls[0]["kwargs"]["cwd"] == str(tmp_path)

    settings = json.loads((log.parent / "srt-settings.json").read_text())
    assert settings["filesystem"]["denyRead"] == []
    assert settings["filesystem"]["denyWrite"] == []
    allow = settings["filesystem"]["allowWrite"]
    session = str((log.parent / "pi-session").resolve()) + "/"
    agent = str((log.parent / "pi-agent").resolve()) + "/"
    tmp = str((log.parent / "pi-tmp").resolve()) + "/"
    assert allow == [session, agent, tmp]
    assert "/tmp/" not in allow
    assert "api.x.ai" in settings["network"]["allowedDomains"]
    assert "localhost" not in settings["network"]["allowedDomains"]
    assert (log.parent / "pi-session").is_dir()
    assert (log.parent / "pi-agent").is_dir()
    assert (log.parent / "pi-tmp").is_dir()
    env = calls[0]["kwargs"]["env"]
    assert env["PI_CODING_AGENT_DIR"] == str(log.parent / "pi-agent")
    assert env.get("TMPDIR") != str(log.parent / "pi-tmp")
    assert calls[0]["kwargs"]["start_new_session"] is True


async def test_default_thinking_omits_flag(spawn, aeview_home, tmp_path):
    calls, queue = spawn
    queue.append(_ok_proc())
    log = tmp_path / "inst" / "review.log"
    log.parent.mkdir()
    await PiAdapter().run("p", "xai/grok-4.6", tmp_path, log, thinking="default")
    assert "--thinking" not in calls[0]["argv"]


async def test_invalid_thinking_fails_fast(tmp_path):
    with pytest.raises(AdapterError, match="thinking"):
        await PiAdapter().run("p", "xai/grok-4.6", tmp_path, tmp_path / "log", thinking="nope")


async def test_seeded_settings_drop_packages(spawn, aeview_home, tmp_path, monkeypatch):
    home = tmp_path / "userhome"
    agent = home / ".pi" / "agent"
    agent.mkdir(parents=True)
    (agent / "settings.json").write_text(
        json.dumps({"packages": ["npm:pi-rewind"], "theme": "dark"}) + "\n"
    )
    (agent / "auth.json").write_text("{}")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    _, queue = spawn
    queue.append(_ok_proc())
    log = tmp_path / "inst" / "review.log"
    log.parent.mkdir()
    await PiAdapter().run("p", "xai/grok-4.6", tmp_path, log)
    seeded = json.loads((log.parent / "pi-agent" / "settings.json").read_text())
    assert "packages" not in seeded
    assert seeded["theme"] == "dark"
    # Secrets are scrubbed after the invocation so they don't persist in the run tree.
    assert not (log.parent / "pi-agent" / "auth.json").exists()


async def test_srt_settings_honor_extra_and_only(spawn, aeview_home, tmp_path):
    aeview_home.mkdir(parents=True, exist_ok=True)
    (aeview_home / "settings.json").write_text(
        json.dumps({"harnessSettings": {"pi": {"extraSandboxAllowedDomains": ["proxy.internal"]}}})
    )
    _, queue = spawn
    queue.append(_ok_proc())
    log = tmp_path / "inst" / "review.log"
    log.parent.mkdir()
    await PiAdapter().run("p", "xai/grok-4.6", tmp_path, log)
    domains = json.loads((log.parent / "srt-settings.json").read_text())["network"][
        "allowedDomains"
    ]
    assert "proxy.internal" in domains
    assert "api.x.ai" in domains

    (aeview_home / "settings.json").write_text(
        json.dumps({"harnessSettings": {"pi": {"onlySandboxAllowedDomains": []}}})
    )
    queue.append(_ok_proc())
    log2 = tmp_path / "inst2" / "review.log"
    log2.parent.mkdir()
    await PiAdapter().run("p", "xai/grok-4.6", tmp_path, log2)
    assert (
        json.loads((log2.parent / "srt-settings.json").read_text())["network"]["allowedDomains"]
        == []
    )


async def test_wipe_only_this_review_session(spawn, aeview_home, tmp_path):
    _, queue = spawn
    queue.append(_ok_proc())
    mine = tmp_path / "a" / "review.log"
    sibling = tmp_path / "b" / "pi-session"
    mine.parent.mkdir()
    sibling.mkdir(parents=True)
    (sibling / "keep.txt").write_text("other review")
    stale = mine.parent / "pi-session"
    stale.mkdir()
    (stale / "old.jsonl").write_text("stale")
    await PiAdapter().run("p", "xai/grok-4.6", tmp_path, mine)
    assert not (stale / "old.jsonl").exists()  # wiped
    assert (sibling / "keep.txt").read_text() == "other review"  # sibling untouched


async def test_usage_and_cost_from_message_end(spawn, aeview_home, tmp_path):
    _, queue = spawn
    queue.append(_ok_proc(usage={"input": 100, "output": 40, "cost": {"total": 0.25}}))
    log = tmp_path / "inst" / "review.log"
    log.parent.mkdir()
    out = await PiAdapter().run("p", "xai/grok-4.6", tmp_path, log)
    assert out.usage.input_tokens == 100
    assert out.usage.output_tokens == 40
    assert out.usage.cost_usd == 0.25


async def test_binary_override_is_resolved_via_which(spawn, aeview_home, tmp_path, monkeypatch):
    calls, queue = spawn
    queue.append(_ok_proc())
    log = tmp_path / "inst" / "review.log"
    log.parent.mkdir()
    asked: list[str] = []

    def fake_which(name: str) -> str:
        asked.append(name)
        return f"/resolved/{name}"

    monkeypatch.setattr("aeview.harness.pi.which", fake_which)
    await PiAdapter("/opt/custom-pi").run("p", "xai/grok-4.6", tmp_path, log)
    assert "/opt/custom-pi" in asked
    assert "srt" in asked
    assert calls[0]["argv"][0] == "/resolved/srt"
    assert calls[0]["argv"][8] == "/resolved//opt/custom-pi"


def test_get_adapter_forwards_override():
    adapter = get_adapter("pi", "/x/pi")
    assert adapter.binary == "/x/pi"
    assert adapter.schema_support == "prompt"


# --- re-prompt ------------------------------------------------------------------------


async def test_invalid_json_reprompts_once_same_session(spawn, aeview_home, tmp_path):
    calls, queue = spawn
    session_dir = tmp_path / "inst" / "pi-session"
    first = _FakeProc(_jsonl(_message_end("not json")))
    orig_wait = first.wait

    async def plant_and_wait() -> int:
        (session_dir / "kept").write_text("session survived")
        return await orig_wait()

    first.wait = plant_and_wait  # type: ignore[method-assign]
    second = _ok_proc()
    queue.extend([first, second])
    log = tmp_path / "inst" / "review.log"
    log.parent.mkdir()
    out = await PiAdapter().run("REVIEW", "xai/grok-4.6", tmp_path, log)
    assert out.review.verdict == "approve"
    assert len(calls) == 2
    session = str(session_dir)
    assert calls[0]["argv"][calls[0]["argv"].index("--session-dir") + 1] == session
    assert calls[1]["argv"][calls[1]["argv"].index("--session-dir") + 1] == session
    assert b"Required output format" in bytes(first.stdin.written)
    assert bytes(second.stdin.written).decode() == RETRY_SUFFIX
    assert (session_dir / "kept").read_text() == "session survived"


async def test_two_invalid_answers_fail(spawn, aeview_home, tmp_path):
    _, queue = spawn
    queue.append(_FakeProc(_jsonl(_message_end("nope"))))
    queue.append(_FakeProc(_jsonl(_message_end("still nope"))))
    log = tmp_path / "inst" / "review.log"
    log.parent.mkdir()
    with pytest.raises(AdapterError, match="matching the schema"):
        await PiAdapter().run("p", "xai/grok-4.6", tmp_path, log)


async def test_schema_invalid_payload_reprompts(spawn, aeview_home, tmp_path):
    calls, queue = spawn
    queue.append(_ok_proc({"summary": "no verdict"}))
    queue.append(_ok_proc())
    log = tmp_path / "inst" / "review.log"
    log.parent.mkdir()
    out = await PiAdapter().run("p", "xai/grok-4.6", tmp_path, log)
    assert out.review.verdict == "approve"
    assert len(calls) == 2


# --- errors ---------------------------------------------------------------------------


async def test_nonzero_exit_is_adapter_error(spawn, aeview_home, tmp_path):
    _, queue = spawn
    queue.append(_FakeProc(b"", stderr=b"auth failed", returncode=1))
    log = tmp_path / "inst" / "review.log"
    log.parent.mkdir()
    with pytest.raises(AdapterError, match="exited 1") as ei:
        await PiAdapter().run("p", "xai/grok-4.6", tmp_path, log)
    assert ei.value.transient is False


async def test_rate_limit_exit_is_transient(spawn, aeview_home, tmp_path):
    _, queue = spawn
    queue.append(_FakeProc(b"", stderr=b"rate limit hit, try again", returncode=1))
    log = tmp_path / "inst" / "review.log"
    log.parent.mkdir()
    with pytest.raises(AdapterError) as ei:
        await PiAdapter().run("p", "xai/grok-4.6", tmp_path, log)
    assert ei.value.transient is True


async def test_stream_error_stop_reason(spawn, aeview_home, tmp_path):
    _, queue = spawn
    queue.append(_FakeProc(_jsonl(_message_end("x", stop="error", error="overloaded, try again"))))
    log = tmp_path / "inst" / "review.log"
    log.parent.mkdir()
    with pytest.raises(AdapterError, match="overloaded") as ei:
        await PiAdapter().run("p", "xai/grok-4.6", tmp_path, log)
    assert ei.value.transient is True


async def test_stdin_is_fed_concurrently_with_stdout(spawn, aeview_home, tmp_path):
    # A child that only emits stdout after it has read stdin would deadlock if we drained
    # first. The fake stdout waits on the sink's write event before yielding.
    calls, queue = spawn
    body = json.dumps(_REVIEW)
    payload = _jsonl(_message_end(body, usage={"input": 1, "output": 1}))
    proc = _FakeProc(b"")

    class _WaitForStdin(_ByteStream):
        def __init__(self) -> None:
            super().__init__(payload)

        async def read(self, _n: int = -1) -> bytes:
            await proc.stdin._wrote.wait()
            return await super().read(_n)

    proc.stdout = _WaitForStdin()
    queue.append(proc)
    log = tmp_path / "inst" / "review.log"
    log.parent.mkdir()
    out = await PiAdapter().run("REVIEW PROMPT", "xai/grok-4.6", tmp_path, log)
    assert out.review.verdict == "approve"
    assert b"REVIEW PROMPT" in bytes(proc.stdin.written)
    assert proc.stdin.closed
    assert calls  # spawned


async def test_cancel_reaps_the_child(monkeypatch, aeview_home, tmp_path):
    from aeview.harness import subproc

    started = asyncio.Event()
    seen: list = []

    class _Hang(_FakeProc):
        def __init__(self) -> None:
            super().__init__(b"", returncode=None)

        async def wait(self) -> int:
            started.set()
            await asyncio.sleep(30)
            return self.returncode if self.returncode is not None else 0

    hang: _Hang | None = None

    async def hang_exec(*_a, **_k):
        nonlocal hang
        hang = _Hang()
        return hang

    def fake_signal(pid, sig):
        del pid
        if sig == 0:
            return hang is not None and hang.returncode is None
        seen.append(sig)
        if hang is not None:
            hang.returncode = -sig
        return True

    monkeypatch.setattr("asyncio.create_subprocess_exec", hang_exec)
    monkeypatch.setattr("aeview.harness.pi.which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(subproc, "signal_group", fake_signal)
    log = tmp_path / "inst" / "review.log"
    log.parent.mkdir()
    task = asyncio.create_task(PiAdapter().run("p", "xai/grok-4.6", tmp_path, log))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert hang is not None
    assert signal.SIGTERM in seen


async def test_seeded_auth_is_readonly_and_not_written_back(
    spawn, aeview_home, tmp_path, monkeypatch
):
    home = tmp_path / "userhome"
    agent = home / ".pi" / "agent"
    agent.mkdir(parents=True)
    (agent / "auth.json").write_text('{"old": true}')
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    _, queue = spawn
    queue.append(_ok_proc())
    log = tmp_path / "inst" / "review.log"
    log.parent.mkdir()
    await PiAdapter().run("p", "xai/grok-4.6", tmp_path, log)
    # User's real auth is untouched (we never write a sandbox file back).
    assert json.loads((agent / "auth.json").read_text()) == {"old": True}
    assert not (log.parent / "pi-agent" / "auth.json").exists()


async def test_kill_sends_term_before_kill(monkeypatch):
    from aeview.harness import subproc
    from aeview.harness.subproc import kill_group

    seen: list = []

    def fake_signal(pid, sig):
        del pid
        if sig == 0:
            return proc.returncode is None
        seen.append(sig)
        if sig == signal.SIGTERM:
            proc.returncode = -15
        return True

    proc = _FakeProc(b"", returncode=None)
    proc.pid = 4242
    monkeypatch.setattr(subproc, "signal_group", fake_signal)
    await kill_group(proc)  # type: ignore[arg-type]
    assert seen == [signal.SIGTERM]


async def test_kill_escalates_to_sigkill_when_term_is_ignored(monkeypatch):
    from aeview.harness import subproc
    from aeview.harness.subproc import kill_group

    seen: list = []

    def fake_signal(pid, sig):
        del pid
        if sig == 0:
            return signal.SIGKILL not in seen
        seen.append(sig)
        return True

    async def expire(_awaitable, timeout=None):
        raise TimeoutError

    proc = _FakeProc(b"", returncode=None)
    proc.pid = 4242
    monkeypatch.setattr(subproc, "signal_group", fake_signal)
    monkeypatch.setattr(subproc.asyncio, "wait_for", expire)
    await kill_group(proc, grace=0.01)  # type: ignore[arg-type]
    assert seen == [signal.SIGTERM, signal.SIGKILL]


async def test_kill_escalates_on_cancelled_wait(monkeypatch):
    from aeview.harness import subproc
    from aeview.harness.subproc import kill_group

    seen: list = []

    def fake_signal(pid, sig):
        del pid
        if sig == 0:
            return signal.SIGKILL not in seen
        seen.append(sig)
        return True

    async def cancelled(_awaitable, timeout=None):
        raise asyncio.CancelledError

    proc = _FakeProc(b"", returncode=None)
    proc.pid = 4242
    monkeypatch.setattr(subproc, "signal_group", fake_signal)
    monkeypatch.setattr(subproc.asyncio, "wait_for", cancelled)
    with pytest.raises(asyncio.CancelledError):
        await kill_group(proc)  # type: ignore[arg-type]
    assert seen == [signal.SIGTERM, signal.SIGKILL]


async def test_timeout_is_fail_fast(monkeypatch, aeview_home, tmp_path):
    async def hang_exec(*_a, **_k):
        class P(_FakeProc):
            def __init__(self) -> None:
                super().__init__(b"")

            async def wait(self) -> int:
                await asyncio.sleep(10)
                return 0

        return P()

    monkeypatch.setattr("asyncio.create_subprocess_exec", hang_exec)
    monkeypatch.setattr("aeview.harness.pi.which", lambda name: f"/bin/{name}")
    monkeypatch.setattr("aeview.harness.subproc.signal_group", lambda _pid, _sig: False)
    log = tmp_path / "inst" / "review.log"
    log.parent.mkdir()
    with pytest.raises(AdapterError, match="timed out") as ei:
        await PiAdapter().run("p", "xai/grok-4.6", tmp_path, log, timeout=0.01)
    assert ei.value.transient is False


async def test_missing_pi_is_non_transient(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "aeview.harness.pi.which", lambda name: None if name == "pi" else f"/bin/{name}"
    )
    with pytest.raises(AdapterError, match="pi binary not found") as ei:
        await PiAdapter().run("p", "xai/grok-4.6", tmp_path, tmp_path / "log")
    assert ei.value.transient is False


async def test_missing_srt_is_non_transient(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "aeview.harness.pi.which", lambda name: None if name == "srt" else f"/bin/{name}"
    )
    with pytest.raises(AdapterError, match="srt not found") as ei:
        await PiAdapter().run("p", "xai/grok-4.6", tmp_path, tmp_path / "log")
    assert ei.value.transient is False


# --- event helpers --------------------------------------------------------------------


def test_last_assistant_text_takes_the_last_message_end():
    events = [
        _message_end("first"),
        {"type": "agent_start"},
        _message_end("second"),
    ]
    assert _last_assistant_text(events) == "second"


def test_last_assistant_text_string_content_and_joined_blocks():
    string_msg = {
        "type": "message_end",
        "message": {"role": "assistant", "content": '{"verdict": "approve"}'},
    }
    assert _last_assistant_text([string_msg]) == '{"verdict": "approve"}'
    multi = {
        "type": "message_end",
        "message": {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "{"},
                {"type": "text", "text": "}"},
            ],
        },
    }
    assert _last_assistant_text([multi]) == "{}"


def test_usage_sums_assistant_message_ends():
    events = [
        _message_end("a", usage={"input": 5, "output": 1, "cost": {"total": 0.1}}),
        _message_end("b", usage={"input": 7, "output": 2, "cost": {"total": 0.2}}),
    ]
    u = _usage_from_events(events)
    assert u.input_tokens == 12
    assert u.output_tokens == 3
    assert u.cost_usd == pytest.approx(0.3)


def test_usage_does_not_double_count_update_then_end():
    update = {
        "type": "message_update",
        "usage": {"input": 100, "output": 40, "cost": {"total": 0.25}},
    }
    end = _message_end("ok", usage={"input": 100, "output": 40, "cost": {"total": 0.25}})
    u = _usage_from_events([update, end])
    assert u.input_tokens == 100
    assert u.output_tokens == 40
    assert u.cost_usd == pytest.approx(0.25)


def test_usage_falls_back_to_last_update_when_no_end():
    events = [
        {"type": "message_update", "usage": {"input": 10, "output": 1, "cost": 0.01}},
        {"type": "message_update", "usage": {"input": 50, "output": 8, "cost": 0.05}},
    ]
    u = _usage_from_events(events)
    assert u.input_tokens == 50
    assert u.output_tokens == 8
    assert u.cost_usd == pytest.approx(0.05)


def test_seed_agent_dir_chmods_secrets(tmp_path, monkeypatch):
    home = tmp_path / "home"
    src = home / ".pi" / "agent"
    src.mkdir(parents=True)
    (src / "auth.json").write_text("{}")
    (src / "models.json").write_text("{}")
    (src / "settings.json").write_text("{}")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    dest = tmp_path / "pi-agent"
    _seed_agent_dir(dest)
    assert oct((dest / "auth.json").stat().st_mode)[-3:] == "600"
    assert oct((dest / "models.json").stat().st_mode)[-3:] == "600"


async def test_secrets_are_scrubbed_on_failure(spawn, aeview_home, tmp_path, monkeypatch):
    home = tmp_path / "userhome"
    agent = home / ".pi" / "agent"
    agent.mkdir(parents=True)
    (agent / "auth.json").write_text('{"k": 1}')
    (agent / "models.json").write_text("{}")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    _, queue = spawn
    queue.append(_FakeProc(b"", stderr=b"auth failed", returncode=1))
    log = tmp_path / "inst" / "review.log"
    log.parent.mkdir()
    with pytest.raises(AdapterError):
        await PiAdapter().run("p", "xai/grok-4.6", tmp_path, log)
    assert not (log.parent / "pi-agent" / "auth.json").exists()
    assert not (log.parent / "pi-agent" / "models.json").exists()
    assert json.loads((agent / "auth.json").read_text()) == {"k": 1}


async def test_broken_pipe_on_stdin_surfaces_child_exit(spawn, aeview_home, tmp_path):
    class _Broken(_Sink):
        def write(self, _data: bytes) -> None:
            raise BrokenPipeError("broken")

    _, queue = spawn
    proc = _FakeProc(b"", stderr=b"rate limit hit, try again", returncode=1)
    proc.stdin = _Broken()
    queue.append(proc)
    log = tmp_path / "inst" / "review.log"
    log.parent.mkdir()
    with pytest.raises(AdapterError, match="rate limit") as ei:
        await PiAdapter().run("p", "xai/grok-4.6", tmp_path, log)
    assert ei.value.transient is True


async def test_jsonl_reassembles_across_reads_and_eof_without_newline(spawn, aeview_home, tmp_path):
    payload = _jsonl(_message_end(json.dumps(_REVIEW))).rstrip(b"\n")  # no trailing newline
    chunks = [payload[i : i + 7] for i in range(0, len(payload), 7)]

    class _Chunked:
        def __init__(self) -> None:
            self._chunks = list(chunks)

        async def read(self, _n: int = -1) -> bytes:
            if not self._chunks:
                return b""
            return self._chunks.pop(0)

    _, queue = spawn
    proc = _FakeProc(b"")
    proc.stdout = _Chunked()
    queue.append(proc)
    log = tmp_path / "inst" / "review.log"
    log.parent.mkdir()
    out = await PiAdapter().run("p", "xai/grok-4.6", tmp_path, log)
    assert out.review.verdict == "approve"


async def test_non_json_stdout_is_teed_and_review_still_succeeds(spawn, aeview_home, tmp_path):
    _, queue = spawn
    banner = b"starting up\n"
    queue.append(_FakeProc(banner + _jsonl(_message_end(json.dumps(_REVIEW)))))
    log = tmp_path / "inst" / "review.log"
    log.parent.mkdir()
    out = await PiAdapter().run("p", "xai/grok-4.6", tmp_path, log)
    assert out.review.verdict == "approve"
    assert "aeview.non_json" in log.read_text()


def test_stream_error_reads_last_assistant_stop_reason():
    assert _stream_error([_message_end("x", stop="error", error="boom")]) == "boom"
    assert _stream_error([_message_end("x", stop="aborted")]) == "aborted"
    assert _stream_error([_message_end("x")]) is None


async def test_run_structured_accepts_dedup_schema(spawn, aeview_home, tmp_path):
    from aeview.schema import duplicate_groups_json_schema

    groups = {"duplicate_groups": [{"survivor": "f1", "duplicates": ["f2"]}]}
    _, queue = spawn
    queue.append(_ok_proc(groups))
    log = tmp_path / "inst" / "review.log"
    log.parent.mkdir()
    out = await PiAdapter().run_structured(
        "P", duplicate_groups_json_schema(), "xai/grok-4.6", tmp_path, log
    )
    assert out.payload == groups


# --- preflight ------------------------------------------------------------------------


def test_preflight_fails_when_pi_missing(monkeypatch):
    monkeypatch.setattr("aeview.harness.pi.which", lambda name: None)
    pf = PiAdapter().preflight()
    assert pf.status == "fail"
    assert "pi" in pf.detail


def test_preflight_fails_when_srt_missing(monkeypatch):
    monkeypatch.setattr(
        "aeview.harness.pi.which", lambda name: None if name == "srt" else "/bin/pi"
    )
    pf = PiAdapter().preflight()
    assert pf.status == "fail"
    assert "srt" in pf.detail


def test_preflight_warns_when_both_present(monkeypatch):
    from aeview.harness.base import AUTH_PROBE_TIMEOUT

    calls: list = []

    def fake_run(args, timeout=None):
        calls.append((list(args), timeout))
        return ProcResult(0, "0.84.1", "")

    monkeypatch.setattr("aeview.harness.pi.which", lambda name: f"/bin/{name}")
    monkeypatch.setattr("aeview.harness.pi.run_sync", fake_run)
    pf = PiAdapter().preflight()
    assert pf.status == "warn"
    assert "auth not verifiable" in pf.detail
    assert calls == [(["/bin/pi", "--version"], AUTH_PROBE_TIMEOUT)]


def test_preflight_warns_when_version_fails(monkeypatch):
    monkeypatch.setattr("aeview.harness.pi.which", lambda name: f"/bin/{name}")
    monkeypatch.setattr("aeview.harness.pi.run_sync", lambda *a, **k: ProcResult(1, "", "boom"))
    pf = PiAdapter().preflight()
    assert pf.status == "warn"
    assert "could not run --version" in pf.detail


async def test_writes_event_log(spawn, aeview_home, tmp_path):
    _, queue = spawn
    queue.append(_ok_proc())
    log = tmp_path / "inst" / "review.log"
    log.parent.mkdir()
    await PiAdapter().run("p", "xai/grok-4.6", tmp_path, log)
    lines = [json.loads(ln) for ln in log.read_text().splitlines()]
    assert lines[0]["kind"] == "meta"
    assert lines[0]["event"] == {"harness": "pi", "model": "xai/grok-4.6"}
    assert any(ln["kind"] == "event" for ln in lines)
    assert lines[-1]["kind"] == "result"
