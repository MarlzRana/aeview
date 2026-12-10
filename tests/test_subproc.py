from __future__ import annotations

import asyncio
import json
import signal
import sys

import pytest

from aeview.harness import subproc
from aeview.harness.base import AdapterError
from aeview.harness.eventlog import EventLogWriter
from aeview.harness.subproc import communicate_jsonl, kill_group, read_jsonl
from conftest import FakeByteStream, FakeProc, FakeSink


@pytest.fixture
def spawn_subproc(monkeypatch):
    """Replace create_subprocess_exec with a queue of canned processes."""
    queue: list[FakeProc] = []

    async def fake_exec(*_argv, **_kwargs):
        if not queue:
            raise AssertionError("spawn_subproc queue empty")
        return queue.pop(0)

    monkeypatch.setattr("asyncio.create_subprocess_exec", fake_exec)
    monkeypatch.setattr(subproc, "signal_group", lambda _pid, _sig: False)
    return queue


# --- kill_group & signal_group --------------------------------------------------------


async def test_kill_sends_term_before_kill(monkeypatch):
    seen: list[int] = []

    def fake_signal(_pid, sig):
        if sig == 0:
            return proc.returncode is None
        seen.append(sig)
        if sig == signal.SIGTERM:
            proc.returncode = -15
        return True

    proc = FakeProc(b"", returncode=None)
    monkeypatch.setattr(subproc, "signal_group", fake_signal)
    await kill_group(proc)  # type: ignore[arg-type]
    assert seen == [signal.SIGTERM]


async def test_kill_escalates_when_term_is_ignored(monkeypatch):
    seen: list[int] = []

    def fake_signal(_pid, sig):
        if sig == 0:
            return signal.SIGKILL not in seen
        seen.append(sig)
        return True

    async def expire(_awaitable, timeout=None):
        raise TimeoutError

    proc = FakeProc(b"", returncode=None)
    monkeypatch.setattr(subproc, "signal_group", fake_signal)
    monkeypatch.setattr(subproc.asyncio, "wait_for", expire)
    await kill_group(proc, grace=0.01)  # type: ignore[arg-type]
    assert seen == [signal.SIGTERM, signal.SIGKILL]


async def test_kill_escalates_on_cancelled_wait(monkeypatch):
    seen: list[int] = []

    def fake_signal(_pid, sig):
        if sig == 0:
            return signal.SIGKILL not in seen
        seen.append(sig)
        return True

    async def cancelled(_awaitable, timeout=None):
        raise asyncio.CancelledError

    proc = FakeProc(b"", returncode=None)
    monkeypatch.setattr(subproc, "signal_group", fake_signal)
    monkeypatch.setattr(subproc.asyncio, "wait_for", cancelled)
    with pytest.raises(asyncio.CancelledError):
        await kill_group(proc)  # type: ignore[arg-type]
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

    proc = FakeProc(b"", returncode=None)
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

    proc = FakeProc(b"", returncode=0)
    monkeypatch.setattr(subproc, "signal_group", fail_signal)
    await kill_group(proc, grace=0.02)  # type: ignore[arg-type]
    assert called is False
    assert proc.terminated is False
    assert proc.killed is False


async def test_kill_check_group_escalates_when_leader_already_reaped(monkeypatch):
    # When check_group=True (pipes still open) and the leader is already reaped, kill_group must
    # signal the surviving process group (SIGTERM -> grace -> SIGKILL) without calling
    # terminate/kill on the reaped leader Process object.
    seen: list[int] = []
    child_alive = True

    def fake_signal(_pid, sig):
        nonlocal child_alive
        if sig == 0:
            return child_alive
        seen.append(sig)
        if sig == signal.SIGKILL:
            child_alive = False
        return True

    proc = FakeProc(b"", returncode=0)
    monkeypatch.setattr(subproc, "signal_group", fake_signal)
    await kill_group(proc, grace=0.02, check_group=True)  # type: ignore[arg-type]
    assert seen == [signal.SIGTERM, signal.SIGKILL]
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

    proc = FakeProc(b"", returncode=None)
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

    class _StubbornProc(FakeProc):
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

    class _JustExitedProc(FakeProc):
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

    class _SlowReapProc(FakeProc):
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


# --- read_jsonl -----------------------------------------------------------------------


async def test_read_jsonl_tees_valid_non_dict_json_without_calling_on_event(tmp_path):
    raw = b'[1, 2]\n42\n"hello"\ntrue\n{"kind": "a"}\n{"kind": "b"}\n'
    stream = FakeByteStream(raw)
    log = tmp_path / "review.log"
    writer = EventLogWriter(log, harness="test-cli", model="test-model")
    received: list[dict] = []
    try:
        await read_jsonl(stream, writer, received.append)  # type: ignore[arg-type]
    finally:
        writer.close()

    assert received == [{"kind": "a"}, {"kind": "b"}]
    logged_events = [
        json.loads(ln)["event"]
        for ln in log.read_text().splitlines()
        if json.loads(ln)["kind"] == "event"
    ]
    assert [1, 2] in logged_events
    assert 42 in logged_events
    assert "hello" in logged_events
    assert True in logged_events


@pytest.mark.parametrize("trailing_newline", [True, False])
async def test_read_jsonl_handles_lines_over_64kib(tmp_path, trailing_newline):
    # Exercises chunked reading across >64 KiB single JSON lines (StreamReader.readline raises
    # ValueError above its 64 KiB limit).
    big_event = {"event": "result", "payload": "x" * 100_000}
    raw = json.dumps(big_event).encode("utf-8") + (b"\n" if trailing_newline else b"")
    assert len(raw) > 65536

    stream = asyncio.StreamReader()
    stream.feed_data(raw)
    stream.feed_eof()

    log = tmp_path / "review.log"
    writer = EventLogWriter(log, harness="test-cli", model="test-model")
    received: list[dict] = []
    try:
        await read_jsonl(stream, writer, received.append)
    finally:
        writer.close()

    assert received == [big_event]


# --- communicate_jsonl ----------------------------------------------------------------


async def test_communicate_jsonl_does_not_swallow_cancel_after_child_exit(spawn_subproc, tmp_path):
    class _CancelOnWait(FakeProc):
        async def wait(self) -> int:
            task = asyncio.current_task()
            assert task is not None
            task.cancel("late cancel")
            return 0

    proc = _CancelOnWait(b'{"event": "done"}\n', returncode=0)
    spawn_subproc.append(proc)
    writer = EventLogWriter(tmp_path / "review.log", harness="test-cli", model="test-model")

    async def runner() -> None:
        await communicate_jsonl(
            ["/bin/cli"],
            cwd=tmp_path,
            stdin_text="p\n",
            writer=writer,
            on_event=lambda _e: None,
            label="test-cli",
        )
        # Cancellation requested right as proc.wait() returned must still be pending, not
        # swallowed by communicate_jsonl's finally block.
        await asyncio.sleep(0)

    try:
        with pytest.raises(asyncio.CancelledError, match="late cancel"):
            await asyncio.create_task(runner())
    finally:
        writer.close()


async def test_communicate_jsonl_propagates_cancel_during_pending_task_drain(
    spawn_subproc, tmp_path
):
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

    proc = FakeProc(b"")
    proc.stdout = _BoomStdout()  # type: ignore[assignment]
    proc.stderr = _SlowCancelStderr()  # type: ignore[assignment]
    spawn_subproc.append(proc)
    writer = EventLogWriter(tmp_path / "review.log", harness="test-cli", model="test-model")
    try:
        task = asyncio.create_task(
            communicate_jsonl(
                ["/bin/cli"],
                cwd=tmp_path,
                stdin_text="p\n",
                writer=writer,
                on_event=lambda _e: None,
                label="test-cli",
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

    writer = EventLogWriter(tmp_path / "review.log", harness="test-cli", model="test-model")
    task = asyncio.create_task(
        communicate_jsonl(
            [sys.executable, "-c", leader_script],
            cwd=tmp_path,
            stdin_text="",
            writer=writer,
            on_event=on_event,
            label="test-cli",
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


async def test_communicate_jsonl_does_not_signal_reaped_group_when_pipes_hit_eof_before_stdin_error(
    monkeypatch, tmp_path
):
    # If stdout and stderr both hit EOF cleanly before stdin raises an unexpected error,
    # communicate_jsonl must treat pipes as closed (check_group=False) so a reaped leader's
    # PGID is not signaled.
    class _FailingStdin(FakeSink):
        async def drain(self) -> None:
            # Yield twice so stdout/stderr reader tasks complete EOF before stdin fails.
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            raise RuntimeError("stdin transport error")

    proc = FakeProc(b'{"event": "done"}\n', returncode=0)
    proc.stdin = _FailingStdin()

    async def fake_exec(*_argv, **_kwargs):
        return proc

    signaled: list[tuple[int, int]] = []

    def fail_if_signaled(pid: int, sig: int) -> bool:
        signaled.append((pid, sig))
        return True

    monkeypatch.setattr("asyncio.create_subprocess_exec", fake_exec)
    monkeypatch.setattr(subproc, "signal_group", fail_if_signaled)

    writer = EventLogWriter(tmp_path / "review.log", harness="test-cli", model="test-model")
    try:
        with pytest.raises(AdapterError, match="stdin transport error"):
            await communicate_jsonl(
                ["/bin/cli"],
                cwd=tmp_path,
                stdin_text="p\n",
                writer=writer,
                on_event=lambda _e: None,
                label="test-cli",
            )
    finally:
        writer.close()

    assert signaled == []


async def test_communicate_jsonl_retrieves_sibling_exceptions_without_unhandled_warning(
    spawn_subproc, tmp_path
):
    # When both stdout and stderr raise and finish before finally runs, gather only propagates
    # the first exception; the all-done else-branch must retrieve the sibling exception so
    # asyncio does not emit "Task exception was never retrieved".
    import gc

    class _ImmediateBoom:
        def __init__(self, msg: str) -> None:
            self._msg = msg

        async def read(self, _n: int = -1) -> bytes:
            raise RuntimeError(self._msg)

    proc = FakeProc(b"")
    proc.stdout = _ImmediateBoom("stdout boom")  # type: ignore[assignment]
    proc.stderr = _ImmediateBoom("stderr boom")  # type: ignore[assignment]
    spawn_subproc.append(proc)

    loop = asyncio.get_running_loop()
    unhandled: list[dict] = []
    prev_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, ctx: unhandled.append(ctx))
    writer = EventLogWriter(tmp_path / "review.log", harness="test-cli", model="test-model")
    try:
        with pytest.raises(AdapterError, match="boom"):
            await communicate_jsonl(
                ["/bin/cli"],
                cwd=tmp_path,
                stdin_text="p\n",
                writer=writer,
                on_event=lambda _e: None,
                label="test-cli",
            )
        gc.collect()
        await asyncio.sleep(0)
    finally:
        loop.set_exception_handler(prev_handler)
        writer.close()

    assert unhandled == []


async def test_communicate_jsonl_signals_reaped_group_when_only_one_pipe_reaches_eof(
    monkeypatch, tmp_path
):
    # Asymmetric EOF: stdout reaches EOF cleanly while stderr stays open (held by a descendant)
    # and the leader is already reaped (returncode=0). Cancelling must still pass check_group=True
    # and signal the surviving process group (pins the `and` conjunction in pipes_eof).
    stderr_waiting = asyncio.Event()

    class _BlockingStderr(FakeByteStream):
        async def read(self, _n: int = -1) -> bytes:
            stderr_waiting.set()
            await asyncio.sleep(30)
            return b""

    proc = FakeProc(b'{"event": "done"}\n', returncode=0)
    proc.stderr = _BlockingStderr(b"")

    async def fake_exec(*_argv, **_kwargs):
        return proc

    signaled: list[int] = []

    def fake_signal(_pid: int, sig: int) -> bool:
        if sig == 0:
            return signal.SIGTERM not in signaled
        signaled.append(sig)
        return True

    monkeypatch.setattr("asyncio.create_subprocess_exec", fake_exec)
    monkeypatch.setattr(subproc, "signal_group", fake_signal)

    writer = EventLogWriter(tmp_path / "review.log", harness="test-cli", model="test-model")
    task = asyncio.create_task(
        communicate_jsonl(
            ["/bin/cli"],
            cwd=tmp_path,
            stdin_text="p\n",
            writer=writer,
            on_event=lambda _e: None,
            label="test-cli",
        )
    )
    try:
        await stderr_waiting.wait()
        # Let stdout finish reading EOF while stderr stays blocked.
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        writer.close()

    assert signal.SIGTERM in signaled
