"""Shared async subprocess helpers for CLI-driven harness adapters (antigravity, pi).

Centralizes subprocess spawning, concurrent stdin/stdout/stderr orchestration with sibling-task
cancellation, process-group teardown (TERM → grace → KILL), BrokenPipe-safe stdin feeding, and
chunked NDJSON stdout streaming (avoiding StreamReader.readline's 64 KB cap) so both CLI adapters
share one tested implementation.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import signal
from collections.abc import Callable
from pathlib import Path

from .base import AdapterError, looks_transient
from .eventlog import EventLogWriter

# Poll interval while waiting for surviving process-group members after the parent exits.
_GROUP_POLL_INTERVAL = 0.05
# Bound on the final post-SIGKILL reap so an unkillable child cannot wedge teardown forever.
_REAP_TIMEOUT = 2.0


def _task_succeeded[T](task: asyncio.Task[T]) -> bool:
    return task.done() and not task.cancelled() and task.exception() is None


async def communicate_jsonl(
    argv: list[str],
    *,
    cwd: Path,
    stdin_text: str,
    writer: EventLogWriter,
    on_event: Callable[[dict], None],
    label: str,
    env: dict[str, str] | None = None,
) -> tuple[int, str]:
    """Spawn a CLI subprocess, stream NDJSON stdout + stdin concurrently, return (rc, stderr).

    Normalizes spawn and runtime failures to `AdapterError` (preserving `CancelledError`), reaps
    the process group in `finally`, and cancels/drains sibling I/O tasks so none outlive the call.
    Once both stdout and stderr reach clean EOF and `proc` is reaped, detached stdio-closed
    grandchildren are left to the outer sandbox teardown rather than risking a signal against a
    recycled PGID.
    """
    try:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            cwd=str(cwd),
            env=env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
    except FileNotFoundError as exc:
        raise AdapterError(f"{label} binary not found: {exc}", transient=False) from exc
    except OSError as exc:
        raise AdapterError(f"{label} failed to start: {exc}", transient=False) from exc

    assert proc.stdin is not None
    assert proc.stdout is not None
    assert proc.stderr is not None
    read_task = asyncio.create_task(read_jsonl(proc.stdout, writer, on_event))
    stderr_task = asyncio.create_task(proc.stderr.read())
    stdin_task = asyncio.create_task(feed_stdin(proc.stdin, stdin_text))
    io_tasks = (read_task, stderr_task, stdin_task)
    try:
        # Feed stdin concurrently with the readers so a large inline diff (>64 KB pipe buffer)
        # cannot deadlock while the child writes opening JSONL events.
        _, stderr, _ = await asyncio.gather(read_task, stderr_task, stdin_task)
        returncode = await proc.wait()
    except Exception as exc:  # noqa: BLE001 - normalize unexpected failures to AdapterError
        # CancelledError is a BaseException and is handled in the finally via kill_group.
        detail = str(exc)
        raise AdapterError(
            f"{label} run failed: {detail}", transient=looks_transient(detail)
        ) from exc
    finally:
        try:
            pipes_eof = _task_succeeded(read_task) and _task_succeeded(stderr_task)
            await kill_group(proc, check_group=not pipes_eof)
        finally:
            if any(not task.done() for task in io_tasks):
                for task in io_tasks:
                    if not task.done():
                        task.cancel()
                drain = asyncio.gather(*io_tasks, return_exceptions=True)
                cancelled: asyncio.CancelledError | None = None
                while not drain.done():
                    try:
                        await asyncio.shield(drain)
                    except asyncio.CancelledError as exc:
                        cancelled = exc
                if cancelled is not None:
                    raise cancelled
            else:
                # Mark sibling exceptions retrieved; gather only consumes the first.
                for task in io_tasks:
                    if not task.cancelled():
                        task.exception()

    return returncode, stderr.decode("utf-8", errors="replace")


async def feed_stdin(stdin: asyncio.StreamWriter, text: str) -> None:
    """Write UTF-8 text to stdin and close it, swallowing early-exit pipe errors.

    BrokenPipe / ConnectionReset mean the child already exited (e.g., bad model or auth failure);
    swallowing them matches Process.communicate so gather still yields stdout/stderr and the
    caller reports the real exit diagnostic instead of a pipe error.
    """
    try:
        stdin.write(text.encode("utf-8"))
        await stdin.drain()
        stdin.close()
        await stdin.wait_closed()
    except BrokenPipeError, ConnectionResetError:
        return


def signal_group(pid: int, sig: int) -> bool:
    """Signal process group `pid`; return True if the group exists and accepted `sig`."""
    try:
        os.killpg(pid, sig)
    except OSError:
        return False
    return True


async def _wait_grace(proc: asyncio.subprocess.Process, pid: int, grace: float) -> None:
    """Wait up to `grace` seconds for `proc` and any process-group members to exit."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + grace
    if proc.returncode is None:
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(asyncio.shield(proc.wait()), timeout=max(0.0, grace))
    # Parent may exit on SIGTERM while a descendant ignores it; wait out the remaining grace
    # for the whole process group before escalating to SIGKILL.
    while signal_group(pid, 0):
        remaining = deadline - loop.time()
        if remaining <= 0:
            break
        await asyncio.sleep(min(_GROUP_POLL_INTERVAL, remaining))


async def _force_kill(proc: asyncio.subprocess.Process, pid: int) -> None:
    """Send SIGKILL to the process group and `proc.kill()`, then reap with a bound."""
    signal_group(pid, signal.SIGKILL)
    if proc.returncode is None:
        with contextlib.suppress(OSError):
            proc.kill()
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(asyncio.shield(proc.wait()), timeout=_REAP_TIMEOUT)


async def kill_group(
    proc: asyncio.subprocess.Process,
    *,
    grace: float = 2.0,
    check_group: bool = False,
) -> None:
    """Terminate a still-running subprocess and its process group (TERM → grace → KILL).

    Returns immediately when `proc` was already reaped (`proc.returncode is not None`) unless
    `check_group=True` (used when stdout/stderr pipes remain open, indicating a surviving
    descendant holds the process group so the OS cannot have recycled its PGID). Once teardown
    begins on a live child, escalates on both `proc.returncode` and process-group liveness
    (`signal_group(pid, 0)`), falling back to `proc.terminate()` / `proc.kill()` if `killpg`
    fails while the leader is still running.
    """
    pid = proc.pid
    if proc.returncode is not None:
        if not check_group:
            return
        if not signal_group(pid, signal.SIGTERM):
            return
    elif not signal_group(pid, signal.SIGTERM):
        with contextlib.suppress(OSError):
            proc.terminate()
    try:
        await _wait_grace(proc, pid, grace)
    except asyncio.CancelledError:
        await _force_kill(proc, pid)
        raise
    if proc.returncode is None or signal_group(pid, 0):
        await _force_kill(proc, pid)


async def read_jsonl(
    stream: asyncio.StreamReader,
    writer: EventLogWriter,
    on_event: Callable[[dict], None],
) -> None:
    """Read NDJSON stdout, tee each line to the live event log, and pass parsed dicts to on_event.

    Splits on `\\n` only (avoiding StreamReader.readline's 64 KB limit). Non-JSON lines are teed
    as `aeview.non_json` diagnostics rather than aborting the stream.
    """
    buf = b""
    while True:
        chunk = await stream.read(65536)
        if not chunk:
            break
        buf += chunk
        *lines, buf = buf.split(b"\n")
        for line in lines:
            _consume_line(line, writer, on_event)
    if buf:
        _consume_line(buf, writer, on_event)


def _consume_line(line: bytes, writer: EventLogWriter, on_event: Callable[[dict], None]) -> None:
    text = line.decode("utf-8", errors="replace").strip()
    if not text:
        return
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        writer.append({"type": "aeview.non_json", "line": text})
        return
    writer.append(obj)
    if isinstance(obj, dict):
        on_event(obj)
