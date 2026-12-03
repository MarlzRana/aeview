"""Shared async subprocess helpers for CLI-driven harness adapters (antigravity, pi).

Centralizes the delicate process-group teardown (TERM → shielded grace → KILL), BrokenPipe-safe
stdin feeding, and chunked NDJSON stdout streaming (avoiding StreamReader.readline's 64 KB cap)
so both CLI adapters share one tested implementation.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
from collections.abc import Callable

from .eventlog import EventLogWriter

# Poll interval while waiting for surviving process-group members after the parent exits.
_GROUP_POLL_INTERVAL = 0.05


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


async def kill_group(proc: asyncio.subprocess.Process, *, grace: float = 2.0) -> None:
    """Terminate a process group spawned with `start_new_session=True` (TERM → grace → KILL).

    Escalates based on the process group itself (via `signal_group(pid, 0)`), not only
    `proc.returncode`, so descendants that survive a parent exit or ignore SIGTERM are still
    killed instead of leaked.
    """
    pid = proc.pid
    if proc.returncode is not None and not signal_group(pid, 0):
        return
    loop = asyncio.get_running_loop()
    deadline = loop.time() + grace
    cancelled = False
    if not signal_group(pid, signal.SIGTERM):
        if proc.returncode is None:
            try:
                await asyncio.shield(proc.wait())
            except asyncio.CancelledError:
                cancelled = True
        if cancelled:
            raise asyncio.CancelledError
        return
    if proc.returncode is None:
        remaining = max(0.0, deadline - loop.time())
        try:
            await asyncio.wait_for(asyncio.shield(proc.wait()), timeout=remaining)
        except TimeoutError:
            pass
        except asyncio.CancelledError:
            cancelled = True
    # Parent may have exited while a descendant ignored SIGTERM; wait out the remaining grace
    # for the whole process group before escalating to SIGKILL.
    while not cancelled and signal_group(pid, 0):
        remaining = deadline - loop.time()
        if remaining <= 0:
            break
        try:
            await asyncio.sleep(min(_GROUP_POLL_INTERVAL, remaining))
        except asyncio.CancelledError:
            cancelled = True
    if proc.returncode is None or signal_group(pid, 0):
        signal_group(pid, signal.SIGKILL)
        if proc.returncode is None:
            try:
                await asyncio.shield(proc.wait())
            except asyncio.CancelledError:
                cancelled = True
    if cancelled:
        raise asyncio.CancelledError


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
