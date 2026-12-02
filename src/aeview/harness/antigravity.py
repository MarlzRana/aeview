"""antigravity adapter: validated structured output + read-only permissions via the agy CLI.

Runs Antigravity through its headless stream-JSON CLI (`agy --input-format stream-json
--output-format stream-json --json-schema <path>`), passing the prompt as a single NDJSON user
event on stdin so large inline diffs never hit OS argv limits. `agy` validates and reprompts
against the JSON Schema and emits `structured_output` on the terminal `result` event
(`schema_support="validated"`).

Read-only is enforced by session-only `--settings` JSON (never saved):
- `toolPermission: "request-review"` auto-denies any unapproved prompt in headless mode;
- `allowNonWorkspaceAccess: true` preserves aeview's read-anywhere contract (references beside
  REVIEWER.md and frozen diffs under `~/.aeview/runs/`);
- `enableTerminalSandbox: true` as defense-in-depth;
- `permissions.deny` blocks `write_file(*)` / `write_file(/)`, `command(*)` (agy's terminal
  sandbox allows workspace writes, so shell execution is denied — matching Copilot's policy),
  `read_url(*)`, `execute_url(*)`, `mcp(*)`, and `unsandboxed(*)`. Deny rules take highest
  precedence over any user `permissions.allow` in `~/.gemini/antigravity-cli/settings.json`.
- `--disable-slash-commands` prevents prompt text from triggering slash-command/skill expansion.

`agy` is PATH-gated (not bundled). `settings.overrideHarnessBinaries["antigravity"]` is argv[0];
absent/empty falls back to `which("agy")`. Each invocation's saved conversation is best-effort
deleted via `agy conversations clean --yes -- <id>` in `finally` so reviews don't leak disk state.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import signal
import tempfile
from collections.abc import Callable
from pathlib import Path
from shutil import which

from ..process import run_sync
from ..schema import Usage
from .base import (
    AUTH_PROBE_TIMEOUT,
    AdapterError,
    HarnessOutput,
    Preflight,
    SchemaSupport,
    StructuredOutput,
    classify_transient,
    looks_transient,
    run_review,
)
from .eventlog import EventLogWriter

# Valid `--effort` levels accepted by the `agy` CLI; "default"/None leaves the flag unset.
_EFFORT_LEVELS = frozenset({"low", "medium", "high", "xhigh", "max"})

# Session-only settings passed via `--settings` (never persisted to settings.json).
# Deny rules outrank any allow rule in the user's own ~/.gemini/antigravity-cli/settings.json:
# read anywhere (allowNonWorkspaceAccess=true), write nowhere, no shell, no network, no MCP.
_READ_ONLY_SETTINGS = json.dumps(
    {
        "toolPermission": "request-review",
        "allowNonWorkspaceAccess": True,
        "enableTerminalSandbox": True,
        "permissions": {
            "deny": [
                "write_file(*)",
                "write_file(/)",
                "command(*)",
                "read_url(*)",
                "execute_url(*)",
                "mcp(*)",
                "unsandboxed(*)",
            ]
        },
    }
)

# Cap on best-effort conversation cleanup (`agy conversations clean`) in finally.
_CLEANUP_TIMEOUT = 10.0

# Single-token allowlist for conversation IDs passed to `agy conversations clean --yes -- <id>`.
_VALID_CONV_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class AntigravityAdapter:
    name: str = "antigravity"
    schema_support: SchemaSupport = "validated"
    auth_status_args: list[str] = []  # no offline auth probe; preflight warns  # noqa: RUF012

    def __init__(self, binary_override: str | None = None) -> None:
        # settings.overrideHarnessBinaries["antigravity"]. None / empty → "agy" on PATH.
        self.binary = binary_override or "agy"

    async def run_structured(
        self,
        prompt: str,
        schema: dict,
        model: str,
        cwd: Path,
        log_path: Path,
        thinking: str | None = None,
        timeout: float | None = None,
        validate: Callable[[dict], object] | None = None,
    ) -> StructuredOutput:
        """Invoke `agy` read-only under an arbitrary JSON Schema.

        `validate` (optional) is a deep schema check used by `run` (via `run_review`) inside the
        event-log scope so an off-schema `structured_output` fails fast and logs a terminal error;
        the dedup caller omits it.
        """
        effort = self._resolve_effort(thinking)
        agy_bin = self._resolve_binary()
        writer = EventLogWriter(log_path, harness=self.name, model=model)
        schema_path: Path | None = None
        conv_id: list[str] = []
        cancelled = False
        try:
            schema_path = _write_schema_file(schema)
            argv = self._argv(agy_bin, schema_path, model, effort)
            async with asyncio.timeout(timeout):
                events, returncode, stderr_text = await self._invoke(
                    argv, prompt, cwd, writer, conv_id
                )
            out = self._interpret(events, returncode, stderr_text)
            if validate is not None:
                try:
                    validate(out.payload)
                except Exception as exc:  # noqa: BLE001 - any validation failure fails fast
                    raise AdapterError(
                        f"antigravity output failed schema validation: {exc}"
                    ) from exc
        except asyncio.CancelledError:
            cancelled = True
            raise
        except TimeoutError as exc:
            msg = f"antigravity timed out after {timeout}s"
            writer.error(msg)
            raise AdapterError(msg, transient=False) from exc
        except AdapterError as exc:
            writer.error(str(exc))
            raise
        except Exception as exc:  # noqa: BLE001 - normalize EVERY other failure to AdapterError
            # The dedup path catches only AdapterError/ValidationError, so an unnormalized
            # exception would abort merge_reviews and strand the run non-terminal.
            detail = str(exc)
            msg = f"antigravity run failed: {detail}"
            writer.error(msg)
            raise AdapterError(msg, transient=looks_transient(detail)) from exc
        else:
            writer.result()
            return out
        finally:
            if schema_path is not None:
                with contextlib.suppress(OSError):
                    schema_path.unlink(missing_ok=True)
            writer.close()
            if conv_id and not cancelled:
                await _cleanup_conversation(agy_bin, conv_id[-1])

    async def run(
        self,
        prompt: str,
        model: str,
        cwd: Path,
        log_path: Path,
        thinking: str | None = None,
        timeout: float | None = None,
        *,
        schema: dict | None = None,
    ) -> HarnessOutput:
        return await run_review(self, prompt, model, cwd, log_path, thinking, timeout, schema)

    async def _invoke(
        self,
        argv: list[str],
        prompt: str,
        cwd: Path,
        writer: EventLogWriter,
        conv_id: list[str],
    ) -> tuple[list[dict], int, str]:
        """Spawn `agy`, stream NDJSON stdin/stdout concurrently, return (events, rc, stderr)."""
        try:
            proc = await asyncio.create_subprocess_exec(
                *argv,
                cwd=str(cwd),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
            )
        except FileNotFoundError as exc:
            raise AdapterError(f"antigravity binary not found: {exc}", transient=False) from exc
        except OSError as exc:
            raise AdapterError(f"antigravity failed to start: {exc}", transient=False) from exc

        assert proc.stdin is not None
        assert proc.stdout is not None
        assert proc.stderr is not None
        payload = json.dumps({"event": "user", "message": {"content": prompt}}) + "\n"
        read_task = asyncio.create_task(_read_jsonl(proc.stdout, writer, conv_id))
        stderr_task = asyncio.create_task(proc.stderr.read())
        stdin_task = asyncio.create_task(_feed_stdin(proc.stdin, payload))
        io_tasks = (read_task, stderr_task, stdin_task)
        try:
            # Feed stdin concurrently with the readers so a large inline diff (>64 KB pipe buffer)
            # cannot deadlock while agy writes its opening `init` event.
            events, stderr, _ = await asyncio.gather(read_task, stderr_task, stdin_task)
            returncode = await proc.wait()
        except Exception as exc:  # noqa: BLE001 - normalize unexpected failures to AdapterError
            # CancelledError is a BaseException and is handled in the finally via _kill.
            detail = str(exc)
            raise AdapterError(
                f"antigravity run failed: {detail}", transient=looks_transient(detail)
            ) from exc
        finally:
            await _kill(proc)
            for task in io_tasks:
                if not task.done():
                    task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.shield(asyncio.gather(*io_tasks, return_exceptions=True))

        stderr_text = stderr.decode("utf-8", errors="replace")
        return events, returncode, stderr_text

    def _argv(
        self,
        agy_bin: str,
        schema_path: Path,
        model: str,
        effort: str | None,
    ) -> list[str]:
        argv = [
            agy_bin,
            "--model",
            model,
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--json-schema",
            str(schema_path),
            "--disable-slash-commands",
            "--settings",
            _READ_ONLY_SETTINGS,
        ]
        if effort is not None:
            argv.extend(["--effort", effort])
        return argv

    def _interpret(self, events: list[dict], returncode: int, stderr_text: str) -> StructuredOutput:
        result = _last_result(events)
        result_error = (
            str(result["error"]).strip() if result is not None and result.get("error") else ""
        )
        if returncode != 0:
            detail = result_error or stderr_text.strip() or f"exit {returncode}"
            raise AdapterError(
                f"antigravity exited {returncode}: {detail}",
                transient=classify_transient(returncode, detail),
            )
        if result is None:
            raise AdapterError("antigravity produced no result event", transient=False)
        if result.get("status") != "SUCCESS":
            detail = result_error or str(result.get("status") or "unknown error")
            raise AdapterError(
                f"antigravity reported an error: {detail}",
                transient=looks_transient(detail),
            )
        payload = result.get("structured_output")
        if not isinstance(payload, dict):
            raise AdapterError(
                "antigravity output had no structured_output (schema not honored)",
                transient=False,
            )
        raw_val = result.get("response")
        raw = raw_val if isinstance(raw_val, str) else ""
        return StructuredOutput(payload=payload, usage=_usage_from_result(result), raw=raw)

    def preflight(self) -> Preflight:
        # PATH-gated binary; agy has no offline no-cost auth-status subcommand (`agy models` hits
        # the network), so verify the binary runs `--version` and warn — matching pi/copilot.
        agy_bin = which(self.binary)
        if agy_bin is None:
            return Preflight("fail", f"{self.binary} not found on PATH")
        probe = run_sync([agy_bin, "--version"], timeout=AUTH_PROBE_TIMEOUT)
        if probe.returncode != 0:
            return Preflight("warn", f"antigravity present ({agy_bin}); could not run --version")
        return Preflight("warn", f"antigravity present ({agy_bin}); auth not verifiable")

    def _resolve_binary(self) -> str:
        resolved = which(self.binary)
        if resolved is None:
            raise AdapterError(f"antigravity binary not found: {self.binary}", transient=False)
        return resolved

    def _resolve_effort(self, thinking: str | None) -> str | None:
        if not thinking or thinking == "default":
            return None
        if thinking not in _EFFORT_LEVELS:
            raise AdapterError(
                f"antigravity thinking '{thinking}' invalid; use one of {sorted(_EFFORT_LEVELS)}"
            )
        return thinking


def _write_schema_file(schema: dict) -> Path:
    try:
        fd, raw_path = tempfile.mkstemp(prefix="aeview-agy-schema-", suffix=".json")
    except OSError as exc:
        raise AdapterError(
            f"antigravity failed to create schema file: {exc}", transient=False
        ) from exc
    path = Path(raw_path)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(schema, fh)
    except OSError as exc:
        with contextlib.suppress(OSError):
            path.unlink(missing_ok=True)
        raise AdapterError(
            f"antigravity failed to write schema file: {exc}", transient=False
        ) from exc
    except BaseException:
        with contextlib.suppress(OSError):
            path.unlink(missing_ok=True)
        raise
    return path


async def _cleanup_conversation(agy_bin: str, conversation_id: str) -> None:
    """Best-effort, bounded deletion of THIS review's saved conversation dir."""
    if (
        not conversation_id
        or ".." in conversation_id
        or not _VALID_CONV_ID.fullmatch(conversation_id)
    ):
        return
    proc: asyncio.subprocess.Process | None = None
    try:
        async with asyncio.timeout(_CLEANUP_TIMEOUT):
            proc = await asyncio.create_subprocess_exec(
                agy_bin,
                "conversations",
                "clean",
                "--yes",
                "--",
                conversation_id,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
                start_new_session=True,
            )
            await proc.wait()
    except Exception:  # noqa: BLE001 - best-effort cleanup must never mask the review outcome
        pass
    finally:
        if proc is not None:
            await _kill(proc)


async def _feed_stdin(stdin: asyncio.StreamWriter, text: str) -> None:
    # Swallow BrokenPipe/ConnectionReset (child already exited on bad model/flags) so gather still
    # yields stdout/stderr and we report the real exit diagnostic rather than a pipe error.
    try:
        stdin.write(text.encode("utf-8"))
        await stdin.drain()
        stdin.close()
        await stdin.wait_closed()
    except BrokenPipeError, ConnectionResetError:
        return


async def _kill(proc: asyncio.subprocess.Process) -> None:
    # Spawned with start_new_session=True so agy and any children share one process group.
    # TERM first with a shielded grace period, then KILL the group so nothing is orphaned.
    if proc.returncode is not None:
        return
    pid = proc.pid
    if pid is None:
        return
    _signal_group(pid, signal.SIGTERM)
    with contextlib.suppress(TimeoutError, asyncio.CancelledError):
        await asyncio.wait_for(asyncio.shield(proc.wait()), timeout=2.0)
    if proc.returncode is None:
        _signal_group(pid, signal.SIGKILL)
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.shield(proc.wait())


def _signal_group(pid: int, sig: signal.Signals) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
        os.killpg(pid, sig)


async def _read_jsonl(
    stream: asyncio.StreamReader, writer: EventLogWriter, conv_id: list[str]
) -> list[dict]:
    """Read NDJSON stdout, tee each object to the live event log, and record conversation_id."""
    events: list[dict] = []
    buf = b""
    while True:
        chunk = await stream.read(65536)
        if not chunk:
            break
        buf += chunk
        while True:
            nl = buf.find(b"\n")
            if nl == -1:
                break
            line, buf = buf[:nl], buf[nl + 1 :]
            if line.endswith(b"\r"):
                line = line[:-1]
            _consume_line(line, events, writer, conv_id)
    if buf:
        _consume_line(buf, events, writer, conv_id)
    return events


def _consume_line(
    line: bytes, events: list[dict], writer: EventLogWriter, conv_id: list[str]
) -> None:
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
        events.append(obj)
        cid = _extract_conversation_id(obj)
        if cid:
            conv_id.append(cid)


def _extract_conversation_id(event: dict) -> str | None:
    kind = event.get("event")
    if kind == "init":
        cid = event.get("conversation_id")
        return cid if isinstance(cid, str) and cid else None
    if kind == "result":
        result = event.get("result")
        if isinstance(result, dict):
            rcid = result.get("conversation_id")
            if isinstance(rcid, str) and rcid:
                return rcid
        cid = event.get("conversation_id")
        return cid if isinstance(cid, str) and cid else None
    return None


def _last_result(events: list[dict]) -> dict | None:
    for event in reversed(events):
        if event.get("event") != "result":
            continue
        result = event.get("result")
        if isinstance(result, dict):
            return result
    return None


def _as_int(value: object) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return value
    if isinstance(value, (float, str)):
        try:
            return int(value)
        except ValueError, OverflowError:
            return 0
    return 0


def _usage_from_result(result: dict) -> Usage:
    # agy reports input/output tokens (plus thinking/cache metadata) and no USD cost — report
    # cost_usd=0.0, matching codex and copilot.
    u = result.get("usage")
    if not isinstance(u, dict):
        return Usage()
    return Usage(
        input_tokens=_as_int(u.get("input_tokens")),
        output_tokens=_as_int(u.get("output_tokens")),
        cost_usd=0.0,
    )
