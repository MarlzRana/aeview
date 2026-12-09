"""antigravity adapter: validated structured output + SRT sandbox via the agy CLI.

Runs Antigravity through its headless stream-JSON CLI (`agy --input-format stream-json
--output-format stream-json --json-schema <path>`), wrapped in Anthropic Sandbox Runtime (`srt`)
so the whole process tree is read-anywhere / write-nowhere at the OS level while read-only shell
commands (`rg`, `grep`, `find`, `ls`, `git diff/log/show/status`) stay available for full review
context. The prompt is fed as a single NDJSON user event on stdin so large inline diffs never hit
OS argv limits. `agy` validates and reprompts against the JSON Schema and emits `structured_output`
on the terminal `result` event (`schema_support="validated"`).

Read-only enforcement layers (live-verified against `agy 1.5.20` + `srt`):
- Outer `srt` OS sandbox wraps the entire `agy` process tree with `allowPty: true` (for
  `run_command` PTY allocation), `allowLocalBinding: true` (`agy` binds `127.0.0.1:0`),
  `allowAllUnixSockets: true`, a network domain allowlist (`harnessSettings.antigravity`), and
  writes permitted only under `~/.gemini/antigravity-cli/` (for conversation state and
  `bin/agentapi`, with `settings.json`, `antigravity-oauth-token`, `builtin/`, and `plugins/`
  denied) plus this review's `agy-tmp/` dir. Writes anywhere in the repo are blocked by the OS.
- Inner `agy --settings` JSON (session-only, never saved) sets `toolPermission: "always-proceed"`
  (so read-only shell commands run headlessly inside `srt`), `allowNonWorkspaceAccess: true`,
  `enableTerminalSandbox: false` (`srt` already wraps the tree), and `permissions.deny` blocking
  `write_file(*)`, `write_file(/)`, `read_url(*)`, `execute_url(*)`, and `mcp(*)` as
  defense-in-depth.
- `--disable-slash-commands` prevents prompt text from triggering slash-command/skill expansion.

`agy` and `srt` are PATH-gated (not bundled). `settings.overrideHarnessBinaries["antigravity"]` is
argv[0] for `agy`; absent/empty falls back to `which("agy")`; `srt` is always `which("srt")`.
Each invocation's saved conversation is best-effort deleted via `agy conversations clean --yes --
<id>` in `finally` so reviews don't leak disk state.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import shutil
import tempfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from shutil import which

from ..config import AntigravityHarnessSettings, load_settings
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
from .subproc import communicate_jsonl, kill_group

# Valid `--effort` levels accepted by the `agy` CLI; "default"/None leaves the flag unset.
_EFFORT_LEVELS = frozenset({"low", "medium", "high", "xhigh", "max"})

# Built-in Google/Antigravity API hosts hit by `agy`. Custom proxies / endpoints go in
# harnessSettings.antigravity.extraSandboxAllowedDomains (or a full replacement via only…).
BUILTIN_ALLOWED_DOMAINS: tuple[str, ...] = (
    "googleapis.com",
    "*.googleapis.com",
    "google.com",
    "*.google.com",
)

_SRT_BIN = "srt"
# macOS Seatbelt blocks Go's trustd Mach IPC (`x509: OSStatus -26276`) unless SSL_CERT_FILE
# points crypto/x509 at the system CA bundle directly.
_SYSTEM_SSL_CERT_FILE = Path("/etc/ssl/cert.pem")

# Session-only settings passed via `agy --settings` (never persisted to settings.json).
# Outer `srt` enforces OS-level write-nowhere across the repo and network domain allowlisting, so
# `toolPermission: "always-proceed"` safely permits read-only `run_command` (rg/git/ls) while
# deny rules block file-write, URL, and MCP tools as defense-in-depth.
_READ_ONLY_SETTINGS = json.dumps(
    {
        "toolPermission": "always-proceed",
        "allowNonWorkspaceAccess": True,
        "enableTerminalSandbox": False,
        "permissions": {
            "deny": [
                "write_file(*)",
                "write_file(/)",
                "read_url(*)",
                "execute_url(*)",
                "mcp(*)",
            ]
        },
    }
)

# Cap on best-effort conversation cleanup (`agy conversations clean`) in finally.
_CLEANUP_TIMEOUT = 10.0

# Single-token allowlist for conversation IDs passed to `agy conversations clean --yes -- <id>`.
_VALID_CONV_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def resolve_allowed_domains(settings: AntigravityHarnessSettings) -> list[str]:
    """`only` replaces the built-in list (and extra is ignored); otherwise extra unions on."""
    if settings.only_sandbox_allowed_domains is not None:
        return list(settings.only_sandbox_allowed_domains)
    seen = set(BUILTIN_ALLOWED_DOMAINS)
    out = list(BUILTIN_ALLOWED_DOMAINS)
    for host in settings.extra_sandbox_allowed_domains:
        if host not in seen:
            seen.add(host)
            out.append(host)
    return out


def review_dirs(log_path: Path) -> tuple[Path, Path]:
    """Derive this review's per-invocation temp dir and SRT settings path from `log_path`.

    Fan-out / dedup pass `review.log` or `dedup.log` under the instance dir; keeping `agy-tmp/`
    and `srt-settings.json` as siblings prevents concurrent reviews from colliding.
    """
    review_dir = log_path.parent
    return review_dir / "agy-tmp", review_dir / "srt-settings.json"


@dataclass(slots=True)
class _StreamState:
    """In-memory projection of the stream-json output (O(1) memory; raw events go to review.log)."""

    conversation_id: str | None = None
    last_result: dict | None = None

    def observe(self, event: dict) -> None:
        match event.get("event"):
            case "init":
                cid = _nonempty_str(event.get("conversation_id"))
                if cid is not None:
                    self.conversation_id = cid
            case "result":
                result = event.get("result")
                nested: str | None = None
                if isinstance(result, dict):
                    self.last_result = result
                    nested = _nonempty_str(result.get("conversation_id"))
                cid = nested or _nonempty_str(event.get("conversation_id"))
                if cid is not None:
                    self.conversation_id = cid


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
        """Invoke `agy` inside `srt` under an arbitrary JSON Schema.

        `validate` (optional) is a deep schema check used by `run` (via `run_review`) inside the
        event-log scope so an off-schema `structured_output` fails fast and logs a terminal error;
        the dedup caller omits it.
        """
        effort = self._resolve_effort(thinking)
        agy_bin = self._resolve_binary()
        srt_bin = self._resolve_srt()
        tmp_dir, settings_path = review_dirs(log_path)
        shutil.rmtree(tmp_dir, ignore_errors=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        resolved_tmp = tmp_dir.resolve()
        writer = EventLogWriter(log_path, harness=self.name, model=model)
        state = _StreamState()
        try:
            self._write_srt_settings(settings_path, resolved_tmp)
            with _schema_file(schema) as schema_path:
                argv = self._argv(
                    srt_bin, settings_path, agy_bin, schema_path, resolved_tmp, model, effort
                )
                payload = json.dumps({"event": "user", "message": {"content": prompt}}) + "\n"
                async with asyncio.timeout(timeout):
                    returncode, stderr_text = await communicate_jsonl(
                        argv,
                        cwd=cwd,
                        stdin_text=payload,
                        writer=writer,
                        on_event=state.observe,
                        label=self.name,
                    )
            out = self._interpret(state.last_result, returncode, stderr_text)
            if validate is not None:
                try:
                    validate(out.payload)
                except Exception as exc:  # noqa: BLE001 - any validation failure fails fast
                    raise AdapterError(
                        f"antigravity output failed schema validation: {exc}"
                    ) from exc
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
            writer.close()
            if state.conversation_id:
                await _cleanup_conversation(agy_bin, state.conversation_id)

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

    def _argv(
        self,
        srt_bin: str,
        settings_path: Path,
        agy_bin: str,
        schema_path: Path,
        tmp_dir: Path,
        model: str,
        effort: str | None,
    ) -> list[str]:
        # Set TMPDIR/TMP/TEMP on the inner `env` argv rather than srt's outer env (srt's mux
        # Unix socket hits EINVAL under deep paths on macOS sandbox-exec).
        env_args = [
            f"TMPDIR={tmp_dir}",
            f"TMP={tmp_dir}",
            f"TEMP={tmp_dir}",
        ]
        if not os.environ.get("SSL_CERT_FILE") and _SYSTEM_SSL_CERT_FILE.is_file():
            env_args.append(f"SSL_CERT_FILE={_SYSTEM_SSL_CERT_FILE}")
        argv = [
            srt_bin,
            "--settings",
            str(settings_path),
            "--",
            "env",
            *env_args,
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

    def _write_srt_settings(self, path: Path, tmp_dir: Path) -> None:
        agy_settings = load_settings().harness_settings.antigravity
        agy_home = (Path.home() / ".gemini" / "antigravity-cli").resolve()
        # Allow writes only under agy's state dir and this review's scratch dir; block agy's own
        # config, OAuth token, builtin skills, and plugins. Do NOT deny `bin/`: agy writes
        # `~/.gemini/antigravity-cli/bin/agentapi` when executing shell commands.
        payload = {
            "allowPty": True,
            "network": {
                "allowedDomains": resolve_allowed_domains(agy_settings),
                "deniedDomains": [],
                "allowLocalBinding": True,
                "allowAllUnixSockets": True,
            },
            "filesystem": {
                "denyRead": [],
                "allowRead": [],
                "allowWrite": [
                    str(agy_home) + "/",
                    str(tmp_dir) + "/",
                ],
                "denyWrite": [
                    str(agy_home / "settings.json"),
                    str(agy_home / "antigravity-oauth-token"),
                    str(agy_home / "builtin") + "/",
                    str(agy_home / "plugins") + "/",
                ],
            },
        }
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    def _interpret(
        self, result: dict | None, returncode: int, stderr_text: str
    ) -> StructuredOutput:
        result_error = ""
        if result is not None and result.get("error"):
            result_error = str(result["error"]).strip()
        if returncode != 0:
            detail = result_error or stderr_text.strip() or f"exit {returncode}"
            raise AdapterError(
                f"antigravity exited {returncode}: {detail}",
                transient=classify_transient(returncode, detail),
            )
        if result is None:
            raise AdapterError("antigravity produced no result event", transient=False)
        if result.get("status") != "SUCCESS":
            detail = (
                result_error or stderr_text.strip() or str(result.get("status") or "unknown error")
            )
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
        # Both binaries are PATH-gated. agy has no offline no-cost auth-status subcommand (`agy
        # models` hits the network), so verify `agy --version` and warn — matching pi/copilot.
        agy_bin = which(self.binary)
        if agy_bin is None:
            return Preflight("fail", f"{self.binary} not found on PATH")
        if which(_SRT_BIN) is None:
            return Preflight(
                "fail", "srt not found on PATH (install @anthropic-ai/sandbox-runtime)"
            )
        probe = run_sync([agy_bin, "--version"], timeout=AUTH_PROBE_TIMEOUT)
        if probe.returncode != 0:
            return Preflight("warn", f"antigravity present ({agy_bin}); could not run --version")
        return Preflight("warn", f"antigravity present ({agy_bin}); auth not verifiable")

    def _resolve_binary(self) -> str:
        resolved = which(self.binary)
        if resolved is None:
            raise AdapterError(f"antigravity binary not found: {self.binary}", transient=False)
        return resolved

    def _resolve_srt(self) -> str:
        resolved = which(_SRT_BIN)
        if resolved is None:
            raise AdapterError(
                "srt not found on PATH (install @anthropic-ai/sandbox-runtime)", transient=False
            )
        return resolved

    def _resolve_effort(self, thinking: str | None) -> str | None:
        if not thinking or thinking == "default":
            return None
        if thinking not in _EFFORT_LEVELS:
            raise AdapterError(
                f"antigravity thinking '{thinking}' invalid; use one of {sorted(_EFFORT_LEVELS)}"
            )
        return thinking


@contextlib.contextmanager
def _schema_file(schema: dict) -> Iterator[Path]:
    try:
        fd, raw_path = tempfile.mkstemp(prefix="aeview-agy-schema-", suffix=".json")
    except OSError as exc:
        raise AdapterError(
            f"antigravity failed to create schema file: {exc}", transient=False
        ) from exc
    path = Path(raw_path)
    try:
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(schema, fh)
        except OSError as exc:
            raise AdapterError(
                f"antigravity failed to write schema file: {exc}", transient=False
            ) from exc
        yield path
    finally:
        with contextlib.suppress(OSError):
            path.unlink(missing_ok=True)


async def _cleanup_conversation(agy_bin: str, conversation_id: str) -> None:
    """Best-effort, bounded deletion of THIS review's saved conversation dir."""
    if ".." in conversation_id or not _VALID_CONV_ID.fullmatch(conversation_id):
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
            await kill_group(proc)


def _nonempty_str(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _as_int(value: object) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return value
    if isinstance(value, (float, str)):
        try:
            return int(float(value))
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
