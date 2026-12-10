"""antigravity adapter: validated structured output + SRT sandbox via the agy CLI.

Runs Antigravity through its headless stream-JSON CLI (`agy --input-format stream-json
--output-format stream-json --json-schema <path>`), wrapped in Anthropic Sandbox Runtime (`srt`)
so the whole process tree is read-anywhere / write-nowhere at the OS level while read-only shell
commands (`rg`, `grep`, `find`, `ls`, `git diff/log/show/status`) stay available for full review
context. The prompt is fed verbatim as a single NDJSON user event on stdin so large inline diffs
never hit OS argv limits. `agy` validates and reprompts against the JSON Schema and emits
`structured_output` on the terminal `result` event (`schema_support="validated"`).

Read-only enforcement & isolation (live-verified against `agy 1.5.20` + `srt`):
- Each invocation gets an isolated per-review `agy-home/` and `agy-tmp/` beside `log_path`
  (mirroring `pi.py`'s isolation). `agy-home/.gemini/antigravity-cli/` is seeded with minimal
  state files (`installation_id`, `jetski_state.pbtxt`, `antigravity-oauth-token` at `0o600` —
  deliberately NOT the user's `settings.json`, so interactive allow-lists, MCP servers, and hooks
  cannot leak into the review); on macOS, `agy-home/Library/Keychains` symlinks read-only to
  `~/Library/Keychains` so Keychain silent auth works without granting writes to the real home.
- Outer `srt` OS sandbox wraps the entire `agy` process tree with `allowPty: true` (for
  `run_command` PTY allocation), `allowLocalBinding: true` (`agy` binds `127.0.0.1:0`), a
  network domain allowlist (`harnessSettings.antigravity`), and `allowWrite` scoped strictly to
  `agy-home/.gemini/` and `agy-tmp/`. Neither the repo nor the user's real home is writable.
- Inner `agy --settings` JSON (session-only, never saved) sets `toolPermission: "always-proceed"`
  (so read-only shell commands run headlessly inside `srt`), `allowNonWorkspaceAccess: true`,
  `enableTerminalSandbox: false` (`srt` already wraps the tree), and `permissions.deny` blocking
  `write_file(*)`, `write_file(/)`, `read_url(*)`, `execute_url(*)`, and `mcp(*)` as
  defense-in-depth.
- `--disable-slash-commands` prevents prompt text from triggering slash-command/skill expansion.
- `finally` removes both per-review `agy-home/` and `agy-tmp/` (restoring directory permissions
  without following symlinks so sandbox-hardened dirs cannot survive, and logging any cleanup
  failure to `review.log`), leaving zero conversation state, scratch files, or seeded credentials
  on disk and running no unsandboxed post-review subprocess.

`agy` and `srt` are PATH-gated (not bundled). `settings.overrideHarnessBinaries["antigravity"]` is
argv[0] for `agy`; absent/empty falls back to `which("agy")`; `srt` is always `which("srt")`.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import tempfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from shutil import which

from ..config import load_settings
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
from .subproc import communicate_jsonl

# Valid `--effort` levels accepted by the `agy` CLI; "default"/None leaves the flag unset.
_EFFORT_LEVELS = frozenset({"low", "medium", "high", "xhigh", "max"})

# Built-in Google API hosts hit by `agy` (including OAuth token refresh on oauth2.googleapis.com).
# Custom proxies / endpoints go in harnessSettings.antigravity.extraSandboxAllowedDomains (or a
# full replacement via onlySandboxAllowedDomains).
BUILTIN_ALLOWED_DOMAINS: tuple[str, ...] = (
    "googleapis.com",
    "*.googleapis.com",
)

_SRT_BIN = "srt"
# macOS Seatbelt blocks Go's trustd Mach IPC (`x509: OSStatus -26276`) unless SSL_CERT_FILE
# points crypto/x509 at the system CA bundle directly.
_SYSTEM_SSL_CERT_FILE = Path("/etc/ssl/cert.pem")

# Minimal files copied from ~/.gemini/antigravity-cli into the per-review `agy-home/`.
# Deliberately excludes `settings.json` so user allow-lists, MCP servers, and hooks stay isolated.
_SEEDED_HOME_FILES = ("installation_id", "jetski_state.pbtxt", "antigravity-oauth-token")

# Session-only settings passed via `agy --settings` (never persisted to settings.json).
# Outer `srt` enforces OS-level write-nowhere across the repo and real home plus network domain
# allowlisting, so `toolPermission: "always-proceed"` safely permits read-only `run_command`
# (rg/git/ls) while deny rules block file-write, URL, and MCP tools as defense-in-depth.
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


def review_dirs(log_path: Path) -> tuple[Path, Path, Path]:
    """Derive this review's isolated home, temp dir, and SRT settings path from `log_path`.

    Fan-out / dedup pass `review.log` or `dedup.log` under the instance dir; keeping `agy-home/`,
    `agy-tmp/`, and `srt-settings.json` as siblings prevents concurrent reviews from colliding.
    """
    review_dir = log_path.parent
    return (
        review_dir / "agy-home",
        review_dir / "agy-tmp",
        review_dir / "srt-settings.json",
    )


def _seed_home_dir(home_dir: Path) -> Path:
    """Create the per-review isolated `$HOME` for `agy` and return its resolved `.gemini/` dir."""
    gemini_dir = home_dir / ".gemini"
    agy_dir = gemini_dir / "antigravity-cli"
    agy_dir.mkdir(parents=True, exist_ok=False)
    real_home = Path.home().resolve()
    # On macOS, agy reads OAuth credentials from the login Keychain under $HOME/Library/Keychains.
    # Symlinking only Keychains (outside SRT allowWrite) enables read-only silent auth with zero
    # write access to the real home directory.
    real_keychains = real_home / "Library" / "Keychains"
    if real_keychains.is_dir():
        lib_dir = home_dir / "Library"
        lib_dir.mkdir(exist_ok=False)
        (lib_dir / "Keychains").symlink_to(real_keychains)
    src_agy = real_home / ".gemini" / "antigravity-cli"
    for name in _SEEDED_HOME_FILES:
        src = src_agy / name
        if src.is_file():
            dest = agy_dir / name
            shutil.copy2(src, dest)
            if name == "antigravity-oauth-token":
                dest.chmod(0o600)
    return gemini_dir.resolve()


def _chmod_dirs_writable(root: Path) -> None:
    """Restore owner rwx on real directories so `rmtree` can descend and unlink hardened trees."""
    stack = [root]
    while stack:
        current = stack.pop()
        if current.is_symlink() or not current.is_dir():
            continue
        with contextlib.suppress(OSError):
            current.chmod(0o700)
        with contextlib.suppress(OSError):
            for entry in os.scandir(current):
                if not entry.is_symlink() and entry.is_dir(follow_symlinks=False):
                    stack.append(Path(entry.path))


def _remove_tree(path: Path) -> None:
    """Strictly remove a per-review dir (or leftover symlink), restoring dir permissions first.

    `shutil.rmtree` uses `follow_symlinks=False`, so nested symlinks (including macOS
    `Library/Keychains`) are unlinked without touching their targets.
    """
    if path.is_symlink():
        path.unlink()
        return
    if not path.exists():
        return
    _chmod_dirs_writable(path)
    shutil.rmtree(path)


@dataclass(slots=True)
class _StreamState:
    """In-memory projection of the stream-json output (O(1) memory; raw events go to review.log)."""

    last_result: dict | None = None

    def observe(self, event: dict) -> None:
        if event.get("event") == "result" and isinstance(event.get("result"), dict):
            self.last_result = event["result"]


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
        home_dir, tmp_dir, settings_path = review_dirs(log_path)
        writer = EventLogWriter(log_path, harness=self.name, model=model)
        state = _StreamState()
        try:
            # Fail closed if a stale dir cannot be removed, then create fresh dirs (exist_ok=False)
            # so seeding can never follow a sandbox-planted symlink from an earlier attempt.
            _remove_tree(home_dir)
            _remove_tree(tmp_dir)
            home_dir.mkdir(parents=True, exist_ok=False)
            tmp_dir.mkdir(parents=True, exist_ok=False)
            resolved_home = home_dir.resolve()
            resolved_tmp = tmp_dir.resolve()
            gemini_dir = _seed_home_dir(resolved_home)
            self._write_srt_settings(settings_path, gemini_dir, resolved_tmp)
            with _schema_file(schema) as schema_path:
                argv = self._argv(
                    srt_bin,
                    settings_path,
                    agy_bin,
                    schema_path,
                    resolved_home,
                    resolved_tmp,
                    model,
                    effort,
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
            try:
                for cleanup_dir in (home_dir, tmp_dir):
                    try:
                        _remove_tree(cleanup_dir)
                    except OSError as exc:
                        writer.append(
                            {
                                "type": "aeview.cleanup_error",
                                "path": str(cleanup_dir),
                                "error": str(exc),
                            }
                        )
            finally:
                writer.close()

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
        home_dir: Path,
        tmp_dir: Path,
        model: str,
        effort: str | None,
    ) -> list[str]:
        # Set HOME/TMPDIR/TMP/TEMP and XDG_* on the inner `env` argv rather than srt's outer env
        # (srt's mux Unix socket hits EINVAL under deep TMPDIR paths on macOS sandbox-exec).
        xdg_root = home_dir / ".gemini"
        env_args = [
            f"HOME={home_dir}",
            f"TMPDIR={tmp_dir}",
            f"TMP={tmp_dir}",
            f"TEMP={tmp_dir}",
            f"XDG_CONFIG_HOME={xdg_root / 'config'}",
            f"XDG_CACHE_HOME={xdg_root / 'cache'}",
            f"XDG_DATA_HOME={xdg_root / 'data'}",
            f"XDG_STATE_HOME={xdg_root / 'state'}",
            "AGY_CLI_DISABLE_AUTO_UPDATE=true",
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

    def _write_srt_settings(self, path: Path, gemini_dir: Path, tmp_dir: Path) -> None:
        agy_settings = load_settings().harness_settings.antigravity
        # Allow writes strictly to this review's isolated `.gemini/` and scratch dirs; neither
        # the repo nor the user's real home is writable.
        payload = {
            "allowPty": True,
            "network": {
                "allowedDomains": agy_settings.resolve(BUILTIN_ALLOWED_DOMAINS),
                "deniedDomains": [],
                "allowLocalBinding": True,
            },
            "filesystem": {
                "denyRead": [],
                "allowRead": [],
                "allowWrite": [
                    str(gemini_dir) + "/",
                    str(tmp_dir) + "/",
                ],
                "denyWrite": [],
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
