from __future__ import annotations

import asyncio
import json
import signal
import tempfile
from pathlib import Path

import pytest

from aeview.config import SandboxDomainSettings, Settings
from aeview.harness import antigravity as agy_mod
from aeview.harness import get_adapter, subproc
from aeview.harness.antigravity import (
    BUILTIN_ALLOWED_DOMAINS,
    AntigravityAdapter,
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
    home_dir, tmp_dir, srt_settings_path = review_dirs(log)
    resolved_home = home_dir.resolve()
    resolved_tmp = tmp_dir.resolve()
    assert argv[:5] == ["/bin/srt", "--settings", str(srt_settings_path), "--", "env"]
    agy_idx = argv.index("/bin/agy")
    env_assignments = argv[5:agy_idx]
    assert f"HOME={resolved_home}" in env_assignments
    assert f"TMPDIR={resolved_tmp}" in env_assignments
    assert f"TMP={resolved_tmp}" in env_assignments
    assert f"TEMP={resolved_tmp}" in env_assignments
    assert f"XDG_CONFIG_HOME={resolved_home / '.gemini' / 'config'}" in env_assignments
    assert f"XDG_CACHE_HOME={resolved_home / '.gemini' / 'cache'}" in env_assignments
    assert f"XDG_DATA_HOME={resolved_home / '.gemini' / 'data'}" in env_assignments
    assert f"XDG_STATE_HOME={resolved_home / '.gemini' / 'state'}" in env_assignments
    assert "AGY_CLI_DISABLE_AUTO_UPDATE=true" in env_assignments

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

    # Outer SRT sandbox settings: PTY + local binding + googleapis-only + isolated write holes.
    srt = run_call["srt_settings"]
    assert srt["allowPty"] is True
    assert srt["network"] == {
        "allowedDomains": list(BUILTIN_ALLOWED_DOMAINS),
        "deniedDomains": [],
        "allowLocalBinding": True,
    }
    assert "allowAllUnixSockets" not in srt["network"]
    assert srt["filesystem"]["denyRead"] == []
    assert srt["filesystem"]["allowRead"] == []
    assert srt["filesystem"]["allowWrite"] == [f"{resolved_home / '.gemini'}/", f"{resolved_tmp}/"]
    assert srt["filesystem"]["denyWrite"] == []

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

    # Isolated per-review home and scratch dir were both cleaned up in finally (no unsandboxed
    # post-review subprocess invoked).
    assert len(calls) == 1
    assert not home_dir.exists()
    assert not tmp_dir.exists()


def test_sandbox_domain_settings_resolve_extra_and_only():
    assert SandboxDomainSettings().resolve(BUILTIN_ALLOWED_DOMAINS) == list(BUILTIN_ALLOWED_DOMAINS)
    assert SandboxDomainSettings(
        extra_sandbox_allowed_domains=["googleapis.com", "proxy.internal"]
    ).resolve(BUILTIN_ALLOWED_DOMAINS) == [*BUILTIN_ALLOWED_DOMAINS, "proxy.internal"]
    assert SandboxDomainSettings(
        extra_sandbox_allowed_domains=["ignored.internal"],
        only_sandbox_allowed_domains=["only.internal"],
    ).resolve(BUILTIN_ALLOWED_DOMAINS) == ["only.internal"]
    assert (
        SandboxDomainSettings(only_sandbox_allowed_domains=[]).resolve(BUILTIN_ALLOWED_DOMAINS)
        == []
    )


async def test_srt_settings_honor_extra_and_only_and_wipe_stale_tmp(spawn, aeview_home, tmp_path):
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
    _, tmp_dir, srt_settings_path = review_dirs(log)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    stale = tmp_dir / "leftover.txt"
    stale.write_text("stale", encoding="utf-8")

    queue.append(_ok_proc())
    await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, log)
    assert not stale.exists()
    srt = json.loads(srt_settings_path.read_text(encoding="utf-8"))
    # Extra unions onto built-ins without dropping them.
    assert set(BUILTIN_ALLOWED_DOMAINS) <= set(srt["network"]["allowedDomains"])
    assert "corp-gateway.internal" in srt["network"]["allowedDomains"]

    # onlySandboxAllowedDomains: [] replaces built-ins with an empty allowlist (fail-closed).
    settings_file.write_text(
        json.dumps(
            {
                "harnessSettings": {
                    "antigravity": {
                        "extraSandboxAllowedDomains": ["ignored.internal"],
                        "onlySandboxAllowedDomains": [],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    queue.append(_ok_proc())
    await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, log)
    srt_only = json.loads(srt_settings_path.read_text(encoding="utf-8"))
    assert srt_only["network"]["allowedDomains"] == []


async def test_isolated_home_seeds_minimal_files_excludes_settings_and_cleans_up(
    aeview_home, monkeypatch, tmp_path
):
    real_home = aeview_home.parent
    src_agy = real_home / ".gemini" / "antigravity-cli"
    src_agy.mkdir(parents=True)
    (src_agy / "installation_id").write_text("inst-1", encoding="utf-8")
    (src_agy / "jetski_state.pbtxt").write_text("state", encoding="utf-8")
    (src_agy / "antigravity-oauth-token").write_text("secret-token", encoding="utf-8")
    (src_agy / "settings.json").write_text('{"permissions": {"allow": ["command(*)"]}}')
    real_keychains = real_home / "Library" / "Keychains"
    real_keychains.mkdir(parents=True)
    keychain_file = real_keychains / "login.keychain-db"
    keychain_file.write_text("kc", encoding="utf-8")

    log = tmp_path / "inst" / "review.log"
    home_dir, _, _ = review_dirs(log)
    seen_during_run: dict[str, object] = {}

    async def inspecting_exec(*_argv, **_kwargs):
        seeded_agy = home_dir / ".gemini" / "antigravity-cli"
        seen_during_run["files"] = sorted(p.name for p in seeded_agy.iterdir())
        seen_during_run["token_mode"] = (
            seeded_agy / "antigravity-oauth-token"
        ).stat().st_mode & 0o777
        kc_link = home_dir / "Library" / "Keychains"
        seen_during_run["kc_is_symlink"] = kc_link.is_symlink()
        seen_during_run["kc_target"] = kc_link.resolve()
        return _ok_proc()

    monkeypatch.setattr("asyncio.create_subprocess_exec", inspecting_exec)
    monkeypatch.setattr("aeview.harness.antigravity.which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(subproc, "signal_group", lambda _pid, _sig: False)

    out = await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, log)
    assert out.review.verdict == "approve"
    # User's settings.json is deliberately NOT copied into the isolated home.
    assert seen_during_run["files"] == [
        "antigravity-oauth-token",
        "installation_id",
        "jetski_state.pbtxt",
    ]
    assert seen_during_run["token_mode"] == 0o600
    assert seen_during_run["kc_is_symlink"] is True
    assert seen_during_run["kc_target"] == real_keychains.resolve()
    # Isolated home (and seeded secret) is deleted in finally; real Keychains is untouched.
    assert not home_dir.exists()
    assert keychain_file.exists()


async def test_wipe_only_this_review_home_and_isolate_siblings(aeview_home, monkeypatch, tmp_path):
    real_home = aeview_home.parent
    real_keychains = real_home / "Library" / "Keychains"
    real_keychains.mkdir(parents=True)

    inst_dir = tmp_path / "reviewers" / "default" / "antigravity-gemini-4-neon"
    log = inst_dir / "review.log"
    expected_home = inst_dir / "agy-home"
    expected_tmp = inst_dir / "agy-tmp"
    # Plant stale leftovers in this review's home (including a leaked settings.json and an old
    # Keychains symlink) plus a sibling review's home that must remain untouched.
    stale_agy = expected_home / ".gemini" / "antigravity-cli"
    stale_agy.mkdir(parents=True)
    (stale_agy / "settings.json").write_text('{"permissions": {"allow": ["command(*)"]}}')
    (expected_home / "Library").mkdir(parents=True)
    stale_target = tmp_path / "old-keychains"
    stale_target.mkdir()
    (expected_home / "Library" / "Keychains").symlink_to(stale_target)

    sibling_home = tmp_path / "reviewers" / "security" / "antigravity-gemini-4-neon" / "agy-home"
    sibling_marker = sibling_home / "keep.txt"
    sibling_home.mkdir(parents=True)
    sibling_marker.write_text("sibling-state", encoding="utf-8")

    observed: dict[str, object] = {}

    async def inspecting_exec(*argv, **_kwargs):
        observed["argv"] = list(argv)
        observed["stale_settings_present"] = (stale_agy / "settings.json").exists()
        observed["kc_target"] = (expected_home / "Library" / "Keychains").resolve()
        observed["sibling_intact"] = sibling_marker.exists()
        return _ok_proc()

    monkeypatch.setattr("asyncio.create_subprocess_exec", inspecting_exec)
    monkeypatch.setattr("aeview.harness.antigravity.which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(subproc, "signal_group", lambda _pid, _sig: False)

    await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, log)
    assert f"HOME={expected_home.resolve()}" in observed["argv"]  # type: ignore[operator]
    assert f"TMPDIR={expected_tmp.resolve()}" in observed["argv"]  # type: ignore[operator]
    assert observed["stale_settings_present"] is False
    assert observed["kc_target"] == real_keychains.resolve()
    assert observed["sibling_intact"] is True
    assert sibling_marker.exists()
    assert not expected_home.exists()
    assert not expected_tmp.exists()


async def test_pre_run_cleanup_restores_readonly_dir_and_rejects_unremovable_home(
    aeview_home, monkeypatch, tmp_path
):
    real_home = aeview_home.parent
    src_agy = real_home / ".gemini" / "antigravity-cli"
    src_agy.mkdir(parents=True)
    (src_agy / "installation_id").write_text("real-id", encoding="utf-8")

    external_sentinel = tmp_path / "external_sentinel.txt"
    external_sentinel.write_text("do-not-overwrite", encoding="utf-8")

    log = tmp_path / "inst" / "review.log"
    home_dir, _, _ = review_dirs(log)
    # Simulate a hostile previous attempt that planted a symlink to an external file and
    # stripped write permission from the containing directory (chmod 0500).
    hardened_agy = home_dir / ".gemini" / "antigravity-cli"
    hardened_agy.mkdir(parents=True)
    (hardened_agy / "installation_id").symlink_to(external_sentinel)
    hardened_agy.chmod(0o500)

    monkeypatch.setattr("aeview.harness.antigravity.which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(subproc, "signal_group", lambda _pid, _sig: False)

    async def ok_exec(*_argv, **_kwargs):
        return _ok_proc()

    monkeypatch.setattr("asyncio.create_subprocess_exec", ok_exec)
    try:
        out = await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, log)
        assert out.review.verdict == "approve"
        # External sentinel was never overwritten through the planted symlink.
        assert external_sentinel.read_text(encoding="utf-8") == "do-not-overwrite"
        assert not home_dir.exists()
    finally:
        if hardened_agy.exists():
            hardened_agy.chmod(0o700)

    # If stale home removal genuinely fails (e.g. immutable file), startup fails closed before
    # seeding any credentials.
    seeded = False

    def spy_seed(h: Path) -> Path:
        nonlocal seeded
        seeded = True
        return agy_mod._seed_home_dir(h)

    monkeypatch.setattr(
        agy_mod, "_remove_tree", lambda _p: (_ for _ in ()).throw(PermissionError("immutable"))
    )
    monkeypatch.setattr(agy_mod, "_seed_home_dir", spy_seed)
    with pytest.raises(AdapterError, match="immutable") as ei:
        await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "inst2" / "log")
    assert ei.value.transient is False
    assert seeded is False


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
    assert not any(arg.startswith("SSL_CERT_FILE=") for arg in calls[1]["argv"])

    # Unset SSL_CERT_FILE + missing bundle -> omitted.
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.setattr(agy_mod, "_SYSTEM_SSL_CERT_FILE", tmp_path / "missing.pem")
    queue.append(_ok_proc())
    await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "r3" / "review.log")
    assert not any(arg.startswith("SSL_CERT_FILE=") for arg in calls[2]["argv"])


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
    queue.append(_ok_proc())

    await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "l1", "default")
    await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "l2", None)
    assert "--effort" not in calls[0]["argv"]
    assert "--effort" not in calls[1]["argv"]


async def test_invalid_thinking_fails_fast_without_spawning(spawn, tmp_path):
    calls, _ = spawn
    with pytest.raises(AdapterError, match="invalid") as ei:
        await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "log", "ultra")
    assert ei.value.transient is False
    assert calls == []


async def test_binary_override_used_inside_srt_argv(spawn, monkeypatch, tmp_path):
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
    assert len(calls) == 1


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


@pytest.mark.parametrize(
    ("result_body", "expected_detail"),
    [
        ({"status": "FAILED"}, "FAILED"),
        ({}, "unknown error"),
    ],
)
async def test_result_status_error_falls_back_to_status_string_and_unknown_error(
    spawn, tmp_path, result_body, expected_detail
):
    _, queue = spawn
    stream = _jsonl(_init_event(), {"event": "result", "result": result_body})
    queue.append(FakeProc(stream, stderr=b"", returncode=0))
    with pytest.raises(AdapterError, match=expected_detail) as ei:
        await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, tmp_path / "log")
    assert ei.value.transient is False


async def test_scratch_dir_oserror_is_normalized_and_logged(aeview_home, monkeypatch, tmp_path):
    del aeview_home
    monkeypatch.setattr("aeview.harness.antigravity.which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(
        agy_mod,
        "_seed_home_dir",
        lambda _home: (_ for _ in ()).throw(OSError("no space left on device")),
    )
    log = tmp_path / "inst" / "review.log"
    with pytest.raises(AdapterError, match="no space left on device") as ei:
        await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, log)
    assert ei.value.transient is False
    lines = [json.loads(ln) for ln in log.read_text().splitlines()]
    assert lines[-1]["kind"] == "error"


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
async def test_non_dict_result_value_raises_no_result_event_and_cleans_home(
    spawn, tmp_path, bad_result
):
    _, queue = spawn
    stream = _jsonl(
        _init_event("conv-init-only"),
        {"event": "result", "result": bad_result},
    )
    queue.append(FakeProc(stream, returncode=0))
    log = tmp_path / "inst" / "review.log"
    home_dir, _, _ = review_dirs(log)
    with pytest.raises(AdapterError, match="no result event") as ei:
        await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, log)
    assert ei.value.transient is False
    assert not home_dir.exists()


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


async def test_timeout_fails_fast_and_cleans_up_home_dir(aeview_home, monkeypatch, tmp_path):
    del aeview_home
    seen_signals: list[int] = []
    init_bytes = _jsonl(_init_event("conv-timeout"))

    class _SlowProc(FakeProc):
        def __init__(self) -> None:
            super().__init__(init_bytes, returncode=None)

        async def wait(self) -> int:
            await asyncio.sleep(10)
            return 0

    hang: _SlowProc | None = None

    async def fake_exec(*_argv, **_k):
        nonlocal hang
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

    log = tmp_path / "inst" / "review.log"
    home_dir, _, _ = review_dirs(log)
    with pytest.raises(AdapterError, match="timed out") as ei:
        await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, log, timeout=0.05)
    assert ei.value.transient is False
    assert signal.SIGTERM in seen_signals
    assert not home_dir.exists()
    lines = [json.loads(ln) for ln in log.read_text().splitlines()]
    assert lines[-1]["kind"] == "error"


async def test_cancelled_error_propagates_signals_group_and_cleans_up_home(
    aeview_home, monkeypatch, tmp_path
):
    del aeview_home
    started = asyncio.Event()
    seen_signals: list[int] = []

    class _Hang(FakeProc):
        def __init__(self) -> None:
            super().__init__(_jsonl(_init_event("conv-cancel")), returncode=None)

        async def wait(self) -> int:
            started.set()
            await asyncio.sleep(30)
            return self.returncode if self.returncode is not None else 0

    hang: _Hang | None = None

    async def fake_exec(*_argv, **_k):
        nonlocal hang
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

    log = tmp_path / "inst" / "review.log"
    home_dir, _, _ = review_dirs(log)
    task = asyncio.create_task(AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, log))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert signal.SIGTERM in seen_signals
    assert not home_dir.exists()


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


async def test_finally_removes_home_and_tmp_and_logs_cleanup_error(
    aeview_home, monkeypatch, tmp_path
):
    del aeview_home
    orig_writer_cls = agy_mod.EventLogWriter
    orig_remove = agy_mod._remove_tree
    created_writers: list[_TrackingWriter] = []

    class _TrackingWriter(orig_writer_cls):
        def __init__(self, *a, **k) -> None:
            super().__init__(*a, **k)
            self.was_closed = False
            created_writers.append(self)

        def close(self) -> None:
            self.was_closed = True
            super().close()

    call_count = 0

    def fail_on_final_home(path: Path) -> None:
        nonlocal call_count
        call_count += 1
        # Startup calls _remove_tree twice (home_dir, tmp_dir); fail on the 3rd call (finally home)
        # so tmp_dir still gets cleaned and the error is logged before writer.close().
        if call_count == 3:
            raise OSError("device busy")
        orig_remove(path)

    async def fake_exec(*_a, **_k):
        return _ok_proc()

    monkeypatch.setattr(agy_mod, "EventLogWriter", _TrackingWriter)
    monkeypatch.setattr(agy_mod, "_remove_tree", fail_on_final_home)
    monkeypatch.setattr("asyncio.create_subprocess_exec", fake_exec)
    monkeypatch.setattr("aeview.harness.antigravity.which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(subproc, "signal_group", lambda _pid, _sig: False)

    log = tmp_path / "inst" / "review.log"
    home_dir, tmp_dir, _ = review_dirs(log)
    out = await AntigravityAdapter().run("p", "gemini-4-neon", tmp_path, log)
    assert out.review.verdict == "approve"
    assert not tmp_dir.exists()
    assert created_writers[-1].was_closed is True
    lines = [json.loads(ln) for ln in log.read_text().splitlines()]
    assert any(
        ln["kind"] == "event"
        and ln["event"].get("type") == "aeview.cleanup_error"
        and "device busy" in ln["event"].get("error", "")
        for ln in lines
    )
    # Clean up the intentionally retained home_dir from the test tempdir.
    orig_remove(home_dir)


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
