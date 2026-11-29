"""Comprehensive unit and security tests for colab_portal.local_bridge & client."""

from __future__ import annotations

import json
import os
import socket
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from colab_portal.client import DEFAULT_ENV_FILE, LocalCPUClient, LocalCPUError
from colab_portal.local_bridge import (
    SCRUBBED_ENV_KEYS,
    BridgeConfig,
    LocalCPUBridge,
    SandboxViolation,
    resolve_in_workspace,
)


def _raw_post(url: str, payload: dict[str, object], headers: dict[str, str] | None = None) -> tuple[int, dict[str, object]]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **(headers or {})},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


# ---------------------------------------------------------------------------
# BridgeConfig loopback enforcement
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_host", ["0.0.0.0", "192.168.1.10", "::", "example.com", ""])
def test_bridge_config_rejects_non_loopback_host(tmp_path: Path, bad_host: str) -> None:
    cfg = BridgeConfig(workspace=tmp_path, host=bad_host)
    with pytest.raises(ValueError, match="loopback"):
        cfg.resolved()


@pytest.mark.parametrize("good_host", ["127.0.0.1", "localhost"])
def test_bridge_config_accepts_loopback_host(tmp_path: Path, good_host: str) -> None:
    resolved = BridgeConfig(workspace=tmp_path, host=good_host).resolved()
    assert resolved.host == "127.0.0.1"
    assert resolved.workspace == tmp_path.resolve()
    assert len(resolved.token) >= 32


def test_bridge_config_replaces_whitespace_only_token(tmp_path: Path) -> None:
    resolved = BridgeConfig(workspace=tmp_path, token="   \t\n  ").resolved()
    assert resolved.token.strip() == resolved.token
    assert len(resolved.token) >= 32


def test_bridge_requires_existing_workspace_dir(tmp_path: Path) -> None:
    missing = tmp_path / "does-not-exist"
    with pytest.raises(FileNotFoundError):
        LocalCPUBridge(BridgeConfig(workspace=missing))


# ---------------------------------------------------------------------------
# Health & authentication
# ---------------------------------------------------------------------------


def test_health_unauthenticated_and_no_secret_leak(tmp_path: Path) -> None:
    secret_token = "super-secret-bridge-token-value"
    ws = tmp_path / "my_secret_workspace"
    ws.mkdir()
    with LocalCPUBridge(
        BridgeConfig(workspace=ws, token=secret_token, read_only=True, allow_shell=False, audit_log=False)
    ) as bridge:
        with urllib.request.urlopen(f"{bridge.url}/health", timeout=5.0) as resp:
            assert resp.status == 200
            raw = resp.read().decode("utf-8")
        data = json.loads(raw)
        assert data == {"ok": True, "read_only": True, "allow_shell": False}
        assert secret_token not in raw
        assert str(ws) not in raw
        assert str(ws.resolve()) not in raw
        assert "my_secret_workspace" not in raw

        # LocalCPUClient.health() matches
        client = LocalCPUClient(bridge.url, "not-even-needed-for-health")
        assert client.health() == data


@pytest.mark.parametrize(
    ("route", "payload"),
    [
        ("/v1/fs/list", {"path": "."}),
        ("/v1/fs/read", {"path": "a.txt"}),
        ("/v1/fs/write", {"path": "a.txt", "content": "hi"}),
        ("/v1/exec/run", {"argv": [sys.executable, "-c", "print(1)"]}),
    ],
)
def test_missing_or_invalid_bearer_token_returns_401(
    tmp_path: Path, route: str, payload: dict[str, object]
) -> None:
    with LocalCPUBridge(BridgeConfig(workspace=tmp_path, token="correct-token", audit_log=False)) as bridge:
        # Missing Authorization header
        status, body = _raw_post(f"{bridge.url}{route}", payload)
        assert status == 401
        assert body["error"] == "Unauthorized"

        # Non-Bearer Authorization header
        status, _ = _raw_post(f"{bridge.url}{route}", payload, headers={"Authorization": "Basic dXNlcjpwYXNz"})
        assert status == 401

        # Empty Bearer token
        status, _ = _raw_post(f"{bridge.url}{route}", payload, headers={"Authorization": "Bearer "})
        assert status == 401

        # Non-ASCII Bearer token (latin-1 compatible via urllib and raw UTF-8 via socket)
        status, body = _raw_post(f"{bridge.url}{route}", payload, headers={"Authorization": "Bearer café-tökên"})
        assert status == 401
        assert body["error"] == "Unauthorized"

        # Wrong Bearer token via LocalCPUClient
        bad_client = LocalCPUClient(bridge.url, "wrong-token")
        with pytest.raises(LocalCPUError) as exc_info:
            if route == "/v1/fs/list":
                bad_client.list_dir(".")
            elif route == "/v1/fs/read":
                bad_client.read_file("a.txt")
            elif route == "/v1/fs/write":
                bad_client.write_file("a.txt", "hi")
            else:
                bad_client.run_cmd([sys.executable, "-c", "print(1)"])
        assert exc_info.value.status == 401


def test_non_ascii_utf8_bearer_token_returns_401_cleanly(tmp_path: Path) -> None:
    with LocalCPUBridge(BridgeConfig(workspace=tmp_path, token="ascii-secret", audit_log=False)) as bridge:
        body_bytes = b'{"path":"."}'
        req_bytes = (
            b"POST /v1/fs/list HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Content-Type: application/json\r\n"
            + f"Content-Length: {len(body_bytes)}\r\n".encode("ascii")
            + "Authorization: Bearer 🔑-non-ascii-token\r\n".encode("utf-8")
            + b"Connection: close\r\n\r\n"
            + body_bytes
        )
        with socket.create_connection(("127.0.0.1", bridge.port), timeout=5.0) as sock:
            sock.sendall(req_bytes)
            chunks = []
            while True:
                data = sock.recv(4096)
                if not data:
                    break
                chunks.append(data)
        raw_resp = b"".join(chunks).decode("utf-8")
        assert raw_resp.startswith("HTTP/1.1 401 ")
        assert '"Unauthorized"' in raw_resp


# ---------------------------------------------------------------------------
# LocalCPUClient happy path & from_env
# ---------------------------------------------------------------------------


def test_client_happy_path_write_list_read(tmp_path: Path) -> None:
    with LocalCPUBridge(BridgeConfig(workspace=tmp_path, audit_log=False)) as bridge:
        client = LocalCPUClient(bridge.url, bridge.config.token)

        res = client.write_file("nested/dir/hello.txt", "hello world\n")
        assert res == {"path": "nested/dir/hello.txt", "bytes": 12}

        # Atomic write leaves no leftover .tmp files
        leftovers = [p.name for p in (tmp_path / "nested" / "dir").iterdir()]
        assert leftovers == ["hello.txt"]

        assert client.read_file("nested/dir/hello.txt") == "hello world\n"

        # Overwrite atomically
        client.write_file("nested/dir/hello.txt", "updated")
        assert client.read_file("nested/dir/hello.txt") == "updated"

        root_entries = client.list_dir(".")
        assert root_entries == [{"name": "nested", "path": "nested", "type": "dir", "size": None}]

        dir_entries = client.list_dir("nested/dir")
        assert dir_entries == [
            {"name": "hello.txt", "path": "nested/dir/hello.txt", "type": "file", "size": 7}
        ]


def test_client_from_env_and_file_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("COLAB_PORTAL_EXEC_URL", raising=False)
    monkeypatch.delenv("COLAB_PORTAL_EXEC_TOKEN", raising=False)

    env_file = tmp_path / "exec.env"
    with pytest.raises(RuntimeError, match="COLAB_PORTAL_EXEC_URL"):
        LocalCPUClient.from_env(env_file=env_file)

    env_file.write_text(
        "# comment\nCOLAB_PORTAL_EXEC_URL=http://127.0.0.1:18081/\nCOLAB_PORTAL_EXEC_TOKEN=tok-from-file\n",
        encoding="utf-8",
    )
    c1 = LocalCPUClient.from_env(env_file=env_file)
    assert c1.base_url == "http://127.0.0.1:18081"
    assert c1.token == "tok-from-file"

    monkeypatch.setenv("COLAB_PORTAL_EXEC_URL", "http://127.0.0.1:19999")
    monkeypatch.setenv("COLAB_PORTAL_EXEC_TOKEN", "tok-from-env")
    c2 = LocalCPUClient.from_env(env_file=env_file)
    assert c2.base_url == "http://127.0.0.1:19999"
    assert c2.token == "tok-from-env"
    assert DEFAULT_ENV_FILE == Path("/tmp/.colab_portal_exec.env")


# ---------------------------------------------------------------------------
# Path traversal, absolute paths, NUL bytes, symlink escape (403 SandboxViolation)
# ---------------------------------------------------------------------------


def test_path_traversal_absolute_nul_and_symlink_escape_return_403(tmp_path: Path) -> None:
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    outside_file = outside_dir / "outside.txt"
    outside_file.write_text("secret outside", encoding="utf-8")

    ws = tmp_path / "workspace"
    ws.mkdir()
    (ws / "link_to_etc").symlink_to("/etc/passwd")
    (ws / "link_to_outside_file").symlink_to(outside_file)
    (ws / "link_to_outside_dir").symlink_to(outside_dir)

    escape_paths = [
        "../outside/outside.txt",
        "sub/../../outside/outside.txt",
        "/etc/passwd",
        "foo\x00bar.txt",
        "link_to_etc",
        "link_to_outside_file",
        "link_to_outside_dir/outside.txt",
    ]

    for bad_path in escape_paths:
        with pytest.raises(SandboxViolation):
            resolve_in_workspace(ws.resolve(), bad_path)

    with LocalCPUBridge(BridgeConfig(workspace=ws, audit_log=False)) as bridge:
        client = LocalCPUClient(bridge.url, bridge.config.token)

        for bad_path in escape_paths:
            with pytest.raises(LocalCPUError) as exc_read:
                client.read_file(bad_path)
            assert exc_read.value.status == 403, f"read_file({bad_path!r}) should be 403"

            with pytest.raises(LocalCPUError) as exc_write:
                client.write_file(bad_path, "pwn")
            assert exc_write.value.status == 403, f"write_file({bad_path!r}) should be 403"

        for bad_dir in ["../outside", "/etc", "dir\x00x", "link_to_outside_dir"]:
            with pytest.raises(LocalCPUError) as exc_list:
                client.list_dir(bad_dir)
            assert exc_list.value.status == 403, f"list_dir({bad_dir!r}) should be 403"

        # Root directory cannot be targeted for file read/write
        with pytest.raises(LocalCPUError) as exc_root_read:
            client.read_file(".")
        assert exc_root_read.value.status == 403
        with pytest.raises(LocalCPUError) as exc_root_write:
            client.write_file(".", "nope")
        assert exc_root_write.value.status == 403

        # list_dir('.') hides escaping symlinks
        assert client.list_dir(".") == []
        assert not (outside_dir / "pwn").exists()


# ---------------------------------------------------------------------------
# Sensitive path denylist & .env.example allowlist
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "sensitive_path",
    [
        ".env",
        ".ENV",
        ".env.local",
        ".Env.Local",
        ".env.production",
        "sub/.env",
        ".git/config",
        ".Git/Config",
        ".git/credentials",
        ".git/hooks",
        ".git/hooks/pre-commit",
        ".GIT/HOOKS/post-checkout",
        ".ssh/id_ed25519",
        ".SSH/ID_ED25519",
        ".ssh/config",
        "id_rsa",
        "ID_RSA",
        "keys/id_rsa.pub",
        "id_ecdsa",
        ".aws/credentials",
        ".AWS/CREDENTIALS",
        ".kube/config",
        ".gnupg/secring.gpg",
        ".netrc",
        ".npmrc",
        ".pypirc",
        "credentials",
        "credentials.json",
    ],
)
def test_sensitive_path_denylist_blocks_read_and_write(tmp_path: Path, sensitive_path: str) -> None:
    target = tmp_path / sensitive_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("TOP_SECRET", encoding="utf-8")

    with pytest.raises(SandboxViolation):
        resolve_in_workspace(tmp_path.resolve(), sensitive_path)

    with LocalCPUBridge(BridgeConfig(workspace=tmp_path, audit_log=False)) as bridge:
        client = LocalCPUClient(bridge.url, bridge.config.token)
        with pytest.raises(LocalCPUError) as exc_r:
            client.read_file(sensitive_path)
        assert exc_r.value.status == 403

        with pytest.raises(LocalCPUError) as exc_w:
            client.write_file(sensitive_path, "overwrite")
        assert exc_w.value.status == 403

        assert target.read_text(encoding="utf-8") == "TOP_SECRET"


def test_env_example_and_sample_allowed_while_secrets_hidden_in_list(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("SECRET=1", encoding="utf-8")
    (tmp_path / ".env.local").write_text("SECRET=2", encoding="utf-8")
    (tmp_path / ".env.example").write_text("SECRET=changeme", encoding="utf-8")
    (tmp_path / ".env.sample").write_text("SECRET=sample", encoding="utf-8")

    with LocalCPUBridge(BridgeConfig(workspace=tmp_path, audit_log=False)) as bridge:
        client = LocalCPUClient(bridge.url, bridge.config.token)

        assert client.read_file(".env.example") == "SECRET=changeme"
        assert client.read_file(".env.sample") == "SECRET=sample"
        client.write_file(".env.example", "SECRET=updated_example")
        assert client.read_file(".env.example") == "SECRET=updated_example"

        names = [e["name"] for e in client.list_dir(".")]
        assert ".env.example" in names
        assert ".env.sample" in names
        assert ".env" not in names
        assert ".env.local" not in names


# ---------------------------------------------------------------------------
# read_only=True enforcement
# ---------------------------------------------------------------------------


def test_read_only_blocks_write_with_403_and_allows_list_and_read(tmp_path: Path) -> None:
    (tmp_path / "readme.txt").write_text("hello", encoding="utf-8")
    with LocalCPUBridge(BridgeConfig(workspace=tmp_path, read_only=True, audit_log=False)) as bridge:
        client = LocalCPUClient(bridge.url, bridge.config.token)
        assert client.health()["read_only"] is True

        entries = client.list_dir(".")
        assert len(entries) == 1
        assert entries[0]["name"] == "readme.txt"
        assert client.read_file("readme.txt") == "hello"

        with pytest.raises(LocalCPUError) as exc_info:
            client.write_file("new.txt", "blocked")
        assert exc_info.value.status == 403
        assert not (tmp_path / "new.txt").exists()


# ---------------------------------------------------------------------------
# Shell execution policy (allow_shell=False vs allow_shell=True)
# ---------------------------------------------------------------------------


def test_allow_shell_false_blocks_run_cmd_with_403(tmp_path: Path) -> None:
    with LocalCPUBridge(BridgeConfig(workspace=tmp_path, audit_log=False)) as bridge:
        assert bridge.config.allow_shell is False
        client = LocalCPUClient(bridge.url, bridge.config.token)
        with pytest.raises(LocalCPUError) as exc_info:
            client.run_cmd([sys.executable, "-c", "print('should not run')"])
        assert exc_info.value.status == 403


def test_allow_shell_true_executes_argv_in_workspace_with_shell_false(tmp_path: Path) -> None:
    sub = tmp_path / "pkg"
    sub.mkdir()
    with LocalCPUBridge(BridgeConfig(workspace=tmp_path, allow_shell=True, audit_log=False)) as bridge:
        client = LocalCPUClient(bridge.url, bridge.config.token)
        # Verify cwd inside workspace and shell metacharacters are passed literally (shell=False)
        res = client.run_cmd(
            [
                sys.executable,
                "-c",
                "import os, sys; print(os.getcwd()); print(sys.argv[1]); sys.stderr.write('warn\\n')",
                "a; echo INJECTED && whoami",
            ],
            cwd="pkg",
        )
        assert res["returncode"] == 0
        lines = res["stdout"].splitlines()
        assert Path(lines[0]).resolve() == sub.resolve()
        assert lines[1] == "a; echo INJECTED && whoami"
        assert res["stderr"] == "warn\n"
        assert res["truncated"] is False
        assert isinstance(res["duration_s"], float)

        # Non-zero exit code still returns 200 with returncode
        fail = client.run_cmd([sys.executable, "-c", "import sys; sys.exit(7)"])
        assert fail["returncode"] == 7


def test_allow_shell_scrubs_sensitive_env_vars(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for key in SCRUBBED_ENV_KEYS:
        monkeypatch.setenv(key, f"secret-{key}")
    monkeypatch.setenv("COLAB_PORTAL_KEEP_VAR", "visible")

    with LocalCPUBridge(BridgeConfig(workspace=tmp_path, allow_shell=True, audit_log=False)) as bridge:
        client = LocalCPUClient(bridge.url, bridge.config.token)
        res = client.run_cmd(
            [sys.executable, "-c", "import json, os; print(json.dumps(dict(os.environ)))"]
        )
        assert res["returncode"] == 0
        child_env = json.loads(res["stdout"])
        for key in SCRUBBED_ENV_KEYS:
            assert key not in child_env, f"{key} was not scrubbed"
        assert child_env.get("COLAB_PORTAL_KEEP_VAR") == "visible"


def test_allow_shell_enforces_timeout_returning_408(tmp_path: Path) -> None:
    with LocalCPUBridge(BridgeConfig(workspace=tmp_path, allow_shell=True, audit_log=False)) as bridge:
        client = LocalCPUClient(bridge.url, bridge.config.token)
        with pytest.raises(LocalCPUError) as exc_info:
            client.run_cmd([sys.executable, "-c", "import time; time.sleep(2.0)"], timeout_s=0.1)
        assert exc_info.value.status == 408


def test_allow_shell_blocks_string_argv_invalid_timeout_and_cwd_escape(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / ".ssh").mkdir()

    with LocalCPUBridge(BridgeConfig(workspace=ws, allow_shell=True, audit_log=False)) as bridge:
        headers = {"Authorization": f"Bearer {bridge.config.token}"}

        # String argv instead of list -> 400
        st, _ = _raw_post(f"{bridge.url}/v1/exec/run", {"argv": "echo hi"}, headers=headers)
        assert st == 400

        # Empty argv -> 400
        st, _ = _raw_post(f"{bridge.url}/v1/exec/run", {"argv": []}, headers=headers)
        assert st == 400

        # NUL byte in argv -> 400
        st, _ = _raw_post(f"{bridge.url}/v1/exec/run", {"argv": ["echo", "a\x00b"]}, headers=headers)
        assert st == 400

        client = LocalCPUClient(bridge.url, bridge.config.token)

        # Invalid timeout_s -> 400 (including NaN and infinities)
        for bad_timeout in [0, -1, 9999, float("nan"), float("inf"), float("-inf"), "nan", "inf", "-inf"]:
            st_t, _ = _raw_post(
                f"{bridge.url}/v1/exec/run",
                {"argv": [sys.executable, "-c", "print(1)"], "timeout_s": bad_timeout},
                headers=headers,
            )
            assert st_t == 400, f"timeout_s={bad_timeout!r} should return 400"

        # cwd escape -> 403
        for bad_cwd in ["../outside", "/tmp", ".ssh", "a\x00b"]:
            with pytest.raises(LocalCPUError) as exc_c:
                client.run_cmd([sys.executable, "-c", "print(1)"], cwd=bad_cwd)
            assert exc_c.value.status == 403


# ---------------------------------------------------------------------------
# Size limits (413)
# ---------------------------------------------------------------------------


def test_oversized_write_read_and_body_return_413(tmp_path: Path) -> None:
    (tmp_path / "big.txt").write_bytes(b"a" * 65)
    cfg = BridgeConfig(workspace=tmp_path, max_file_bytes=64, max_body_bytes=256, audit_log=False)

    with LocalCPUBridge(cfg) as bridge:
        client = LocalCPUClient(bridge.url, bridge.config.token)

        # Oversized write (> max_file_bytes, <= max_body_bytes)
        with pytest.raises(LocalCPUError) as exc_w:
            client.write_file("small_body_big_file.txt", "b" * 65)
        assert exc_w.value.status == 413

        # Oversized read (> max_file_bytes)
        with pytest.raises(LocalCPUError) as exc_r:
            client.read_file("big.txt")
        assert exc_r.value.status == 413

        # Oversized request body (> max_body_bytes)
        with pytest.raises(LocalCPUError) as exc_b:
            client.write_file("too_big_body.txt", "c" * 300)
        assert exc_b.value.status == 413
