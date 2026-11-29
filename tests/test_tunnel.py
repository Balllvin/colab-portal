"""Unit tests for colab_portal.tunnel and colab_portal.keys."""

from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path

import pytest

from colab_portal import keys, tunnel
from colab_portal.tunnel import (
    PortalTunnel,
    TunnelSpec,
    build_proxy_command,
    build_ssh_argv,
    ensure_colab_session,
    list_colab_sessions,
    validate_port,
    validate_session_name,
)


# ---------------------------------------------------------------------------
# Boundary tests: validate_session_name & validate_port
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "valid_name",
    ["a", "colab-portal", "A1_b.c-2", "0", "x" * 64],
)
def test_validate_session_name_accepts_valid(valid_name: str) -> None:
    assert validate_session_name(valid_name) == valid_name


@pytest.mark.parametrize(
    "invalid_name",
    ["", "-leading-dash", ".leading-dot", "_leading-under", "has space", "bad;cmd", "a/b", "x" * 65],
)
def test_validate_session_name_rejects_invalid(invalid_name: str) -> None:
    with pytest.raises(ValueError, match="Invalid Colab session name"):
        validate_session_name(invalid_name)


@pytest.mark.parametrize("valid_port", [1, 22, 8000, 65535])
def test_validate_port_accepts_bounds(valid_port: int) -> None:
    assert validate_port(valid_port) == valid_port


@pytest.mark.parametrize("invalid_port", [0, -1, 65536, 100000])
def test_validate_port_rejects_out_of_range(invalid_port: int) -> None:
    with pytest.raises(ValueError, match="between 1 and 65535"):
        validate_port(invalid_port)


# ---------------------------------------------------------------------------
# ProxyCommand & SSH argv security flags
# ---------------------------------------------------------------------------


def test_build_proxy_command_quotes_args_and_validates_session(tmp_path: Path) -> None:
    pub = tmp_path / "dir with space" / "id_ed25519.pub"
    cmd = build_proxy_command("my-portal", pub, colab_bin="/opt/bin/colab")
    parts = shlex.split(cmd)
    assert parts == ["/opt/bin/colab", "ssh", "--proxy-mode", "-s", "my-portal", "-i", str(pub)]

    with pytest.raises(ValueError):
        build_proxy_command("bad;session", pub)


def test_build_ssh_argv_enforces_hardened_loopback_flags(tmp_path: Path) -> None:
    priv = tmp_path / "id_ed25519"
    pub = tmp_path / "id_ed25519.pub"
    spec = TunnelSpec(
        session="gpu-box",
        priv_key=priv,
        pub_key=pub,
        local_port=8000,
        remote_port=8001,
        local_exec_port=18080,
        remote_exec_port=18081,
    )
    argv = build_ssh_argv(spec, background_only=True)

    assert argv[0] == "ssh"
    assert argv[1:3] == ["-i", str(priv)]
    assert "IdentitiesOnly=yes" in argv
    assert "BatchMode=yes" in argv
    assert "ExitOnForwardFailure=yes" in argv
    assert "StrictHostKeyChecking=no" in argv
    assert f"UserKnownHostsFile={os.devnull}" in argv

    proxy_opts = [a for a in argv if a.startswith("ProxyCommand=")]
    assert len(proxy_opts) == 1
    expected_proxy = build_proxy_command("gpu-box", pub, "colab")
    assert proxy_opts[0] == f"ProxyCommand={expected_proxy}"

    l_idx = argv.index("-L")
    assert argv[l_idx + 1] == "127.0.0.1:8000:127.0.0.1:8001"
    r_idx = argv.index("-R")
    assert argv[r_idx + 1] == "127.0.0.1:18081:127.0.0.1:18080"

    assert "-N" in argv
    assert "-T" not in argv
    assert argv[-1] == "root@colab-runtime"


def test_build_ssh_argv_remote_command_uses_dash_t_and_omits_unspecified_forwards(tmp_path: Path) -> None:
    spec = TunnelSpec(
        session="gpu-box",
        priv_key=tmp_path / "id_ed25519",
        pub_key=tmp_path / "id_ed25519.pub",
    )
    argv = build_ssh_argv(spec, background_only=False, remote_cmd="echo ok")
    assert "-T" in argv
    assert "-N" not in argv
    assert "-L" not in argv
    assert "-R" not in argv
    assert argv[-2:] == ["root@colab-runtime", "echo ok"]


def test_build_ssh_argv_rejects_invalid_ports(tmp_path: Path) -> None:
    spec = TunnelSpec(
        session="gpu-box",
        priv_key=tmp_path / "id_ed25519",
        pub_key=tmp_path / "id_ed25519.pub",
        local_port=70000,
        remote_port=8000,
    )
    with pytest.raises(ValueError):
        build_ssh_argv(spec)


def test_build_ssh_argv_control_master_true_emits_master_flags_and_proxy(tmp_path: Path) -> None:
    sock = tmp_path / "cp_test.sock"
    spec = TunnelSpec(
        session="gpu-box",
        priv_key=tmp_path / "id_ed25519",
        pub_key=tmp_path / "id_ed25519.pub",
        local_port=8000,
        remote_port=8000,
        local_exec_port=18080,
        remote_exec_port=18081,
    )
    argv = build_ssh_argv(spec, background_only=True, control_path=sock, control_master=True)

    m_idx = argv.index("-M")
    assert argv[m_idx + 1 : m_idx + 3] == ["-S", str(sock)]
    assert any(a.startswith("ProxyCommand=") for a in argv)
    assert "ControlMaster=no" not in argv
    assert "-L" in argv
    assert "-R" in argv
    assert "-N" in argv
    assert argv[-1] == "root@colab-runtime"


def test_build_ssh_argv_control_master_false_reuses_socket_without_proxy(tmp_path: Path) -> None:
    sock = tmp_path / "cp_test.sock"
    spec = TunnelSpec(
        session="gpu-box",
        priv_key=tmp_path / "id_ed25519",
        pub_key=tmp_path / "id_ed25519.pub",
        local_port=8000,
        remote_port=8000,
        local_exec_port=18080,
        remote_exec_port=18081,
    )
    argv = build_ssh_argv(
        spec,
        background_only=False,
        remote_cmd="echo hello",
        control_path=sock,
        control_master=False,
    )

    assert argv == [
        "ssh",
        "-S",
        str(sock),
        "-o",
        "ControlMaster=no",
        "-o",
        "BatchMode=yes",
        "-o",
        "LogLevel=ERROR",
        "-T",
        "root@colab-runtime",
        "echo hello",
    ]
    assert "-M" not in argv
    assert not any(a.startswith("ProxyCommand=") for a in argv)

    argv_no_cmd = build_ssh_argv(spec, control_path=sock, control_master=False)
    assert argv_no_cmd[-1] == "root@colab-runtime"


def test_portal_tunnel_run_remote_multiplexes_when_alive_and_falls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = TunnelSpec(
        session="gpu-box",
        priv_key=tmp_path / "id_ed25519",
        pub_key=tmp_path / "id_ed25519.pub",
    )
    pt = PortalTunnel(spec)
    pt._control_path = tmp_path / "cp_mock.sock"

    recorded: list[list[str]] = []

    def fake_run(cmd: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        recorded.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

    monkeypatch.setattr(tunnel.subprocess, "run", fake_run)

    class _AliveProc:
        def poll(self) -> None:
            return None

    pt._proc = _AliveProc()  # type: ignore[assignment]
    pt._control_path.touch()

    rc, out, _ = pt.run_remote("echo hi")
    assert rc == 0
    assert out == "ok\n"
    mux_argv = recorded[-1]
    assert "-S" in mux_argv
    assert str(pt._control_path) in mux_argv
    assert "ControlMaster=no" in mux_argv
    assert not any(a.startswith("ProxyCommand=") for a in mux_argv)

    # When tunnel is not alive, falls back to ProxyCommand
    pt._proc = None
    pt.run_remote("echo fallback")
    fb_argv = recorded[-1]
    assert any(a.startswith("ProxyCommand=") for a in fb_argv)
    assert "-S" not in fb_argv


def test_portal_tunnel_upload_directory_missing_dir_raises(tmp_path: Path) -> None:
    spec = TunnelSpec(
        session="gpu-box",
        priv_key=tmp_path / "id_ed25519",
        pub_key=tmp_path / "id_ed25519.pub",
    )
    pt = PortalTunnel(spec)
    with pytest.raises(FileNotFoundError, match="Directory does not exist"):
        pt.upload_directory(tmp_path / "does_not_exist", "/content/.colab_portal_models/Missing")


def test_portal_tunnel_upload_directory_streams_tar_over_ssh_and_checks_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    local_dir = tmp_path / "MyModel"
    local_dir.mkdir()
    (local_dir / "config.json").write_text("{}", encoding="utf-8")

    spec = TunnelSpec(
        session="gpu-box",
        priv_key=tmp_path / "id_ed25519",
        pub_key=tmp_path / "id_ed25519.pub",
    )
    pt = PortalTunnel(spec)
    pt._control_path = tmp_path / "cp_upload.sock"
    pt._control_path.touch()

    class _AliveProc:
        def poll(self) -> None:
            return None

    pt._proc = _AliveProc()  # type: ignore[assignment]

    def _run_upload(tar_rc: int, ssh_rc: int) -> list[tuple[list[str], dict[str, object]]]:
        popen_calls: list[tuple[list[str], dict[str, object]]] = []

        class _FakeStream:
            def __init__(self, data: bytes = b"") -> None:
                self._data = data
                self.closed = False

            def close(self) -> None:
                self.closed = True

            def read(self) -> bytes:
                return self._data

        class _FakeTarProc:
            def __init__(self) -> None:
                self.stdout = _FakeStream()
                self.stderr = _FakeStream(b"tar err" if tar_rc else b"")

            def wait(self, timeout: float | None = None) -> int:
                return tar_rc

        class _FakeSshProc:
            def __init__(self) -> None:
                self.returncode = ssh_rc

            def communicate(self, timeout: float | None = None) -> tuple[bytes, bytes]:
                return (b"", b"ssh err" if ssh_rc else b"")

        def fake_popen(cmd: list[str], **kw: object) -> object:
            popen_calls.append((cmd, kw))
            if cmd[0] == "tar":
                return _FakeTarProc()
            return _FakeSshProc()

        monkeypatch.setattr(tunnel.subprocess, "Popen", fake_popen)
        pt.upload_directory(local_dir, "/content/.colab_portal_models/MyModel")
        return popen_calls

    calls = _run_upload(tar_rc=0, ssh_rc=0)
    assert len(calls) == 2
    tar_cmd, _ = calls[0]
    ssh_cmd, ssh_kw = calls[1]
    assert tar_cmd == [
        "tar",
        "--exclude=__pycache__",
        "--exclude=.git",
        "-czf",
        "-",
        "-C",
        str(local_dir.resolve()),
        ".",
    ]
    assert ssh_cmd[0] == "ssh"
    assert "-S" in ssh_cmd
    assert str(pt._control_path) in ssh_cmd
    assert "ControlMaster=no" in ssh_cmd
    assert not any(a.startswith("ProxyCommand=") for a in ssh_cmd)
    assert "mkdir -p /content/.colab_portal_models/MyModel && tar -xzf - -C /content/.colab_portal_models/MyModel" in ssh_cmd[-1]
    assert ssh_kw["stdin"] is not None

    with pytest.raises(RuntimeError, match="ssh_rc=2"):
        _run_upload(tar_rc=0, ssh_rc=2)

    with pytest.raises(RuntimeError, match="tar_rc=1"):
        _run_upload(tar_rc=1, ssh_rc=0)


# ---------------------------------------------------------------------------
# ensure_portal_key: 0700 dir, 0600 passphrase-free Ed25519 key
# ---------------------------------------------------------------------------


def test_ensure_portal_key_creates_0700_dir_and_0600_ed25519_keypair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    portal_dir = tmp_path / ".config" / "colab-portal"
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(keys, "DEFAULT_PORTAL_DIR", portal_dir)

    priv, pub = keys.ensure_portal_key()
    assert priv == portal_dir / "id_ed25519"
    assert pub == portal_dir / "id_ed25519.pub"
    assert portal_dir.is_dir()
    assert priv.is_file()
    assert pub.is_file()

    assert (os.stat(portal_dir).st_mode & 0o777) == 0o700
    assert (os.stat(priv).st_mode & 0o777) == 0o600
    assert (os.stat(pub).st_mode & 0o777) == 0o644

    pub_text = pub.read_text(encoding="utf-8")
    assert pub_text.startswith("ssh-ed25519 ")

    # Passphrase-free verification via ssh-keygen -y -P ""
    check_pub = subprocess.run(
        ["ssh-keygen", "-y", "-P", "", "-f", str(priv)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert check_pub.stdout.strip().split()[:2] == pub_text.strip().split()[:2]

    # Idempotent reuse on second call
    first_priv_bytes = priv.read_bytes()
    priv2, pub2 = keys.ensure_portal_key()
    assert (priv2, pub2) == (priv, pub)
    assert priv.read_bytes() == first_priv_bytes


def test_ensure_portal_key_custom_identity_reconstructs_pub_and_fixes_perms(tmp_path: Path) -> None:
    custom_priv = tmp_path / "custom_id"
    subprocess.run(
        ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(custom_priv)],
        check=True,
    )
    custom_pub = tmp_path / "custom_id.pub"
    custom_pub.unlink()

    priv, pub = keys.ensure_portal_key(custom_priv)
    assert priv == custom_priv
    assert pub == custom_pub
    assert (os.stat(priv).st_mode & 0o777) == 0o600
    assert pub.is_file()
    assert (os.stat(pub).st_mode & 0o777) == 0o644

    os.chmod(custom_priv, 0o644)
    priv_fixed, pub_fixed = keys.ensure_portal_key(custom_priv)
    assert (priv_fixed, pub_fixed) == (custom_priv, custom_pub)
    assert (os.stat(priv_fixed).st_mode & 0o777) == 0o600

    # Also accepts passing .pub path directly
    priv_from_pub, pub_from_pub = keys.ensure_portal_key(custom_pub)
    assert (priv_from_pub, pub_from_pub) == (custom_priv, custom_pub)

    with pytest.raises(FileNotFoundError):
        keys.ensure_portal_key(tmp_path / "missing_key")


# ---------------------------------------------------------------------------
# Session listing / creation helpers (mocked subprocess, zero network)
# ---------------------------------------------------------------------------


def test_session_helpers_with_mocked_subprocess(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        if cmd[1] == "sessions":
            return subprocess.CompletedProcess(cmd, 0, stdout="[existing-1] T4\n[other] CPU\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(tunnel.subprocess, "run", fake_run)

    assert list_colab_sessions() == ["existing-1", "other"]
    assert ensure_colab_session("existing-1") is False
    assert ensure_colab_session("brand-new", gpu="L4", high_mem=True) is True
    assert calls[-1] == ["colab", "new", "-s", "brand-new", "--gpu", "L4", "--high-mem"]
