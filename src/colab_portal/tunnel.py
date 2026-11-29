"""Bidirectional OpenSSH tunnel over ``colab ssh --proxy-mode``."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

_SESSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


def validate_session_name(name: str) -> str:
    if not _SESSION_RE.match(name):
        raise ValueError(f"Invalid Colab session name: {name!r}")
    return name


def validate_port(port: int) -> int:
    if not (1 <= int(port) <= 65535):
        raise ValueError(f"Port must be between 1 and 65535, got {port}")
    return int(port)


def find_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def is_port_open(port: int, host: str = "127.0.0.1", timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except OSError:
        return False


@dataclass(frozen=True)
class TunnelSpec:
    session: str
    priv_key: Path
    pub_key: Path
    local_port: int | None = None
    remote_port: int | None = None
    local_exec_port: int | None = None
    remote_exec_port: int | None = None
    colab_bin: str = "colab"
    server_alive_interval: int = 15
    server_alive_count_max: int = 3


def build_proxy_command(session: str, pub_key: Path, colab_bin: str = "colab") -> str:
    validate_session_name(session)
    return shlex.join([colab_bin, "ssh", "--proxy-mode", "-s", session, "-i", str(pub_key)])


def build_ssh_argv(
    spec: TunnelSpec,
    *,
    background_only: bool = True,
    remote_cmd: str | None = None,
    control_path: Path | None = None,
    control_master: bool = False,
) -> list[str]:
    """Build a non-interactive, loopback-only OpenSSH invocation."""
    validate_session_name(spec.session)
    if control_path is not None and not control_master:
        argv = [
            "ssh",
            "-S",
            str(control_path),
            "-o",
            "ControlMaster=no",
            "-o",
            "BatchMode=yes",
            "-o",
            "LogLevel=ERROR",
            "-T",
            "root@colab-runtime",
        ]
        if remote_cmd is not None:
            argv.append(remote_cmd)
        return argv

    proxy_cmd = build_proxy_command(spec.session, spec.pub_key, spec.colab_bin)
    argv = [
        "ssh",
        "-i",
        str(spec.priv_key),
        "-o",
        "IdentitiesOnly=yes",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        f"UserKnownHostsFile={os.devnull}",
        "-o",
        "LogLevel=ERROR",
        "-o",
        "ExitOnForwardFailure=yes",
        "-o",
        f"ServerAliveInterval={int(spec.server_alive_interval)}",
        "-o",
        f"ServerAliveCountMax={int(spec.server_alive_count_max)}",
        "-o",
        f"ProxyCommand={proxy_cmd}",
    ]
    if control_path is not None and control_master:
        argv.extend(["-M", "-S", str(control_path)])
    if spec.local_port is not None and spec.remote_port is not None:
        lp = validate_port(spec.local_port)
        rp = validate_port(spec.remote_port)
        argv.extend(["-L", f"127.0.0.1:{lp}:127.0.0.1:{rp}"])
    if spec.local_exec_port is not None and spec.remote_exec_port is not None:
        lep = validate_port(spec.local_exec_port)
        rep = validate_port(spec.remote_exec_port)
        argv.extend(["-R", f"127.0.0.1:{rep}:127.0.0.1:{lep}"])
    if background_only and remote_cmd is None:
        argv.append("-N")
    else:
        argv.append("-T")
    argv.append("root@colab-runtime")
    if remote_cmd is not None:
        argv.append(remote_cmd)
    return argv


def list_colab_sessions(colab_bin: str = "colab") -> list[str]:
    res = subprocess.run([colab_bin, "sessions"], capture_output=True, text=True, check=False)
    if res.returncode != 0:
        return []
    names: list[str] = []
    for line in res.stdout.splitlines():
        line = line.strip()
        if line.startswith("[") and "]" in line:
            names.append(line[1 : line.index("]")])
    return names


def ensure_colab_session(
    session: str,
    *,
    gpu: str | None = None,
    tpu: str | None = None,
    high_mem: bool = False,
    colab_bin: str = "colab",
) -> bool:
    """Ensure *session* exists; returns True if newly created by this call."""
    validate_session_name(session)
    if session in list_colab_sessions(colab_bin=colab_bin):
        return False
    cmd = [colab_bin, "new", "-s", session]
    if gpu:
        cmd.extend(["--gpu", gpu])
    if tpu:
        cmd.extend(["--tpu", tpu])
    if high_mem:
        cmd.append("--high-mem")
    subprocess.run(cmd, check=True)
    return True


def stop_colab_session(session: str, colab_bin: str = "colab") -> None:
    validate_session_name(session)
    subprocess.run([colab_bin, "stop", "-s", session], check=False)


def wait_for_openai_health(port: int, *, host: str = "127.0.0.1", timeout_s: float = 300.0) -> list[str]:
    """Poll ``http://host:port/v1/models`` until ready and return model ids."""
    url = f"http://{host}:{validate_port(port)}/v1/models"
    deadline = time.monotonic() + timeout_s
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    payload = json.loads(resp.read().decode("utf-8"))
                    return [str(item["id"]) for item in payload.get("data", []) if "id" in item]
        except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
            last_err = exc
        time.sleep(1.0)
    raise TimeoutError(f"Timed out waiting for OpenAI server at {url} ({last_err})")


class PortalTunnel:
    """Manages an active multiplexed OpenSSH tunnel subprocess into a Colab VM."""

    def __init__(self, spec: TunnelSpec) -> None:
        self.spec = spec
        self._proc: subprocess.Popen[str] | None = None
        tag = hashlib.sha256(f"{spec.session}:{os.getpid()}:{time.monotonic_ns()}".encode("utf-8")).hexdigest()[:12]
        # Keep Unix socket path short (<104 bytes on macOS)
        self._control_path = Path(tempfile.gettempdir()) / f"cp_{tag}.sock"

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _control_ready(self) -> bool:
        if not self._control_path.exists():
            return False
        chk = subprocess.run(
            ["ssh", "-S", str(self._control_path), "-O", "check", "root@colab-runtime"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        return chk.returncode == 0

    def start(self, *, ready_timeout_s: float = 60.0) -> None:
        if self.alive:
            return
        if self._control_path.exists():
            self._control_path.unlink(missing_ok=True)
        argv = build_ssh_argv(
            self.spec,
            background_only=True,
            control_path=self._control_path,
            control_master=True,
        )
        # Drain stderr into a bounded tempfile so OpenSSH never blocks on a full 64KB pipe.
        self._err_fh = tempfile.TemporaryFile(mode="w+b")
        self._proc = subprocess.Popen(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=self._err_fh,
        )
        deadline = time.monotonic() + ready_timeout_s
        while time.monotonic() < deadline:
            rc = self._proc.poll()
            if rc is not None:
                self._err_fh.seek(0)
                err = self._err_fh.read().decode("utf-8", errors="replace").strip()
                self._err_fh.close()
                self._err_fh = None
                self._control_path.unlink(missing_ok=True)
                raise RuntimeError(f"Portal SSH tunnel exited early (rc={rc}): {err}")
            if self._control_ready():
                if self.spec.local_port is None or is_port_open(self.spec.local_port, "127.0.0.1", timeout=0.25):
                    return
            time.sleep(0.2)
        err_tail = ""
        if self._err_fh is not None:
            self._err_fh.seek(0)
            err_tail = self._err_fh.read().decode("utf-8", errors="replace").strip()
        self.stop()
        detail = f": {err_tail}" if err_tail else ""
        raise TimeoutError(f"Timed out waiting for SSH ControlMaster socket for {self.spec.session!r}{detail}")

    def start_and_verify_handshake(self, *, ready_timeout_s: float = 60.0) -> None:
        """Start the persistent ``-N`` ControlMaster tunnel and verify multiplexed command execution."""
        self.start(ready_timeout_s=ready_timeout_s)
        rc, out, err = self.run_remote("echo COLAB_PORTAL_READY", timeout_s=ready_timeout_s)
        if rc != 0 or "COLAB_PORTAL_READY" not in out:
            self.stop()
            raise RuntimeError(f"Failed SSH handshake with Colab session {self.spec.session!r}: {err.strip()}")
        if not self.alive:
            raise RuntimeError("Tunnel exited during startup")

    def run_remote(self, command: str, *, timeout_s: float = 60.0) -> tuple[int, str, str]:
        """Run a non-interactive command inside ``/content`` via the multiplexed ControlMaster socket."""
        full_cmd = f"cd /content 2>/dev/null || true; {command}"
        if self.alive and self._control_path.exists():
            argv = build_ssh_argv(
                self.spec,
                background_only=False,
                remote_cmd=full_cmd,
                control_path=self._control_path,
                control_master=False,
            )
        else:
            cmd_spec = TunnelSpec(
                session=self.spec.session,
                priv_key=self.spec.priv_key,
                pub_key=self.spec.pub_key,
                colab_bin=self.spec.colab_bin,
            )
            argv = build_ssh_argv(cmd_spec, background_only=False, remote_cmd=full_cmd)
        res = subprocess.run(
            argv,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        return res.returncode, res.stdout, res.stderr

    def upload_bytes(self, content: bytes, remote_path: str, *, mode: str = "0644") -> None:
        import base64

        b64 = base64.b64encode(content).decode("ascii")
        q_path = shlex.quote(remote_path)
        py = (
            "python3 -c 'import base64, os, pathlib, sys; "
            "p = pathlib.Path(sys.argv[1]); p.parent.mkdir(parents=True, exist_ok=True); "
            "m = int(sys.argv[3], 8); fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, m); "
            "os.write(fd, base64.b64decode(sys.argv[2])); os.close(fd); os.chmod(p, m)' "
            f"{q_path} {shlex.quote(b64)} {shlex.quote(mode)}"
        )
        rc, _, err = self.run_remote(py, timeout_s=30.0)
        if rc != 0:
            raise RuntimeError(f"Failed to upload to {remote_path}: {err.strip()}")

    def upload_directory(self, local_dir: Path, remote_dir: str, *, timeout_s: float = 900.0) -> None:
        """Stream a local model or adapter directory over the SSH tunnel via gzip-tar."""
        src = Path(local_dir).expanduser().resolve()
        if not src.is_dir():
            raise FileNotFoundError(f"Directory does not exist: {src}")
        q_dst = shlex.quote(remote_dir)
        remote_cmd = f"mkdir -p {q_dst} && tar -xzf - -C {q_dst}"
        if self.alive and self._control_path.exists():
            ssh_argv = build_ssh_argv(
                self.spec,
                background_only=False,
                remote_cmd=remote_cmd,
                control_path=self._control_path,
                control_master=False,
            )
        else:
            cmd_spec = TunnelSpec(
                session=self.spec.session,
                priv_key=self.spec.priv_key,
                pub_key=self.spec.pub_key,
                colab_bin=self.spec.colab_bin,
            )
            ssh_argv = build_ssh_argv(cmd_spec, background_only=False, remote_cmd=remote_cmd)

        tar_proc = subprocess.Popen(
            ["tar", "--exclude=__pycache__", "--exclude=.git", "-czf", "-", "-C", str(src), "."],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        ssh_proc = subprocess.Popen(
            ssh_argv,
            stdin=tar_proc.stdout,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert tar_proc.stdout is not None
        tar_proc.stdout.close()
        try:
            ssh_out, ssh_err = ssh_proc.communicate(timeout=timeout_s)
            tar_err = tar_proc.stderr.read() if tar_proc.stderr else b""
            tar_rc = tar_proc.wait(timeout=30)
        except Exception:
            for p in (ssh_proc, tar_proc):
                if p.poll() is None:
                    p.kill()
                    try:
                        p.wait(timeout=5)
                    except Exception:
                        pass
            raise
        finally:
            if tar_proc.stderr is not None:
                tar_proc.stderr.close()
        if tar_rc != 0 or ssh_proc.returncode != 0:
            raise RuntimeError(
                f"Failed to stream {src} -> {remote_dir} "
                f"(tar_rc={tar_rc}: {tar_err.decode('utf-8', 'replace').strip()}; "
                f"ssh_rc={ssh_proc.returncode}: {ssh_err.decode('utf-8', 'replace').strip()} {ssh_out.decode('utf-8', 'replace').strip()})"
            )

    def stop(self) -> None:
        if self._control_path.exists():
            subprocess.run(
                ["ssh", "-S", str(self._control_path), "-O", "exit", "root@colab-runtime"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=3,
                check=False,
            )
        if self._proc is not None:
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait(timeout=2)
            self._proc = None
        if getattr(self, "_err_fh", None) is not None:
            try:
                self._err_fh.close()
            except OSError:
                pass
            self._err_fh = None
        self._control_path.unlink(missing_ok=True)

    def __enter__(self) -> "PortalTunnel":
        self.start_and_verify_handshake()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()
