"""Workspace-sandboxed local CPU execution bridge exposed via reverse SSH tunnel."""

from __future__ import annotations

import hmac
import json
import math
import os
import secrets
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

SENSITIVE_COMPONENTS = frozenset({".ssh", ".aws", ".kube", ".gnupg"})
SENSITIVE_FILES = frozenset({".netrc", ".npmrc", ".pypirc", "credentials", "credentials.json"})
SENSITIVE_PREFIXES = ("id_ed25519", "id_rsa", "id_ecdsa")
SENSITIVE_GIT_SUBPATHS = frozenset({".git/config", ".git/credentials", ".git/hooks"})
SCRUBBED_ENV_KEYS = (
    "COLAB_PORTAL_EXEC_TOKEN",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "GITHUB_TOKEN",
    "GH_TOKEN",
    "HF_TOKEN",
    "HUGGINGFACE_HUB_TOKEN",
    "OPENAI_API_KEY",
    "OPENROUTER_API_KEY",
    "ANTHROPIC_API_KEY",
    "GOOGLE_API_KEY",
)


class SandboxViolation(PermissionError):
    """Raised when a request targets a path or operation outside the workspace policy."""


@dataclass(frozen=True)
class BridgeConfig:
    workspace: Path
    port: int = 0
    host: str = "127.0.0.1"
    token: str = ""
    read_only: bool = False
    allow_shell: bool = False
    max_file_bytes: int = 4 * 1024 * 1024
    max_body_bytes: int = 8 * 1024 * 1024
    max_output_bytes: int = 1024 * 1024
    default_timeout_s: float = 60.0
    max_timeout_s: float = 600.0
    audit_log: bool = True

    def resolved(self) -> "BridgeConfig":
        tok = self.token.strip() or secrets.token_urlsafe(32)
        return BridgeConfig(
            workspace=self.workspace.resolve(),
            port=self.port,
            host="127.0.0.1" if self.host == "127.0.0.1" else _reject_non_loopback(self.host),
            token=tok,
            read_only=self.read_only,
            allow_shell=self.allow_shell,
            max_file_bytes=self.max_file_bytes,
            max_body_bytes=self.max_body_bytes,
            max_output_bytes=self.max_output_bytes,
            default_timeout_s=self.default_timeout_s,
            max_timeout_s=self.max_timeout_s,
            audit_log=self.audit_log,
        )


def _reject_non_loopback(host: str) -> str:
    if host not in ("127.0.0.1", "localhost"):
        raise ValueError(f"LocalCPUBridge must bind strictly to loopback, got {host!r}")
    return "127.0.0.1"


def _check_sensitive(rel: Path) -> None:
    parts = [p.casefold() for p in rel.parts]
    if any(p in SENSITIVE_COMPONENTS for p in parts):
        raise SandboxViolation("Access to sensitive credential directory is blocked")
    if parts:
        name = parts[-1]
        if name in SENSITIVE_FILES or any(name.startswith(pref) for pref in SENSITIVE_PREFIXES):
            raise SandboxViolation("Access to sensitive credential file is blocked")
        if name == ".env" or (name.startswith(".env.") and name not in (".env.example", ".env.sample")):
            raise SandboxViolation("Access to .env secret file is blocked")
    rel_posix = rel.as_posix().casefold()
    if any(rel_posix == gp or rel_posix.startswith(gp + "/") for gp in SENSITIVE_GIT_SUBPATHS):
        raise SandboxViolation("Access to sensitive git config/credentials/hooks is blocked")


def resolve_in_workspace(workspace_root: Path, raw_path: str, *, allow_root: bool = False) -> tuple[Path, str]:
    """Canonicalize *raw_path* inside *workspace_root*, failing closed on escapes."""
    if not isinstance(raw_path, str) or "\x00" in raw_path:
        raise SandboxViolation("Invalid path")
    clean = raw_path.strip()
    if clean in ("", "."):
        if not allow_root:
            raise SandboxViolation("Directory root cannot be targeted for file read/write")
        return workspace_root, "."
    candidate = Path(clean)
    if candidate.is_absolute():
        raise SandboxViolation("Absolute paths are disallowed; pass a path relative to workspace")
    resolved = (workspace_root / candidate).resolve()
    try:
        rel = resolved.relative_to(workspace_root)
    except ValueError as exc:
        raise SandboxViolation("Path escapes workspace boundary") from exc
    _check_sensitive(rel)
    return resolved, rel.as_posix()


def _scrubbed_env() -> dict[str, str]:
    env = dict(os.environ)
    for k in SCRUBBED_ENV_KEYS:
        env.pop(k, None)
    return env


def _clip_text(raw: bytes, limit: int) -> tuple[str, bool]:
    if len(raw) <= limit:
        return raw.decode("utf-8", errors="replace"), False
    return raw[:limit].decode("utf-8", errors="replace"), True


class _BridgeHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class LocalCPUBridge:
    """Loopback HTTP server exposing sandboxed workspace file + command operations."""

    def __init__(self, config: BridgeConfig) -> None:
        self.config = config.resolved()
        if not self.config.workspace.is_dir():
            raise FileNotFoundError(f"Workspace directory does not exist: {self.config.workspace}")
        self._server: _BridgeHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        if self._server is None:
            raise RuntimeError("LocalCPUBridge is not running")
        return int(self._server.server_address[1])

    @property
    def url(self) -> str:
        return f"http://{self.config.host}:{self.port}"

    def _audit(self, action: str, target: str, status: int) -> None:
        if self.config.audit_log:
            rec = {"ts": round(time.time(), 3), "action": action, "target": target, "status": status}
            print(f"[colab-portal:bridge] {json.dumps(rec)}", file=sys.stderr, flush=True)

    def _handle_list(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        rel_arg = payload.get("path", ".")
        target, rel_posix = resolve_in_workspace(self.config.workspace, rel_arg, allow_root=True)
        if not target.is_dir():
            return HTTPStatus.NOT_FOUND, {"error": f"Not a directory: {rel_posix}"}
        entries = []
        for child in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name)):
            try:
                child_rel = child.resolve().relative_to(self.config.workspace)
                _check_sensitive(child_rel)
            except (SandboxViolation, ValueError):
                continue
            entries.append(
                {
                    "name": child.name,
                    "path": child_rel.as_posix(),
                    "type": "dir" if child.is_dir() else "file",
                    "size": child.stat().st_size if child.is_file() else None,
                }
            )
            if len(entries) >= 500:
                break
        self._audit("fs.list", rel_posix, 200)
        return HTTPStatus.OK, {"path": rel_posix, "entries": entries}

    def _handle_read(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        target, rel_posix = resolve_in_workspace(self.config.workspace, payload.get("path", ""))
        if not target.is_file():
            return HTTPStatus.NOT_FOUND, {"error": f"File not found: {rel_posix}"}
        size = target.stat().st_size
        if size > self.config.max_file_bytes:
            return HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": f"File exceeds {self.config.max_file_bytes} bytes"}
        content = target.read_text(encoding="utf-8", errors="replace")
        self._audit("fs.read", rel_posix, 200)
        return HTTPStatus.OK, {"path": rel_posix, "size": size, "content": content}

    def _handle_write(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if self.config.read_only:
            self._audit("fs.write", str(payload.get("path", "")), 403)
            return HTTPStatus.FORBIDDEN, {"error": "Bridge is running in read-only mode"}
        content = payload.get("content")
        if not isinstance(content, str):
            return HTTPStatus.BAD_REQUEST, {"error": "'content' must be a UTF-8 string"}
        raw = content.encode("utf-8")
        if len(raw) > self.config.max_file_bytes:
            return HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": f"Content exceeds {self.config.max_file_bytes} bytes"}
        target, rel_posix = resolve_in_workspace(self.config.workspace, payload.get("path", ""))
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            target.parent.resolve().relative_to(self.config.workspace)
        except ValueError as exc:
            raise SandboxViolation("Parent path escapes workspace boundary") from exc
        tmp = target.with_name(f".{target.name}.{secrets.token_hex(6)}.tmp")
        try:
            tmp.write_bytes(raw)
            os.replace(tmp, target)
        except OSError as exc:
            tmp.unlink(missing_ok=True)
            if isinstance(exc, IsADirectoryError):
                raise SandboxViolation("Cannot overwrite directory with file") from exc
            raise
        self._audit("fs.write", rel_posix, 200)
        return HTTPStatus.OK, {"path": rel_posix, "bytes": len(raw)}

    def _handle_exec(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if not self.config.allow_shell:
            self._audit("exec.run", "disabled", 403)
            return HTTPStatus.FORBIDDEN, {
                "error": "Local command execution is disabled; start colab-portal with --allow-shell to enable."
            }
        argv = payload.get("argv")
        if not isinstance(argv, list) or not argv or not all(isinstance(x, str) and "\x00" not in x for x in argv):
            return HTTPStatus.BAD_REQUEST, {"error": "'argv' must be a non-empty list of strings"}
        cwd_raw = payload.get("cwd", ".")
        cwd_path, cwd_rel = resolve_in_workspace(self.config.workspace, cwd_raw, allow_root=True)
        if not cwd_path.is_dir():
            return HTTPStatus.NOT_FOUND, {"error": f"Working directory not found: {cwd_rel}"}
        timeout_raw = payload.get("timeout_s", self.config.default_timeout_s)
        try:
            timeout_s = float(timeout_raw)
        except (TypeError, ValueError):
            return HTTPStatus.BAD_REQUEST, {"error": "Invalid 'timeout_s'"}
        if not math.isfinite(timeout_s) or timeout_s <= 0 or timeout_s > self.config.max_timeout_s:
            return HTTPStatus.BAD_REQUEST, {"error": f"'timeout_s' must be in (0, {self.config.max_timeout_s}]"}

        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                argv,
                cwd=str(cwd_path),
                shell=False,
                capture_output=True,
                timeout=timeout_s,
                env=_scrubbed_env(),
                check=False,
            )
            dt = round(time.monotonic() - t0, 3)
            out_txt, out_trunc = _clip_text(proc.stdout, self.config.max_output_bytes)
            err_txt, err_trunc = _clip_text(proc.stderr, self.config.max_output_bytes)
            self._audit("exec.run", f"{argv[0]}@{cwd_rel}", 200)
            return HTTPStatus.OK, {
                "returncode": proc.returncode,
                "stdout": out_txt,
                "stderr": err_txt,
                "truncated": out_trunc or err_trunc,
                "duration_s": dt,
            }
        except FileNotFoundError:
            self._audit("exec.run", f"{argv[0]}@{cwd_rel}", 400)
            return HTTPStatus.BAD_REQUEST, {"error": f"Executable not found: {argv[0]}"}
        except subprocess.TimeoutExpired as exc:
            out_txt, _ = _clip_text(exc.stdout or b"", self.config.max_output_bytes)
            err_txt, _ = _clip_text(exc.stderr or b"", self.config.max_output_bytes)
            self._audit("exec.run", f"{argv[0]}@{cwd_rel}:timeout", 408)
            return HTTPStatus.REQUEST_TIMEOUT, {
                "error": f"Command timed out after {timeout_s}s",
                "stdout": out_txt,
                "stderr": err_txt,
                "timed_out": True,
            }

    def start(self) -> int:
        bridge = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:
                return

            def _send_json(self, status: int, body: dict[str, Any]) -> None:
                raw = json.dumps(body).encode("utf-8")
                self.send_response(int(status))
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(raw)

            def _authorized(self) -> bool:
                hdr = self.headers.get("Authorization", "")
                if not hdr.startswith("Bearer "):
                    return False
                supplied = hdr[len("Bearer ") :].strip()
                return hmac.compare_digest(supplied.encode("utf-8"), bridge.config.token.encode("utf-8"))

            def do_GET(self) -> None:
                if self.path == "/health":
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "ok": True,
                            "read_only": bridge.config.read_only,
                            "allow_shell": bridge.config.allow_shell,
                        },
                    )
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

            def do_POST(self) -> None:
                if not self._authorized():
                    bridge._audit("auth.denied", self.path, 401)
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Unauthorized"})
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length"})
                    return
                if length < 0 or length > bridge.config.max_body_bytes:
                    self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "Request body too large"})
                    return
                raw = self.rfile.read(length) if length else b"{}"
                try:
                    payload = json.loads(raw.decode("utf-8"))
                    if not isinstance(payload, dict):
                        raise ValueError("JSON root must be an object")
                except (UnicodeDecodeError, ValueError) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})
                    return

                routes = {
                    "/v1/fs/list": bridge._handle_list,
                    "/v1/fs/read": bridge._handle_read,
                    "/v1/fs/write": bridge._handle_write,
                    "/v1/exec/run": bridge._handle_exec,
                }
                fn = routes.get(self.path)
                if fn is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown route"})
                    return
                try:
                    status, body = fn(payload)
                except SandboxViolation as exc:
                    bridge._audit("sandbox.denied", str(payload.get("path", self.path)), 403)
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": str(exc)})
                    return
                self._send_json(status, body)

        self._server = _BridgeHTTPServer((self.config.host, self.config.port), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self.port

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=3)
            self._thread = None

    def __enter__(self) -> "LocalCPUBridge":
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()
