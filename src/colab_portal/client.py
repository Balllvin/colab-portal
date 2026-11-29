"""Zero-dependency client for code running on Colab GPU to call the local CPU bridge."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_ENV_FILE = Path("/tmp/.colab_portal_exec.env")


class LocalCPUError(RuntimeError):
    """Raised when the local CPU execution bridge returns an HTTP error."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"HTTP {status}: {message}")
        self.status = status
        self.message = message


class LocalCPUClient:
    """Stdlib client for reading, writing, and executing inside the local workspace."""

    def __init__(self, base_url: str, token: str, *, timeout_s: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout_s = timeout_s

    @classmethod
    def from_env(cls, env_file: str | Path = DEFAULT_ENV_FILE, **kw: Any) -> "LocalCPUClient":
        url = os.environ.get("COLAB_PORTAL_EXEC_URL", "").strip()
        tok = os.environ.get("COLAB_PORTAL_EXEC_TOKEN", "").strip()
        if (not url or not tok) and Path(env_file).is_file():
            for line in Path(env_file).read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                if k == "COLAB_PORTAL_EXEC_URL" and not url:
                    url = v.strip()
                elif k == "COLAB_PORTAL_EXEC_TOKEN" and not tok:
                    tok = v.strip()
        if not url or not tok:
            raise RuntimeError(
                "Missing COLAB_PORTAL_EXEC_URL / COLAB_PORTAL_EXEC_TOKEN (start colab-portal with --local-exec)"
            )
        return cls(url, tok, **kw)

    def _post(self, route: str, payload: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{self.base_url}{route}",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.token}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            try:
                msg = str(json.loads(body).get("error", body))
            except ValueError:
                msg = body
            raise LocalCPUError(exc.code, msg) from exc

    def health(self) -> dict[str, Any]:
        with urllib.request.urlopen(f"{self.base_url}/health", timeout=5.0) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def list_dir(self, path: str = ".") -> list[dict[str, Any]]:
        return list(self._post("/v1/fs/list", {"path": path}).get("entries", []))

    def read_file(self, path: str) -> str:
        return str(self._post("/v1/fs/read", {"path": path})["content"])

    def write_file(self, path: str, content: str) -> dict[str, Any]:
        return self._post("/v1/fs/write", {"path": path, "content": content})

    def run_cmd(self, argv: list[str], *, cwd: str = ".", timeout_s: float = 60.0) -> dict[str, Any]:
        return self._post("/v1/exec/run", {"argv": list(argv), "cwd": cwd, "timeout_s": timeout_s})
