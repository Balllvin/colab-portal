"""BS Code (`Balllvin/BS`) provider wiring helpers."""

from __future__ import annotations

import shlex
import shutil
import subprocess

BSCODE_REPO_URL = "https://github.com/Balllvin/BS"


def build_bscode_add_command(
    *,
    provider: str = "colab-portal",
    port: int = 8000,
    models: list[str] | None = None,
) -> list[str]:
    model_csv = ",".join(models or ["default"])
    return [
        "bscode",
        "providers",
        "add",
        provider,
        "--base-url",
        f"http://127.0.0.1:{int(port)}/v1",
        "--models",
        model_csv,
        "--no-key",
    ]


def configure_bscode_provider(
    *,
    provider: str = "colab-portal",
    port: int = 8000,
    models: list[str] | None = None,
) -> tuple[bool, str]:
    cmd = build_bscode_add_command(provider=provider, port=port, models=models)
    if shutil.which("bscode") is None:
        return False, f"`bscode` CLI not found on PATH; run manually once installed: {shlex.join(cmd)}"
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        detail = (res.stderr or res.stdout).strip()
        return False, f"`bscode providers add` returned {res.returncode}: {detail}"
    return True, res.stdout.strip() or f"Configured BS Code provider {provider!r} -> http://127.0.0.1:{port}/v1"
