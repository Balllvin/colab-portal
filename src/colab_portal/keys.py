"""SSH keypair management for passphrase-free automated Colab portals."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

DEFAULT_PORTAL_DIR = Path("~/.config/colab-portal").expanduser()
DEFAULT_KEY_NAME = "id_ed25519"


def ensure_portal_key(identity: str | Path | None = None) -> tuple[Path, Path]:
    """Return ``(private_key_path, public_key_path)`` ready for ``colab ssh``.

    When *identity* is omitted, creates an isolated passphrase-free Ed25519
    keypair under ``~/.config/colab-portal/`` with strict ``0700``/``0600``
    permissions so existing user keys in ``~/.ssh`` are untouched.
    """
    if identity is not None:
        raw = Path(os.path.expanduser(str(identity)))
        if raw.suffix == ".pub":
            pub_path = raw
            priv_path = raw.with_suffix("")
            if not priv_path.is_file():
                raise FileNotFoundError(f"Matching private key not found for {pub_path}")
        else:
            priv_path = raw
            if not priv_path.is_file():
                raise FileNotFoundError(f"SSH identity key not found: {priv_path}")
            pub_path = raw.with_suffix(raw.suffix + ".pub") if raw.suffix else Path(f"{raw}.pub")
            if not pub_path.is_file():
                pub_res = subprocess.run(
                    ["ssh-keygen", "-y", "-f", str(priv_path)],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                pub_path.write_text(pub_res.stdout.strip() + "\n", encoding="utf-8")
                os.chmod(pub_path, 0o644)
        os.chmod(priv_path, 0o600)
        return priv_path, pub_path

    DEFAULT_PORTAL_DIR.mkdir(parents=True, exist_ok=True)
    os.chmod(DEFAULT_PORTAL_DIR, 0o700)
    priv_path = DEFAULT_PORTAL_DIR / DEFAULT_KEY_NAME
    pub_path = DEFAULT_PORTAL_DIR / f"{DEFAULT_KEY_NAME}.pub"
    if not priv_path.is_file() or not pub_path.is_file():
        if priv_path.exists():
            priv_path.unlink()
        if pub_path.exists():
            pub_path.unlink()
        subprocess.run(
            ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "colab-portal", "-f", str(priv_path)],
            check=True,
        )
    os.chmod(priv_path, 0o600)
    if pub_path.is_file():
        os.chmod(pub_path, 0o644)
    return priv_path, pub_path
