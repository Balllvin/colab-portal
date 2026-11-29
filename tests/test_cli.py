"""Unit tests for colab_portal.cli."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from colab_portal import cli, keys
from colab_portal.cli import (
    REMOTE_ADAPTERS_ROOT,
    REMOTE_MODELS_ROOT,
    _local_display_name,
    _prepare_remote_artifact,
    build_parser,
    main,
)


def test_build_parser_serve_defaults_and_flags() -> None:
    parser = build_parser()

    defaults = parser.parse_args(["serve", "Qwen/Qwen2.5-Coder-7B-Instruct"])
    assert defaults.command == "serve"
    assert defaults.model == "Qwen/Qwen2.5-Coder-7B-Instruct"
    assert defaults.session == "colab-portal"
    assert defaults.backend == "vllm"
    assert defaults.adapter is None
    assert defaults.custom_cmd is None
    assert defaults.port == 8000
    assert defaults.remote_port == 8000
    assert defaults.remote_exec_port == 18081
    assert defaults.workspace == "."
    assert defaults.max_new_tokens == 2048
    assert defaults.startup_timeout == 420.0
    assert defaults.local_exec is False
    assert defaults.read_only is False
    assert defaults.allow_shell is False
    assert defaults.bscode is False
    assert defaults.rm is False
    assert defaults.high_mem is False
    assert defaults.provider_name == "colab-portal"

    full = parser.parse_args(
        [
            "serve",
            "Qwen/Qwen2.5-0.5B-Instruct",
            "-s",
            "train-box",
            "--gpu",
            "L4",
            "--high-mem",
            "--backend",
            "transformers",
            "--adapter",
            "balllvin/BS-0.5-Mini",
            "--port",
            "8100",
            "--remote-port",
            "9100",
            "--remote-exec-port",
            "19100",
            "--workspace",
            "/tmp/ws",
            "--local-exec",
            "--allow-shell",
            "--read-only",
            "--bscode",
            "--provider-name",
            "my-colab",
            "--rm",
        ]
    )
    assert full.session == "train-box"
    assert full.gpu == "L4"
    assert full.high_mem is True
    assert full.backend == "transformers"
    assert full.adapter == "balllvin/BS-0.5-Mini"
    assert full.port == 8100
    assert full.remote_port == 9100
    assert full.remote_exec_port == 19100
    assert full.workspace == "/tmp/ws"
    assert full.local_exec is True
    assert full.allow_shell is True
    assert full.read_only is True
    assert full.bscode is True
    assert full.provider_name == "my-colab"
    assert full.rm is True


def test_build_parser_connect_exec_bridge_bscode_setup_and_doctor() -> None:
    parser = build_parser()

    conn = parser.parse_args(
        ["connect", "-s", "s1", "--port", "8200", "--remote-port", "8300", "--local-exec", "--allow-shell", "--read-only", "--rm"]
    )
    assert conn.command == "connect"
    assert conn.session == "s1"
    assert conn.port == 8200
    assert conn.remote_port == 8300
    assert conn.local_exec is True
    assert conn.allow_shell is True
    assert conn.read_only is True
    assert conn.rm is True

    bridge = parser.parse_args(
        ["exec-bridge", "--session", "s2", "--workspace", "/tmp/proj", "--remote-exec-port", "18099", "--read-only", "--allow-shell"]
    )
    assert bridge.command == "exec-bridge"
    assert bridge.session == "s2"
    assert bridge.workspace == "/tmp/proj"
    assert bridge.remote_exec_port == 18099
    assert bridge.read_only is True
    assert bridge.allow_shell is True

    bs = parser.parse_args(["bscode-setup", "--port", "8050", "--model", "my-model", "--provider-name", "p1", "--apply"])
    assert bs.command == "bscode-setup"
    assert bs.port == 8050
    assert bs.model == "my-model"
    assert bs.provider_name == "p1"
    assert bs.apply is True

    doc = parser.parse_args(["doctor"])
    assert doc.command == "doctor"

    with pytest.raises(SystemExit):
        parser.parse_args([])
    with pytest.raises(SystemExit):
        parser.parse_args(["serve"])


def test_doctor_command_ready_with_mocked_tools_and_temp_key_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    portal_dir = tmp_path / ".config" / "colab-portal"
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(keys, "DEFAULT_PORTAL_DIR", portal_dir)
    monkeypatch.setattr(
        shutil,
        "which",
        lambda name: f"/usr/local/bin/{name}" if name in {"colab", "ssh", "ssh-keygen", "bscode"} else None,
    )
    monkeypatch.setattr(cli, "list_colab_sessions", lambda: ["colab-portal"])

    rc = main(["doctor"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "READY" in out
    assert "/usr/local/bin/colab" in out
    assert "['colab-portal']" in out
    assert "mode=0o600" in out
    assert (portal_dir / "id_ed25519").is_file()


def test_doctor_command_reports_missing_required_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    portal_dir = tmp_path / ".config" / "colab-portal"
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(keys, "DEFAULT_PORTAL_DIR", portal_dir)
    monkeypatch.setattr(
        shutil,
        "which",
        lambda name: f"/usr/bin/{name}" if name in {"ssh", "ssh-keygen"} else None,
    )

    rc = main(["doctor"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "MISSING (pip install google-colab-cli)" in out
    assert "MISSING REQUIRED TOOLS" in out


@pytest.mark.parametrize("sub", ["bf16", "fp16", "safetensors", "model", "weights"])
def test_local_display_name_strips_precision_subdir(tmp_path: Path, sub: str) -> None:
    model_dir = tmp_path / "MyModel" / sub
    model_dir.mkdir(parents=True)
    assert _local_display_name(model_dir) == "MyModel"


def test_local_display_name_keeps_regular_dir_name(tmp_path: Path) -> None:
    model_dir = tmp_path / "Qwen-Local"
    model_dir.mkdir()
    assert _local_display_name(model_dir) == "Qwen-Local"


def test_prepare_remote_artifact_hf_passthrough_and_local_dir_streaming(tmp_path: Path) -> None:
    uploads: list[tuple[Path, str]] = []

    class _FakeTunnel:
        def upload_directory(self, local_dir: Path, remote_dir: str) -> None:
            uploads.append((local_dir, remote_dir))

    fake_tunnel = _FakeTunnel()

    # Non-existent local path -> treated as HF repo ID and passed through unchanged
    remote_hf, name_hf = _prepare_remote_artifact(
        fake_tunnel, "Qwen/Qwen2.5-Coder-7B-Instruct", REMOTE_MODELS_ROOT, "model"  # type: ignore[arg-type]
    )
    assert (remote_hf, name_hf) == ("Qwen/Qwen2.5-Coder-7B-Instruct", None)
    assert uploads == []

    # Existing local directory ending in /bf16 -> display name "MyModel", streamed to /content/.colab_portal_models/MyModel
    local_model = tmp_path / "MyModel" / "bf16"
    local_model.mkdir(parents=True)
    remote_dir, display_name = _prepare_remote_artifact(
        fake_tunnel, str(local_model), REMOTE_MODELS_ROOT, "model"  # type: ignore[arg-type]
    )
    assert display_name == "MyModel"
    assert remote_dir == "/content/.colab_portal_models/MyModel"
    assert uploads == [(local_model, "/content/.colab_portal_models/MyModel")]

    # Adapter dir with spaces gets sanitized remote directory name
    local_adapter = tmp_path / "My Adapter"
    local_adapter.mkdir()
    remote_adp, adp_name = _prepare_remote_artifact(
        fake_tunnel, str(local_adapter), REMOTE_ADAPTERS_ROOT, "adapter"  # type: ignore[arg-type]
    )
    assert adp_name == "My Adapter"
    assert remote_adp == "/content/.colab_portal_adapters/My_Adapter"
    assert uploads[-1] == (local_adapter, "/content/.colab_portal_adapters/My_Adapter")
