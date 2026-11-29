"""CLI entrypoint for colab-portal."""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Sequence

from colab_portal.bscode import BSCODE_REPO_URL, build_bscode_add_command, configure_bscode_provider
from colab_portal.client import DEFAULT_ENV_FILE
from colab_portal.keys import ensure_portal_key
from colab_portal.local_bridge import BridgeConfig, LocalCPUBridge
from colab_portal.remote_server import (
    BackendKind,
    launch_remote_server,
    stop_remote_server,
)
from colab_portal.tunnel import (
    PortalTunnel,
    TunnelSpec,
    ensure_colab_session,
    list_colab_sessions,
    stop_colab_session,
    wait_for_openai_health,
)

CLIENT_SRC_PATH = Path(__file__).resolve().with_name("client.py")
REMOTE_CLIENT_PATH = "/tmp/colab_portal_client.py"
REMOTE_MODELS_ROOT = "/content/.colab_portal_models"
REMOTE_ADAPTERS_ROOT = "/content/.colab_portal_adapters"


def _local_display_name(local_dir: Path) -> str:
    resolved = local_dir.expanduser().resolve()
    if resolved.name in ("bf16", "fp16", "safetensors", "model", "weights") and resolved.parent.name:
        return resolved.parent.name
    return resolved.name


def _prepare_remote_artifact(
    tunnel: PortalTunnel,
    spec_or_path: str,
    remote_root: str,
    kind: str,
) -> tuple[str, str | None]:
    """If *spec_or_path* is an existing local directory, stream it over SSH to Colab."""
    p = Path(spec_or_path).expanduser()
    if not p.is_dir():
        return spec_or_path, None
    display_name = _local_display_name(p)
    safe_dir = "".join(c if (c.isalnum() or c in "._-") else "_" for c in display_name) or "artifact"
    remote_dir = f"{remote_root}/{safe_dir}"
    print(f"[colab-portal] Streaming local {kind} {p.resolve()} -> {remote_dir} over encrypted SSH...")
    tunnel.upload_directory(p, remote_dir)
    return remote_dir, display_name


def _stage_remote_bridge_env(tunnel: PortalTunnel, remote_exec_port: int, token: str) -> None:
    tunnel.upload_bytes(CLIENT_SRC_PATH.read_bytes(), REMOTE_CLIENT_PATH, mode="0644")
    env_body = (
        f"COLAB_PORTAL_EXEC_URL=http://127.0.0.1:{int(remote_exec_port)}\n"
        f"COLAB_PORTAL_EXEC_TOKEN={token}\n"
    ).encode("utf-8")
    tunnel.upload_bytes(env_body, str(DEFAULT_ENV_FILE), mode="0600")


def _cleanup_remote_bridge_env(tunnel: PortalTunnel) -> None:
    tunnel.run_remote(
        f"rm -f {shlex.quote(str(DEFAULT_ENV_FILE))} {shlex.quote(REMOTE_CLIENT_PATH)}",
        timeout_s=15.0,
    )


def _run_foreground_loop(tunnel: PortalTunnel, *, poll_s: float = 2.0) -> int:
    stop_requested = False

    def _on_sig(_signum: int, _frame: object) -> None:
        nonlocal stop_requested
        stop_requested = True

    old_int = signal.signal(signal.SIGINT, _on_sig)
    old_term = signal.signal(signal.SIGTERM, _on_sig)
    try:
        while not stop_requested:
            if not tunnel.alive:
                print("[colab-portal] SSH tunnel dropped; attempting reconnect...", file=sys.stderr, flush=True)
                try:
                    tunnel.start_and_verify_handshake()
                    print("[colab-portal] Reconnected.", file=sys.stderr, flush=True)
                except Exception as exc:
                    print(f"[colab-portal] Reconnect failed: {exc}", file=sys.stderr, flush=True)
                    return 1
            time.sleep(poll_s)
    finally:
        signal.signal(signal.SIGINT, old_int)
        signal.signal(signal.SIGTERM, old_term)
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    priv_key, pub_key = ensure_portal_key(args.identity)
    created = ensure_colab_session(args.session, gpu=args.gpu, tpu=args.tpu, high_mem=args.high_mem)
    bridge: LocalCPUBridge | None = None
    remote_exec_port: int | None = None
    local_exec_port: int | None = None

    if args.local_exec:
        bridge = LocalCPUBridge(
            BridgeConfig(
                workspace=Path(args.workspace),
                port=0,
                read_only=bool(args.read_only),
                allow_shell=bool(args.allow_shell),
            )
        )
        local_exec_port = bridge.start()
        remote_exec_port = int(args.remote_exec_port)

    spec = TunnelSpec(
        session=args.session,
        priv_key=priv_key,
        pub_key=pub_key,
        local_port=int(args.port),
        remote_port=int(args.remote_port),
        local_exec_port=local_exec_port,
        remote_exec_port=remote_exec_port,
    )
    tunnel = PortalTunnel(spec)
    try:
        tunnel.start_and_verify_handshake()
        if bridge is not None and remote_exec_port is not None:
            _stage_remote_bridge_env(tunnel, remote_exec_port, bridge.config.token)
            print(
                f"[colab-portal] Local CPU bridge ready -> workspace={bridge.config.workspace} "
                f"(read_only={bridge.config.read_only}, allow_shell={bridge.config.allow_shell})"
            )

        backend: BackendKind = args.backend
        remote_model, served_model_name = _prepare_remote_artifact(tunnel, args.model, REMOTE_MODELS_ROOT, "model")
        remote_adapter: str | None = None
        if args.adapter:
            remote_adapter, adapter_name = _prepare_remote_artifact(
                tunnel, args.adapter, REMOTE_ADAPTERS_ROOT, "adapter"
            )
            if served_model_name is None and adapter_name is not None:
                served_model_name = adapter_name
        label = served_model_name or args.model
        print(f"[colab-portal] Starting {backend!r} GPU server for {label!r} on Colab session {args.session!r}...")
        launch_remote_server(
            tunnel,
            remote_model,
            backend=backend,
            remote_port=int(args.remote_port),
            adapter=remote_adapter,
            served_model_name=served_model_name,
            max_new_tokens=int(args.max_new_tokens),
            custom_cmd=args.custom_cmd,
        )
        models = wait_for_openai_health(int(args.port), timeout_s=float(args.startup_timeout))
        served_name = models[0] if models else label
        print(f"[colab-portal] Portal OPEN -> http://127.0.0.1:{args.port}/v1 (models={models})")
        if args.bscode:
            ok, msg = configure_bscode_provider(provider=args.provider_name, port=int(args.port), models=models or [label])
            print(f"[colab-portal] BS Code setup ({'OK' if ok else 'info'}): {msg}")
        else:
            cmd = shlex.join(build_bscode_add_command(provider=args.provider_name, port=int(args.port), models=models or [label]))
            print(f"[colab-portal] Connect BS Code ({BSCODE_REPO_URL}):")
            print(f"  {cmd}")
            print(f"  bscode -m {args.provider_name}:{served_name}")
        print("[colab-portal] Press Ctrl+C to close portal.")
        return _run_foreground_loop(tunnel)
    finally:
        try:
            stop_remote_server(tunnel)
            if bridge is not None:
                _cleanup_remote_bridge_env(tunnel)
        except Exception:
            pass
        tunnel.stop()
        if bridge is not None:
            bridge.stop()
        if args.rm and created:
            print(f"[colab-portal] --rm stopping created Colab session {args.session!r}...")
            stop_colab_session(args.session)


def _cmd_connect(args: argparse.Namespace) -> int:
    priv_key, pub_key = ensure_portal_key(args.identity)
    created = ensure_colab_session(args.session, gpu=args.gpu, tpu=args.tpu, high_mem=args.high_mem)
    bridge: LocalCPUBridge | None = None
    remote_exec_port: int | None = None
    local_exec_port: int | None = None

    if args.local_exec:
        bridge = LocalCPUBridge(
            BridgeConfig(
                workspace=Path(args.workspace),
                port=0,
                read_only=bool(args.read_only),
                allow_shell=bool(args.allow_shell),
            )
        )
        local_exec_port = bridge.start()
        remote_exec_port = int(args.remote_exec_port)

    spec = TunnelSpec(
        session=args.session,
        priv_key=priv_key,
        pub_key=pub_key,
        local_port=int(args.port),
        remote_port=int(args.remote_port),
        local_exec_port=local_exec_port,
        remote_exec_port=remote_exec_port,
    )
    tunnel = PortalTunnel(spec)
    try:
        tunnel.start_and_verify_handshake()
        if bridge is not None and remote_exec_port is not None:
            _stage_remote_bridge_env(tunnel, remote_exec_port, bridge.config.token)
            print(
                f"[colab-portal] Local CPU bridge ready -> workspace={bridge.config.workspace} "
                f"(remote http://127.0.0.1:{remote_exec_port})"
            )
        print(
            f"[colab-portal] Tunnel OPEN: local http://127.0.0.1:{args.port}/v1 <-> "
            f"Colab({args.session}):127.0.0.1:{args.remote_port}"
        )
        print("[colab-portal] Press Ctrl+C to close portal.")
        return _run_foreground_loop(tunnel)
    finally:
        if bridge is not None:
            try:
                _cleanup_remote_bridge_env(tunnel)
            except Exception:
                pass
        tunnel.stop()
        if bridge is not None:
            bridge.stop()
        if args.rm and created:
            stop_colab_session(args.session)


def _cmd_exec_bridge(args: argparse.Namespace) -> int:
    priv_key, pub_key = ensure_portal_key(args.identity)
    ensure_colab_session(args.session)
    bridge = LocalCPUBridge(
        BridgeConfig(
            workspace=Path(args.workspace),
            port=0,
            read_only=bool(args.read_only),
            allow_shell=bool(args.allow_shell),
        )
    )
    local_exec_port = bridge.start()
    spec = TunnelSpec(
        session=args.session,
        priv_key=priv_key,
        pub_key=pub_key,
        local_exec_port=local_exec_port,
        remote_exec_port=int(args.remote_exec_port),
    )
    tunnel = PortalTunnel(spec)
    try:
        tunnel.start_and_verify_handshake()
        _stage_remote_bridge_env(tunnel, int(args.remote_exec_port), bridge.config.token)
        print(
            f"[colab-portal] Local CPU bridge ACTIVE for Colab session {args.session!r}\n"
            f"  workspace: {bridge.config.workspace}\n"
            f"  read_only: {bridge.config.read_only} | allow_shell: {bridge.config.allow_shell}\n"
            f"  Colab client env: {DEFAULT_ENV_FILE}"
        )
        return _run_foreground_loop(tunnel)
    finally:
        try:
            _cleanup_remote_bridge_env(tunnel)
        except Exception:
            pass
        tunnel.stop()
        bridge.stop()


def _cmd_bscode_setup(args: argparse.Namespace) -> int:
    cmd = build_bscode_add_command(provider=args.provider_name, port=int(args.port), models=[args.model])
    print("Run:")
    print(f"  {shlex.join(cmd)}")
    print(f"  bscode -m {args.provider_name}:{args.model}")
    if args.apply:
        ok, msg = configure_bscode_provider(provider=args.provider_name, port=int(args.port), models=[args.model])
        print(msg)
        return 0 if ok else 1
    return 0


def _cmd_doctor(_: argparse.Namespace) -> int:
    colab_path = shutil.which("colab")
    ssh_path = shutil.which("ssh")
    keygen_path = shutil.which("ssh-keygen")
    bscode_path = shutil.which("bscode")
    print(f"colab:      {colab_path or 'MISSING (pip install google-colab-cli)'}")
    print(f"ssh:        {ssh_path or 'MISSING'}")
    print(f"ssh-keygen: {keygen_path or 'MISSING'}")
    print(f"bscode:     {bscode_path or 'optional (https://github.com/Balllvin/BS)'}")
    if colab_path:
        sessions = list_colab_sessions()
        print(f"sessions:   {sessions if sessions else '(none active)'}")
    priv_key, pub_key = ensure_portal_key()
    print(f"portal key: {priv_key} (mode={oct(os.stat(priv_key).st_mode & 0o777)}), pub={pub_key}")
    ok = bool(colab_path and ssh_path and keygen_path)
    print(f"status:     {'READY' if ok else 'MISSING REQUIRED TOOLS'}")
    return 0 if ok else 1


def _add_shared_bridge_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--workspace", default=".", help="Local directory exposed to the Colab bridge (default: cwd).")
    p.add_argument("--remote-exec-port", type=int, default=18081, help="Loopback port on Colab VM for reverse bridge.")
    p.add_argument("--read-only", action="store_true", help="Disable local file writes from Colab.")
    p.add_argument("--allow-shell", action="store_true", help="Allow argv-only local command execution inside workspace.")


def _add_shared_session_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--session", "-s", default="colab-portal", help="Colab session name (default: colab-portal).")
    p.add_argument("--gpu", default=None, help="GPU when creating a new Colab session (e.g. T4, L4, A100, G4, H100).")
    p.add_argument("--tpu", default=None, help="TPU when creating a new Colab session (e.g. v5e1, v6e1).")
    p.add_argument("--high-mem", action="store_true", help="Request high-RAM VM when creating a session.")
    p.add_argument("--identity", "-i", default=None, help="Optional SSH key path (defaults to ~/.config/colab-portal/id_ed25519).")
    p.add_argument("--rm", action="store_true", help="Stop the Colab session on exit if this command created it.")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="colab-portal",
        description="Encrypted portal between Google Colab GPUs and local CPU execution (built for BS Code).",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Start a Colab GPU OpenAI-compatible server and tunnel it locally.")
    p_serve.add_argument("model", help="HuggingFace model ID or local model directory (e.g. balllvin/LFM3-1.7B-Abliterated-Arete-NVFP4 or ./my-local-model).")
    _add_shared_session_flags(p_serve)
    p_serve.add_argument("--backend", choices=("vllm", "transformers", "custom"), default="vllm")
    p_serve.add_argument("--adapter", default=None, help="Optional LoRA adapter repo/path (e.g. balllvin/BS-0.5-Mini).")
    p_serve.add_argument("--custom-cmd", default=None, help="Shell command for --backend custom listening on --remote-port.")
    p_serve.add_argument("--port", type=int, default=8000, help="Local OpenAI API port (default: 8000).")
    p_serve.add_argument("--remote-port", type=int, default=8000, help="Remote server port on Colab (default: 8000).")
    p_serve.add_argument("--max-new-tokens", type=int, default=2048, help="Max generation tokens for transformers backend.")
    p_serve.add_argument("--startup-timeout", type=float, default=420.0, help="Seconds to wait for GPU server /v1/models.")
    p_serve.add_argument("--local-exec", action="store_true", help="Also expose sandboxed local CPU bridge to Colab.")
    _add_shared_bridge_flags(p_serve)
    p_serve.add_argument("--bscode", action="store_true", help="Register provider automatically with `bscode providers add`.")
    p_serve.add_argument("--provider-name", default="colab-portal", help="Provider name in bscode config.")
    p_serve.set_defaults(func=_cmd_serve)

    p_conn = sub.add_parser("connect", help="Forward an already-running Colab server port locally.")
    _add_shared_session_flags(p_conn)
    p_conn.add_argument("--port", type=int, default=8000, help="Local forwarded port.")
    p_conn.add_argument("--remote-port", type=int, default=8000, help="Remote Colab server port.")
    p_conn.add_argument("--local-exec", action="store_true", help="Also expose sandboxed local CPU bridge to Colab.")
    _add_shared_bridge_flags(p_conn)
    p_conn.set_defaults(func=_cmd_connect)

    p_bridge = sub.add_parser("exec-bridge", help="Expose only the sandboxed local CPU workspace bridge to Colab.")
    p_bridge.add_argument("--session", "-s", default="colab-portal", help="Colab session name.")
    p_bridge.add_argument("--identity", "-i", default=None, help="Optional SSH key path.")
    _add_shared_bridge_flags(p_bridge)
    p_bridge.set_defaults(func=_cmd_exec_bridge)

    p_bs = sub.add_parser("bscode-setup", help="Print or run `bscode providers add` for a local portal endpoint.")
    p_bs.add_argument("--port", type=int, default=8000)
    p_bs.add_argument("--model", default="default")
    p_bs.add_argument("--provider-name", default="colab-portal")
    p_bs.add_argument("--apply", action="store_true", help="Execute `bscode providers add` immediately.")
    p_bs.set_defaults(func=_cmd_bscode_setup)

    p_doc = sub.add_parser("doctor", help="Check colab CLI, OpenSSH, portal keypair, and bscode availability.")
    p_doc.set_defaults(func=_cmd_doctor)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
