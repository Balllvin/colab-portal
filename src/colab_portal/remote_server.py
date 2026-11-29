"""Remote OpenAI-compatible inference launcher for Colab GPU runtimes."""

from __future__ import annotations

import shlex
from pathlib import Path
from typing import Literal

from colab_portal.tunnel import PortalTunnel

BackendKind = Literal["transformers", "vllm", "custom"]

REMOTE_SERVER_PATH = "/tmp/colab_portal_remote_server.py"
REMOTE_SERVER_LOG = "/tmp/colab_portal_server.log"
REMOTE_SERVER_PID = "/tmp/colab_portal_server.pid"

# Self-contained OpenAI-compatible server uploaded to the Colab VM when backend == "transformers".
# Uses only Python stdlib + torch/transformers (+ peft when --adapter is passed).
REMOTE_TRANSFORMERS_SERVER = r'''#!/usr/bin/env python3
"""Minimal OpenAI-compatible HTTP server on Colab GPU (transformers backend)."""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


class _HTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _load_pipeline(model_id: str, adapter_id: str | None) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else (
        torch.float16 if torch.cuda.is_available() else torch.float32
    )
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )
    if adapter_id:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_id)
    model.eval()
    return tok, model


def _build_prompt(tok: Any, messages: list[dict[str, Any]]) -> str:
    if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    lines = []
    for m in messages:
        role = str(m.get("role", "user")).upper()
        content = m.get("content", "")
        if isinstance(content, list):
            content = "\n".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
        lines.append(f"{role}: {content}")
    lines.append("ASSISTANT:")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--served-model-name", default=None)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    args = ap.parse_args()

    import torch

    print(f"[colab-portal] Loading {args.model} adapter={args.adapter}...", flush=True)
    tok, model = _load_pipeline(args.model, args.adapter)
    gen_lock = threading.Lock()
    display_name = args.served_model_name or args.model
    served_models = [display_name]
    if args.adapter and args.adapter not in served_models and not args.served_model_name:
        served_models.append(args.adapter)
    print(f"[colab-portal] Ready on {args.host}:{args.port} models={served_models}", flush=True)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *a: object) -> None:
            return

        def _send_json(self, code: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/health":
                self._send_json(HTTPStatus.OK, {"ok": True, "models": served_models})
                return
            if path == "/v1/models":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "object": "list",
                        "data": [{"id": mid, "object": "model", "owned_by": "colab-portal"} for mid in served_models],
                    },
                )
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": {"message": f"Unknown path {path}"}})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path != "/v1/chat/completions":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": {"message": f"Unknown path {path}"}})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": "Invalid Content-Length"}})
                return
            if length < 0:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": "Invalid Content-Length"}})
                return
            raw_body = self.rfile.read(length).decode("utf-8") if length else "{}"
            try:
                body = json.loads(raw_body)
                if not isinstance(body, dict):
                    raise ValueError("JSON body must be an object")
            except (UnicodeDecodeError, ValueError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": f"Invalid JSON: {exc}"}})
                return
            messages = body.get("messages") or []
            requested_model = str(body.get("model") or args.model)
            raw_max = body.get("max_tokens") if body.get("max_tokens") is not None else body.get("max_completion_tokens")
            max_tokens = max(1, min(int(args.max_new_tokens if raw_max is None else raw_max), args.max_new_tokens))
            raw_temp = body.get("temperature")
            raw_top_p = body.get("top_p")
            temperature = float(0.2 if raw_temp is None else raw_temp)
            top_p = float(0.95 if raw_top_p is None else raw_top_p)
            stream = bool(body.get("stream", False))

            prompt_text = _build_prompt(tok, messages)
            inputs = tok(prompt_text, return_tensors="pt")
            dev = next(model.parameters()).device
            inputs = {k: v.to(dev) for k, v in inputs.items()}
            prompt_toks = int(inputs["input_ids"].shape[-1])

            gen_kw: dict[str, Any] = {
                "max_new_tokens": max_tokens,
                "pad_token_id": tok.pad_token_id,
                "eos_token_id": tok.eos_token_id,
                "do_sample": temperature > 0.0,
            }
            if temperature > 0.0:
                gen_kw["temperature"] = temperature
                gen_kw["top_p"] = top_p

            with gen_lock, torch.inference_mode():
                out = model.generate(**inputs, **gen_kw)
            gen_ids = out[0, prompt_toks:]
            comp_toks = int(gen_ids.shape[-1])
            text = tok.decode(gen_ids, skip_special_tokens=True)

            cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())
            if stream:
                chunks = [
                    f"data: {json.dumps({'id': cid, 'object': 'chat.completion.chunk', 'created': created, 'model': requested_model, 'choices': [{'index': 0, 'delta': {'role': 'assistant', 'content': text}, 'finish_reason': None}]})}\n\n",
                    f"data: {json.dumps({'id': cid, 'object': 'chat.completion.chunk', 'created': created, 'model': requested_model, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}]})}\n\n",
                    "data: [DONE]\n\n",
                ]
                raw = "".join(chunks).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            self._send_json(
                HTTPStatus.OK,
                {
                    "id": cid,
                    "object": "chat.completion",
                    "created": created,
                    "model": requested_model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": text},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": prompt_toks,
                        "completion_tokens": comp_toks,
                        "total_tokens": prompt_toks + comp_toks,
                    },
                },
            )

    srv = _HTTPServer((args.host, args.port), Handler)
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def build_remote_launch_script(
    model: str,
    *,
    backend: BackendKind = "vllm",
    remote_port: int = 8000,
    adapter: str | None = None,
    served_model_name: str | None = None,
    max_new_tokens: int = 2048,
    custom_cmd: str | None = None,
) -> str:
    """Return bash script content that starts the selected backend detached on Colab."""
    if backend == "custom":
        if not custom_cmd:
            raise ValueError("--custom-cmd is required when backend='custom'")
        exec_line = f"bash -lc {shlex.quote(custom_cmd)}"
        pip_step = ""
    elif backend == "vllm":
        pkgs = ["vllm"]
        cmd = [
            "python3",
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--host",
            "127.0.0.1",
            "--port",
            str(int(remote_port)),
            "--model",
            model,
        ]
        if served_model_name:
            cmd.extend(["--served-model-name", served_model_name])
        if adapter:
            cmd.extend(["--enable-lora", "--lora-modules", f"{adapter}={adapter}"])
        pip_step = f"python3 -c 'import vllm' >/dev/null 2>&1 || pip install -q {' '.join(pkgs)}"
        exec_line = shlex.join(cmd)
    elif backend == "transformers":
        pkgs = ["transformers", "accelerate"]
        if adapter:
            pkgs.append("peft")
        chk = "import transformers, accelerate" + (", peft" if adapter else "")
        pip_step = f"python3 -c {shlex.quote(chk)} >/dev/null 2>&1 || pip install -q {' '.join(pkgs)}"
        cmd = [
            "python3",
            "-u",
            REMOTE_SERVER_PATH,
            "--model",
            model,
            "--host",
            "127.0.0.1",
            "--port",
            str(int(remote_port)),
            "--max-new-tokens",
            str(int(max_new_tokens)),
        ]
        if served_model_name:
            cmd.extend(["--served-model-name", served_model_name])
        if adapter:
            cmd.extend(["--adapter", adapter])
        exec_line = shlex.join(cmd)
    else:
        raise ValueError(f"Unsupported backend: {backend!r}")

    lines = [
        "set -e",
        "if [ -f " + shlex.quote(REMOTE_SERVER_PID) + " ]; then",
        "  old_pid=$(cat " + shlex.quote(REMOTE_SERVER_PID) + " 2>/dev/null || true)",
        "  if [ -n \"$old_pid\" ]; then kill \"$old_pid\" >/dev/null 2>&1 || true; fi",
        "fi",
    ]
    if pip_step:
        lines.append(f"{pip_step} >> {shlex.quote(REMOTE_SERVER_LOG)} 2>&1")
    lines.extend(
        [
            f"nohup {exec_line} >> {shlex.quote(REMOTE_SERVER_LOG)} 2>&1 < /dev/null &",
            f"echo $! > {shlex.quote(REMOTE_SERVER_PID)}",
            f"echo \"STARTED_PID=$(cat {shlex.quote(REMOTE_SERVER_PID)})\"",
        ]
    )
    return "\n".join(lines) + "\n"


def launch_remote_server(
    tunnel: PortalTunnel,
    model: str,
    *,
    backend: BackendKind = "vllm",
    remote_port: int = 8000,
    adapter: str | None = None,
    served_model_name: str | None = None,
    max_new_tokens: int = 2048,
    custom_cmd: str | None = None,
) -> None:
    """Upload helper script if needed and start the GPU server detached on Colab."""
    tunnel.run_remote(f"rm -f {shlex.quote(REMOTE_SERVER_LOG)}", timeout_s=15.0)
    if backend == "transformers":
        tunnel.upload_bytes(REMOTE_TRANSFORMERS_SERVER.encode("utf-8"), REMOTE_SERVER_PATH, mode="0755")
    script = build_remote_launch_script(
        model,
        backend=backend,
        remote_port=remote_port,
        adapter=adapter,
        served_model_name=served_model_name,
        max_new_tokens=max_new_tokens,
        custom_cmd=custom_cmd,
    )
    launcher_path = "/tmp/colab_portal_launch.sh"
    tunnel.upload_bytes(script.encode("utf-8"), launcher_path, mode="0700")
    rc, out, err = tunnel.run_remote(f"bash {shlex.quote(launcher_path)}", timeout_s=300.0)
    if rc != 0 or "STARTED_PID=" not in out:
        _, log_tail, _ = tunnel.run_remote(f"tail -n 40 {shlex.quote(REMOTE_SERVER_LOG)}", timeout_s=15.0)
        raise RuntimeError(f"Failed to start remote backend ({backend}): {err.strip()}\n{log_tail.strip()}")


def stop_remote_server(tunnel: PortalTunnel) -> None:
    tunnel.run_remote(
        f"if [ -f {shlex.quote(REMOTE_SERVER_PID)} ]; then kill $(cat {shlex.quote(REMOTE_SERVER_PID)}) >/dev/null 2>&1 || true; rm -f {shlex.quote(REMOTE_SERVER_PID)}; fi",
        timeout_s=15.0,
    )
