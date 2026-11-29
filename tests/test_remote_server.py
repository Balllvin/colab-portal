"""Unit tests for colab_portal.remote_server and colab_portal.bscode."""

from __future__ import annotations

import contextlib
import json
import shlex
import shutil
import socket
import subprocess
import sys
import threading
import types
import urllib.error
import urllib.request
from typing import Any

import pytest

from colab_portal import bscode
from colab_portal.bscode import build_bscode_add_command, configure_bscode_provider
from colab_portal.remote_server import (
    REMOTE_SERVER_LOG,
    REMOTE_SERVER_PATH,
    REMOTE_SERVER_PID,
    REMOTE_TRANSFORMERS_SERVER,
    build_remote_launch_script,
)


def test_remote_transformers_server_compiles_cleanly() -> None:
    code = compile(REMOTE_TRANSFORMERS_SERVER, REMOTE_SERVER_PATH, "exec")
    assert code is not None


def test_build_remote_launch_script_vllm_without_and_with_adapter() -> None:
    plain = build_remote_launch_script(
        "Qwen/Qwen2.5-Coder-7B-Instruct",
        backend="vllm",
        remote_port=8010,
    )
    assert "vllm.entrypoints.openai.api_server" in plain
    assert "--host 127.0.0.1" in plain
    assert "--port 8010" in plain
    assert "--model Qwen/Qwen2.5-Coder-7B-Instruct" in plain
    assert "--enable-lora" not in plain
    assert "--lora-modules" not in plain
    assert REMOTE_SERVER_PID in plain
    assert REMOTE_SERVER_LOG in plain
    assert "nohup " in plain

    with_lora = build_remote_launch_script(
        "Qwen/Qwen2.5-Coder-7B-Instruct",
        backend="vllm",
        remote_port=8000,
        adapter="balllvin/BS-0.5-Mini",
    )
    assert "--enable-lora" in with_lora
    assert "--lora-modules" in with_lora
    assert "balllvin/BS-0.5-Mini=balllvin/BS-0.5-Mini" in with_lora


def test_build_remote_launch_script_transformers_without_and_with_adapter() -> None:
    plain = build_remote_launch_script(
        "Qwen/Qwen2.5-0.5B-Instruct",
        backend="transformers",
        remote_port=8002,
        max_new_tokens=1024,
    )
    assert REMOTE_SERVER_PATH in plain
    assert "--model Qwen/Qwen2.5-0.5B-Instruct" in plain
    assert "--host 127.0.0.1" in plain
    assert "--port 8002" in plain
    assert "--max-new-tokens 1024" in plain
    assert "transformers, accelerate" in plain
    assert "peft" not in plain
    assert "--adapter" not in plain

    with_adapter = build_remote_launch_script(
        "Qwen/Qwen2.5-0.5B-Instruct",
        backend="transformers",
        remote_port=8002,
        adapter="balllvin/BS-0.5-Mini",
    )
    assert "import transformers, accelerate, peft" in with_adapter
    assert "pip install -q transformers accelerate peft" in with_adapter
    assert "--adapter balllvin/BS-0.5-Mini" in with_adapter


def test_build_remote_launch_script_custom_requires_custom_cmd() -> None:
    with pytest.raises(ValueError, match="--custom-cmd is required"):
        build_remote_launch_script("unused", backend="custom")

    cmd = "python3 -m my_server --port 8000"
    script = build_remote_launch_script(
        "unused",
        backend="custom",
        custom_cmd=cmd,
    )
    assert f"nohup bash -lc {shlex.quote(cmd)} >>" in script
    assert "pip install" not in script

    piped_cmd = "FOO='bar baz' python3 -m srv | tee /tmp/srv.out"
    piped_script = build_remote_launch_script("unused", backend="custom", custom_cmd=piped_cmd)
    assert f"nohup bash -lc {shlex.quote(piped_cmd)} >>" in piped_script


def test_build_remote_launch_script_rejects_unknown_backend() -> None:
    with pytest.raises(ValueError, match="Unsupported backend"):
        build_remote_launch_script("m", backend="unknown")  # type: ignore[arg-type]


def test_build_remote_launch_script_served_model_name_for_vllm_and_transformers() -> None:
    vllm_no_name = build_remote_launch_script("/content/.colab_portal_models/MyModel", backend="vllm")
    assert "--served-model-name" not in vllm_no_name

    vllm_named = build_remote_launch_script(
        "/content/.colab_portal_models/MyModel",
        backend="vllm",
        served_model_name="MyModel",
    )
    assert "--model /content/.colab_portal_models/MyModel" in vllm_named
    assert "--served-model-name MyModel" in vllm_named

    tf_no_name = build_remote_launch_script("/content/.colab_portal_models/MyModel", backend="transformers")
    assert "--served-model-name" not in tf_no_name

    tf_named = build_remote_launch_script(
        "/content/.colab_portal_models/MyModel",
        backend="transformers",
        served_model_name="MyModel",
    )
    assert "--model /content/.colab_portal_models/MyModel" in tf_named
    assert "--served-model-name MyModel" in tf_named
    assert "--served-model-name" in REMOTE_TRANSFORMERS_SERVER


def test_build_bscode_add_command_formatting() -> None:
    default_cmd = build_bscode_add_command()
    assert default_cmd == [
        "bscode",
        "providers",
        "add",
        "colab-portal",
        "--base-url",
        "http://127.0.0.1:8000/v1",
        "--models",
        "default",
        "--no-key",
    ]

    custom_cmd = build_bscode_add_command(
        provider="colab-gpu",
        port=9001,
        models=["Qwen/Qwen2.5-Coder-7B", "balllvin/BS-0.5-Mini"],
    )
    assert custom_cmd == [
        "bscode",
        "providers",
        "add",
        "colab-gpu",
        "--base-url",
        "http://127.0.0.1:9001/v1",
        "--models",
        "Qwen/Qwen2.5-Coder-7B,balllvin/BS-0.5-Mini",
        "--no-key",
    ]


def test_configure_bscode_provider_handles_missing_and_present_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    ok, msg = configure_bscode_provider(port=8123, models=["m1"])
    assert ok is False
    assert "not found on PATH" in msg
    assert "http://127.0.0.1:8123/v1" in msg

    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/local/bin/bscode")
    monkeypatch.setattr(
        bscode.subprocess,
        "run",
        lambda cmd, **_: subprocess.CompletedProcess(cmd, 0, stdout="added provider\n", stderr=""),
    )
    ok2, msg2 = configure_bscode_provider(provider="p1", port=8123, models=["m1"])
    assert ok2 is True
    assert msg2 == "added provider"


# ---------------------------------------------------------------------------
# Embedded REMOTE_TRANSFORMERS_SERVER HTTP tests (stub torch/transformers)
# ---------------------------------------------------------------------------


@pytest.fixture()
def stub_transformers_server(monkeypatch: pytest.MonkeyPatch):
    """Execute REMOTE_TRANSFORMERS_SERVER against stub torch/transformers on an ephemeral port."""
    generate_calls: list[dict[str, Any]] = []

    class _FakeTensor:
        def __init__(self, ids: list[int]) -> None:
            self._ids = ids
            self.shape = (1, len(ids))

        def to(self, _dev: object) -> "_FakeTensor":
            return self

    class _FakeOutput:
        def __init__(self, ids: list[int]) -> None:
            self._ids = ids

        def __getitem__(self, key: tuple[int, slice]) -> "_FakeSlice":
            _, sl = key
            return _FakeSlice(self._ids[sl])

    class _FakeSlice:
        def __init__(self, ids: list[int]) -> None:
            self._ids = ids
            self.shape = (len(ids),)

    class _FakeParam:
        device = "cpu"

    class _FakeModel:
        def eval(self) -> None:
            return

        def parameters(self):
            return iter([_FakeParam()])

        def generate(self, **kw: Any) -> _FakeOutput:
            generate_calls.append(kw)
            prompt_len = kw["input_ids"].shape[-1]
            return _FakeOutput([0] * prompt_len + [42, 43])

    class _FakeTokenizer:
        pad_token_id = 0
        eos_token_id = 2
        chat_template = None

        def __call__(self, _text: str, return_tensors: str = "pt") -> dict[str, _FakeTensor]:
            assert return_tensors == "pt"
            return {"input_ids": _FakeTensor([10, 11, 12])}

        def decode(self, gen_ids: _FakeSlice, skip_special_tokens: bool = True) -> str:
            assert skip_special_tokens is True
            assert gen_ids._ids == [42, 43]
            return "stub reply"

    torch_mod = types.ModuleType("torch")
    torch_mod.bfloat16 = "bfloat16"  # type: ignore[attr-defined]
    torch_mod.float16 = "float16"  # type: ignore[attr-defined]
    torch_mod.float32 = "float32"  # type: ignore[attr-defined]
    torch_mod.cuda = types.SimpleNamespace(is_available=lambda: False, is_bf16_supported=lambda: False)  # type: ignore[attr-defined]
    torch_mod.inference_mode = contextlib.nullcontext  # type: ignore[attr-defined]

    transformers_mod = types.ModuleType("transformers")
    transformers_mod.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda *a, **kw: _FakeTokenizer())  # type: ignore[attr-defined]
    transformers_mod.AutoModelForCausalLM = types.SimpleNamespace(from_pretrained=lambda *a, **kw: _FakeModel())  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", torch_mod)
    monkeypatch.setitem(sys.modules, "transformers", transformers_mod)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "colab_portal_remote_server.py",
            "--model",
            "/content/.colab_portal_models/MyModel",
            "--served-model-name",
            "MyModel",
            "--host",
            "127.0.0.1",
            "--port",
            "0",
        ],
    )

    ns: dict[str, Any] = {}
    exec(compile(REMOTE_TRANSFORMERS_SERVER, REMOTE_SERVER_PATH, "exec"), ns)

    orig_server_cls = ns["_HTTPServer"]
    started = threading.Event()
    holder: list[Any] = []

    class _CapturingServer(orig_server_cls):  # type: ignore[valid-type, misc]
        def __init__(self, addr: tuple[str, int], handler: type[Any]) -> None:
            super().__init__(addr, handler)
            holder.append(self)
            started.set()

    ns["_HTTPServer"] = _CapturingServer
    thread = threading.Thread(target=ns["main"], daemon=True)
    thread.start()
    assert started.wait(timeout=5.0), "REMOTE_TRANSFORMERS_SERVER did not bind in time"
    srv = holder[0]
    port = int(srv.server_address[1])
    try:
        yield port, generate_calls
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=3.0)


def test_remote_transformers_server_health_and_models(stub_transformers_server) -> None:
    port, _ = stub_transformers_server

    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5.0) as resp:
        assert resp.status == 200
        health = json.loads(resp.read().decode("utf-8"))
    assert health == {"ok": True, "models": ["MyModel"]}

    with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5.0) as resp:
        assert resp.status == 200
        models = json.loads(resp.read().decode("utf-8"))
    assert models == {
        "object": "list",
        "data": [{"id": "MyModel", "object": "model", "owned_by": "colab-portal"}],
    }


def test_remote_transformers_server_chat_completions_regular_and_null_sampling(stub_transformers_server) -> None:
    port, generate_calls = stub_transformers_server
    url = f"http://127.0.0.1:{port}/v1/chat/completions"

    for payload in [
        {
            "model": "MyModel",
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.2,
        },
        {
            "model": "MyModel",
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": None,
            "top_p": None,
        },
    ]:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
        assert data["object"] == "chat.completion"
        assert data["model"] == "MyModel"
        assert data["choices"][0]["message"] == {"role": "assistant", "content": "stub reply"}
        assert data["usage"] == {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}

    assert len(generate_calls) == 2
    assert generate_calls[1]["temperature"] == 0.2
    assert generate_calls[1]["top_p"] == 0.95


@pytest.mark.parametrize("bad_length", ["abc", "-5"])
def test_remote_transformers_server_rejects_invalid_content_length(
    stub_transformers_server, bad_length: str
) -> None:
    port, _ = stub_transformers_server
    raw_req = (
        f"POST /v1/chat/completions HTTP/1.1\r\n"
        f"Host: 127.0.0.1:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {bad_length}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("ascii")

    with socket.create_connection(("127.0.0.1", port), timeout=5.0) as sock:
        sock.sendall(raw_req)
        chunks = []
        while True:
            chunk = sock.recv(4096)
            if not chunk:
                break
            chunks.append(chunk)
    resp_text = b"".join(chunks).decode("utf-8")
    assert resp_text.startswith("HTTP/1.1 400 ")
    assert "Invalid Content-Length" in resp_text
