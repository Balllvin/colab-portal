# colab-portal

Run OpenAI-compatible GPU inference (`vLLM`, `Transformers`, or custom servers) on a Google Colab VM while your coding agent (`bscode`), editor, tests, and shell run locally on CPU over an encrypted bidirectional SSH tunnel (`google-colab-cli`).

## Architecture

```
Colab GPU [vLLM / Transformers / Custom] <-- SSH -L (OpenAI :8000) --> Local CPU [bscode / Editor / Tests]
```

Optional reverse channel for Colab-hosted agents or notebooks needing controlled local workspace access:

```
Colab Agent / Notebook [LocalCPUClient] <-- SSH -R (:18081, Bearer + Sandbox) --> Local CPU Bridge [Workspace]
```

## Requirements

- **Python** `>= 3.10`
- **`google-colab-cli`** (`colab` CLI, authenticated via `colab auth login` or your Colab session credentials)
- **OpenSSH** (`ssh` and `ssh-keygen`)
- **Optional:** [`bscode`](https://github.com/Balllvin/BS) (`Balllvin/BS`) for agentic coding against the forwarded OpenAI endpoint

## Installation

Install from PyPI, from source in editable mode, or as an isolated CLI tool with `uv`:

```bash
pip install colab-portal
```

```bash
pip install -e .
```

```bash
uv tool install colab-portal
```

Verify your environment and generate/inspect the dedicated portal SSH keypair:

```bash
colab-portal doctor
```

## Quickstart

### 1. Serve a model on Colab GPU and tunnel it locally

Serve with **vLLM** on an L4 GPU and automatically register the endpoint in `bscode`:

```bash
colab-portal serve balllvin/LFM3-1.7B-Abliterated-Arete-NVFP4 \
  --adapter balllvin/BS-0.5-Tiny \
  --gpu L4 \
  --bscode
```

Serve with **Transformers** and a LoRA **adapter**:

```bash
colab-portal serve thinkingmachines/Inkling-2-Mini \
  --backend transformers \
  --adapter balllvin/BS-0.5-Mini \
  --gpu L4 \
  --bscode
```

#### Serve a Local Model or Adapter Directory

```bash
colab-portal serve ./my-local-model --backend transformers --gpu L4 --bscode
```

`colab-portal` automatically detects local directories for the model or `--adapter`, streams them directly over the encrypted SSH tunnel into the Colab runtime with zero public Hub upload, and preserves a clean `/v1/models` model name.

Useful flags for `serve`:

- `--backend {vllm,transformers,custom}` (default: `vllm`; use `--custom-cmd` with `custom`)
- `--adapter <hf-repo-or-path>` for LoRA adapters
- `--port 8000` / `--remote-port 8000` for local and Colab loopback ports
- `--session <name>` (default: `colab-portal`), `--gpu <type>`, `--tpu <type>`, `--high-mem`, `--rm`
- `--startup-timeout 420` and `--max-new-tokens 2048` (for `transformers`)

Once open, the local endpoint is available at `http://127.0.0.1:8000/v1`.

### 2. Connect to an already-running Colab server

Forward an existing OpenAI-compatible server on Colab without launching a new backend process:

```bash
colab-portal connect --session colab-portal --port 8000 --remote-port 8000
```

### 3. Local CPU Execution Bridge

Expose a workspace-sandboxed local CPU bridge over the reverse SSH tunnel (`127.0.0.1:18081` on the Colab VM) so code running on Colab can read/write files or run allowlisted argv commands locally:

```bash
# Attach bridge alongside serve or connect
colab-portal serve balllvin/LFM3-1.7B-Abliterated-Arete-NVFP4 \
  --adapter balllvin/BS-0.5-Tiny \
  --gpu L4 \
  --local-exec \
  --workspace .

# Or expose only the bridge
colab-portal exec-bridge --workspace .
```

Bridge access controls:

- `--read-only`: block all file writes from Colab (`403 Forbidden`).
- `--allow-shell`: opt-in to `shell=False` argv-only command execution inside `--workspace`.

When enabled, `colab-portal` stages `/tmp/colab_portal_client.py` and `/tmp/.colab_portal_exec.env` (`0600`) on the Colab VM and cleans them up on exit. From Colab Python or a notebook:

```python
import sys
sys.path.insert(0, "/tmp")

from colab_portal_client import LocalCPUClient  # or: from colab_portal.client import LocalCPUClient

client = LocalCPUClient.from_env()
print(client.health())
print(client.list_dir("."))

source = client.read_file("README.md")
client.write_file("notes.txt", "verified on local CPU\n")

# Requires --allow-shell on the local bridge
result = client.run_cmd(["pytest", "-q"])
print(result["returncode"], result["stdout"])
```

## Using with BS Code (`Balllvin/BS`)

`colab-portal` has built-in integration for [BS Code (`Balllvin/BS`)](https://github.com/Balllvin/BS). Pass `--bscode` to `colab-portal serve`, or configure an existing tunnel anytime with:

```bash
colab-portal bscode-setup --apply
bscode -m colab-portal:<model-id>
```

### Public BS Adapters

| Adapter | Base Model | Example Command |
| --- | --- | --- |
| `balllvin/BS-0.5-Mini` | `thinkingmachines/Inkling-2-Mini` | `colab-portal serve thinkingmachines/Inkling-2-Mini --backend transformers --adapter balllvin/BS-0.5-Mini --gpu L4 --bscode` |
| `balllvin/BS-0.5-Tiny` | `balllvin/LFM3-1.7B-Abliterated-Arete-NVFP4` | `colab-portal serve balllvin/LFM3-1.7B-Abliterated-Arete-NVFP4 --backend transformers --adapter balllvin/BS-0.5-Tiny --gpu T4 --bscode` |

## Security Model

All forwarded ports and local bridge sockets bind exclusively to loopback (`127.0.0.1`), authenticate over Colab's WebSocket SSH proxy with an isolated Ed25519 keypair, and guard the optional local execution bridge with a fail-closed 256-bit Bearer token, canonical workspace path containment, sensitive-file denylists, and opt-in `--allow-shell` (`shell=False`). See [SECURITY.md](SECURITY.md) for the full security architecture and vulnerability reporting policy.

## License

MIT License. See [LICENSE](LICENSE).

Additional license: [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE-MITNC) ([source](https://github.com/the-shop/mitnc)).
