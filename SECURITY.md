# Security Policy

## Security Architecture

`colab-portal` is designed around least-privilege defaults so remote GPU workloads on Google Colab cannot access non-loopback interfaces, arbitrary host paths, or local credentials.

### Network & Transport Isolation

- **Loopback-only bindings (`127.0.0.1`)**: Both the forward OpenAI API tunnel (`--port`, default `8000`) and the reverse `LocalCPUBridge` HTTP server bind strictly to `127.0.0.1`. `BridgeConfig` explicitly rejects non-loopback host values.
- **Authenticated Colab WebSocket proxy + isolated SSH key**: SSH traffic is tunneled through `google-colab-cli`'s authenticated WebSocket proxy using an isolated, passphrase-free Ed25519 keypair stored under `~/.config/colab-portal/` (directory mode `0700`, private key mode `0600`), unless overridden via `--identity`.
- **Direct local model/adapter streaming**: Local model or `--adapter` directories are streamed directly into the Colab runtime over the encrypted SSH tunnel without uploading weights to a public Hub.

### Local CPU Execution Bridge (`--local-exec` / `exec-bridge`)

- **Fail-closed 256-bit Bearer authentication**: `LocalCPUBridge` generates a fresh `secrets.token_urlsafe(32)` token per session if one is not provided and validates every `/v1/*` `POST` request with constant-time `hmac.compare_digest`. Missing or mismatched `Authorization: Bearer ...` headers are rejected with `401 Unauthorized`. The token file staged on Colab (`/tmp/.colab_portal_exec.env`) is written with mode `0600` and removed on clean shutdown.
- **Canonical workspace containment**: All file and working-directory paths are resolved via `Path.resolve()` against the resolved `--workspace` root (`resolve_in_workspace`). Requests containing NUL bytes, absolute paths, `..` traversal, symlink escapes outside the workspace, or targeting the root directly for file read/write are rejected with `403 Forbidden`. File writes re-verify parent containment after directory creation and write atomically via a temporary file and `os.replace`.
- **Sensitive file and directory denylist**: Access (listing, reading, writing, or using as `cwd`) is blocked for:
  - Credential directories: `.ssh`, `.aws`, `.kube`, `.gnupg`
  - Credential files: `.netrc`, `.npmrc`, `.pypirc`, `credentials`, `credentials.json`
  - SSH key prefixes: `id_ed25519*`, `id_rsa*`, `id_ecdsa*`
  - Environment files: `.env` and `.env.*` (except `.env.example` and `.env.sample`)
  - Git credential & hook paths: `.git/config`, `.git/credentials`, `.git/hooks`
- **Read-only mode (`--read-only`)**: Disables `/v1/fs/write`, returning `403 Forbidden` on write attempts.
- **Opt-in command execution (`--allow-shell`)**: Disabled by default (`403 Forbidden`). When enabled:
  - Commands execute with `shell=False` using an explicit `argv` list inside a validated workspace `cwd`.
  - Sensitive environment variables are scrubbed before spawning subprocesses (`COLAB_PORTAL_EXEC_TOKEN`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`, `GITHUB_TOKEN`, `GH_TOKEN`, `HF_TOKEN`, `HUGGINGFACE_HUB_TOKEN`, `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`).
  - Execution is bounded by timeouts (default `60s`, maximum `600s`), output caps (`1 MiB` per stream), file size limits (`4 MiB`), and request body limits (`8 MiB`).
- **Audit logging**: The bridge emits structured JSON audit records (`[colab-portal:bridge]`) to `stderr` for `fs.list`, `fs.read`, `fs.write`, `exec.run`, `auth.denied`, and `sandbox.denied` events.

## Supported Versions

Security fixes are applied to the latest release on `main`.

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.

Instead, report vulnerabilities privately through GitHub Security Advisories on the repository (`Security` -> `Advisories` -> `Report a vulnerability`). Include:

- Affected version or commit
- Reproduction steps or proof-of-concept
- Potential impact and suggested remediation (if known)

You can expect an acknowledgment within 72 hours and a coordinated fix before public disclosure.
