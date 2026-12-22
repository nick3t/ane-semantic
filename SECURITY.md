# Security Policy

`ane-semantic` is designed as a 100% local, privacy-preserving search engine for your own files on Apple Silicon and Linux.

## Built-In Security Guardrails

1. **Loopback-Only Control Panel (`ane-semantic ui`)**
   - Binds strictly to loopback (`127.0.0.1`, `localhost`, or `::1`) and refuses non-loopback bind addresses.
   - Enforces a strict `Host` header allowlist to mitigate DNS-rebinding attacks.
   - Enforces loopback `Origin` checks on `POST` routes and requires a per-launch random `X-ANE-Token` (`secrets.token_urlsafe(24)`, compared with `secrets.compare_digest`) on every `/api/*` call; sets a `HttpOnly; SameSite=Strict` session cookie for browser `/api/image` previews so session tokens stay out of image URLs.
   - Shared embedding daemon (`coreml_ane`, `torch_cpu`, or `torch_gpu`) binds strictly to a user-private Unix domain socket (`0600` inside a `0700` directory) with zero open TCP ports.
   - Sets `X-Content-Type-Options: nosniff`, `Cache-Control: no-store`, and `Referrer-Policy: no-referrer`.

2. **Root-Jailed File & Image Access**
   - `semantic_read`, `semantic_grep`, and `GET /api/image` canonicalize every path with `Path.resolve()` and reject any path escaping a registered workspace root (`../` traversal or symlink escapes).
   - `GET /api/image` additionally validates allowed image extensions (`.png`, `.jpg`, `.jpeg`, `.webp`).

3. **Hard-Blocked Credentials & Cloud Stubs**
   - Indexing and reading automatically exclude `.ssh`, `.aws`, `.gnupg`, `.kube`, `.docker`, `.password-store`, `Keychains`, `.local/share/keyrings`, `.env`, `.env.*`, `*.pem`, `*.key`, `*.p12`, `*.pfx`, `*.kdbx`, `id_rsa`, `id_ed25519`, and macOS `SF_DATALESS` offloaded iCloud placeholders (preventing silent cloud hydration during scans).
   - Whole-home mode (`--home`) additionally excludes platform system/media directories (`Library`, `Applications`, `Movies`, `Music`, `Pictures`, `Public`, `snap`, `Videos`, `Templates`).

4. **Zero-Network Runtime (Optional One-Time Setup Download)**
   - Once model artifacts are present locally, indexing, embedding, vector search, MCP serving, `verify`/`impact`, and the control panel make **zero outbound network calls at runtime**.
   - The only network operation is optional one-time setup downloading public Apache-2.0 `google/embeddinggemma-2` weights anonymously (`token=False`, no Hugging Face login required)—via `ane-semantic export` / `ane-semantic export --prebuilt` (with `SHA256SUMS.txt` verification) on macOS, or on first uncached `torch_cpu`/`torch_gpu` model load on Linux. Hard-disable all Hub calls with `--no-download`, `HF_HUB_OFFLINE=1`, or `ANE_SEMANTIC_OFFLINE=1`.

## Reporting a Vulnerability

Please report security issues privately to the repository maintainers rather than opening a public issue with exploit details. Include reproduction steps and affected versions.
