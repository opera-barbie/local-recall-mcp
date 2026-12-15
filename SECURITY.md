# Security Policy

## Supported versions

| Version | Supported |
|---------|-----------|
| v0.1.0  | ✅        |

## Reporting a vulnerability

Please disclose security vulnerabilities responsibly. Do **not** open a public
GitHub issue for security concerns. Instead, contact the repository owner
directly (details available via the repository's contact information).

Include:
- Description of the vulnerability
- Steps to reproduce
- Affected components and versions
- Suggested mitigation (if any)

Repository: https://github.com/opera-barbie/local-recall-mcp

## Security guarantees in local-recall-mcp

### Offline-first

Core code makes **zero outbound network calls**. No telemetry, no phone-home,
no external embedding service is required. The optional fastembed reranker runs
entirely locally via ONNX.

### Read-only mode

Set `TAIJI_READ_ONLY=1` (also accepts `true`/`yes`) to disable `taiji_learn`.
The server operates in a write-disabled, query-only mode. Use this for
deployments where the index must not be modified.

### CI security

- CI workflows trigger only on `push` and `pull_request` — **never**
  `pull_request_target` (which can leak secrets from forked PRs).
- CI permissions are minimal: `contents: read`.
- No auto-execution of untrusted issue or PR text.
- No hardcoded GitHub usernames in CODEOWNERS (the owner's handle is requested
  before CODEOWNERS is written).
- A static security check scans core files for unexpected `eval`/`exec`/
  network socket usage.

### Data handling

- `taiji_config.json` is auto-generated locally and excluded from Git.
- `data/` (texts, vectors, metas) stays on the local machine and is excluded
  from Git.
- Private golden sets and `ingest_manifest.json`/`ingest_ignore.txt` are local
  only.

## Scope

This policy covers the local-recall-mcp MCP server and its Python components.
Issues in third-party dependencies should be reported to their respective
maintainers.
