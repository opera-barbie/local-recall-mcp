# Contributing to local-recall-mcp

Thank you for contributing! local-recall-mcp is a local-first memory retrieval
MCP server. All contributions must keep the system offline-first, bounded, and
verifiable.

Repository: https://github.com/opera-barbie/local-recall-mcp

---

## (a) Branch + PR flow only

1. Create a feature branch from `master`: `git checkout -b feature/your-topic`
2. Make your change, keeping the invariants below.
3. Open a pull request against `master`.
4. Maintainer reviews, then merge.
5. Never push directly to `master`.

## (b) 4 bounded tools & zero-external-embedding invariants

- The MCP server exposes exactly 5 tools: `taiji_ask`, `taiji_learn`,
  `taiji_feel`, `taiji_reload`, `taiji_prune`. Do not add new public MCP tools without a
  design review.
- Core code makes zero outbound network calls and requires no external
  embedding service. The optional fastembed reranker is strictly local
  (ONNX, no torch) and runs on-demand only.
- `taiji_learn` is disabled when `TAIJI_READ_ONLY=1`.

## (c) Zero outbound network calls or unapproved dependencies in core

Core Python files (`taiji_vectordb.py`, `thinker_mcp_server.py`,
`hardware_probe.py`) must not perform HTTP requests, DNS lookups, or socket
connections. New dependencies require explicit approval.

---

## Security

- Never auto-execute untrusted issue or PR text.
- Never hardcode a GitHub username in CODEOWNERS without asking the repo owner.
- Report vulnerabilities per `SECURITY.md`.

---

## License

MIT, 2026. See `LICENSE`.
