# Contributing to local-recall-mcp

Thank you for contributing! local-recall-mcp is a local-first memory retrieval
MCP server. All contributions must keep the system offline-first, bounded, and
verifiable.

Repository: https://github.com/opera-barbie/local-recall-mcp

---

## (a) Branch + PR flow only

1. Create a feature branch from `main`: `git checkout -b feature/your-topic`
2. Make your change, add or update tests, and run `python run_checks.py`
   (must exit 0).
3. Open a pull request against `main`.
4. Maintainer reviews, then merge after CI passes and branch protection
   requirements are met.
5. Never push directly to `main`.

## (b) 4 bounded tools & zero-external-embedding invariants

- The MCP server exposes exactly 4 tools: `taiji_ask`, `taiji_learn`,
  `taiji_feel`, `taiji_reload`. Do not add new public MCP tools without a
  design review.
- Core code makes zero outbound network calls and requires no external
  embedding service. The optional fastembed reranker is strictly local
  (ONNX, no torch) and runs on-demand only.
- `taiji_learn` is disabled when `TAIJI_READ_ONLY=1`.

## (c) Before/after `evaluate.py` numbers for retrieval changes

Any change affecting retrieval ranking (`taiji_vectordb.py` ask/feel logic,
RRF weights, heading boost, resonance gate, reranker threshold) must include:

```
Before: Recall@3=X, MRR=Y, nDCG@3=Z
After:  Recall@3=A, MRR=B, nDCG@3=C
```

Run `python evaluate.py --gate` before and after, and paste both outputs in
the PR. Metrics must not regress below the gate thresholds.

## (d) Zero outbound network calls or unapproved dependencies in core

Core Python files (`taiji_vectordb.py`, `thinker_mcp_server.py`,
`hardware_probe.py`, `evaluate.py`, `run_checks.py`, `test_server.py`) must not
perform HTTP requests, DNS lookups, or socket connections. New dependencies
require explicit approval.

## (e) Unmodified `run_checks.py` gate

`run_checks.py` is the single verification gate. Do not modify, skip, or
weaken it. All 7 steps must exit 0:

1. `evaluate.py --gate` — retrieval metrics
2. `test_server.py --verbose` — MCP contract test (11 cases)
3. `tests/test_semantic_rerank.py` — adaptive reranker
4. `tests/test_metamemory.py` — provenance, budget, dedup
5. `tests/test_compression.py` — gzip storage
6. `tests/test_chunker_invariants.py` — chunker invariants
7. `tests/test_rechunk_cache.py` — incremental rechunk cache

---

## Security

- Never use `pull_request_target` in CI workflows.
- Never auto-execute untrusted issue or PR text.
- Never hardcode a GitHub username in CODEOWNERS without asking the repo owner.
- Report vulnerabilities per `SECURITY.md`.

---

## License

MIT, 2026. See `LICENSE`.
