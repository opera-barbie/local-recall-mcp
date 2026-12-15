# Changelog

All notable changes to local-recall-mcp are documented in this file.

## [v0.1.0] — Initial clean release (2026-12-16)

### Added

- **Core vector DB** (`taiji_vectordb.py`): single-source-of-truth
  `TaijiVectorDB` class with persistent JSON/NumPy storage, atomic writes,
  dim migration via deterministic JL projection (`taiji-jl-v1` seed), and
  legacy `(N, dim)` → `(N, 2, dim)` upgrade path.
- **MCP server** (`thinker_mcp_server.py`): exactly 4 bounded tools
  (`taiji_ask`, `taiji_learn`, `taiji_feel`, `taiji_reload`), strict input
  validation, `isError` recovery messages, read-only mode via
  `TAIJI_READ_ONLY`, stdout-clean JSON-RPC transport.
- **Hardware probe** (`hardware_probe.py`): auto-generates
  `taiji_config.json` on first run (brand-new-out-of-box), dim/depth tuned to
  local CPU/RAM. No sample config file required.
- **Evaluation** (`evaluate.py`): Recall@k, MRR, nDCG@k on golden sets, with
  `--gate` exit-code enforcement.
- **Verification gate** (`run_checks.py`): 7-step check, exit 0 required.
- **Contract test** (`test_server.py`): 11-case JSON-RPC MCP test including
  bounded toolset, invalid input errors, stdout cleanliness, read-only mode.
- **Adaptive semantic reranker** (Fase 4): fastembed on-demand reranking of
  the shortlist when BM25 is weak (`bm25_max < 7.5`), graceful degradation.
- **Metamemory** (Fase 5): `created_at`/`kind` provenance, token budget
  (`max_chars` / `TAIJI_MAX_CHARS`), near-duplicate dedup (simhash-64), batch
  triage (`taiji_feel(queries=[...])`, max 10).
- **Examples** (`examples/`): 8 neutral sample markdown docs +
  `examples/golden_set.example.jsonl` for fresh-clone evaluation.
- **GitHub release assets**: `LICENSE` (MIT, 2026), `README.md`,
  `CONTRIBUTING.md`, `CHANGELOG.md`, `SECURITY.md`, issue/PR templates, CI
  workflow (`push` + `pull_request`, never `pull_request_target`).

### Verified benchmarks (v0.1.0)

| Metric | Value |
|--------|-------|
| Recall@3 | 0.7750 |
| MRR | 0.7833 |
| nDCG@3 | 0.7192 |

### Excluded from this release (kept locally)

`PLAN.md`, `AGENTS.md`, `taiji_config.json`, `ingest_manifest.json`,
`ingest_ignore.txt`, `data/`, `data_bak_*/`, `docs/`, private golden sets,
`*.bak*`, `*.log`, `*.out`, experimental scratch scripts.

## [Unreleased]

None.
