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
- **Adaptive semantic reranker** (Fase 4): fastembed on-demand reranking of
  the shortlist when BM25 is weak (`bm25_max < 7.5`), graceful degradation.
- **Metamemory** (Fase 5): `created_at`/`kind` provenance, token budget
  (`max_chars` / `TAIJI_MAX_CHARS`), near-duplicate dedup (simhash-64), batch
  triage (`taiji_feel(queries=[...])`, max 10).
- **GitHub release assets**: `LICENSE` (MIT, 2026), `README.md`,
  `CONTRIBUTING.md`, `CHANGELOG.md`, `SECURITY.md`, issue/PR templates.

### Excluded from this release (kept locally)

`PLAN.md`, `AGENTS.md`, `taiji_config.json`, `ingest_manifest.json`,
`ingest_ignore.txt`, `data/`, `data_bak_*/`, `docs/`, private golden sets,
`*.bak*`, `*.log`, `*.out`, experimental scratch scripts.

## [Unreleased]

None.

## [v0.2.0] — 2026-12-16 (local-recall-mcp)

### Added — 5 Bounded MCP Tools (was 4)

- **`taiji_prune`** (P3): Retrieval-driven reconsolidation & adaptive forgetting.
  - Forget score = `delta_t^0.7 × 1/(1+usage) × 1/(1+beta×m)` with activity-relative corpus-head clock (dormant vault never mass-forgets).
  - **Immortal canon**: `pinned=true`, `kind=doc|solution` (unless `ephemeral=true`), `usage_count ≥ protect_usage_min` (default 3) — **never** pruned.
  - Safety floor: active count never drops below `prune_min_keep` (default 50).
  - Reversible: marks `status=deprecated`; `taiji_ask(include_superseded=True)` still shows them; clear status to restore.
  - `dry_run=True` (default) works under `TAIJI_READ_ONLY=1`; `dry_run=False` requires writable mode.
  - Periodic usage flush via `TAIJI_ACCESS_FLUSH_EVERY` (default 0 = OFF).

### Added — P1 Deterministic Freshness & Supersedes

- Metadata `status` (`active|deprecated`) + `supersedes` (slug/list → normalized `list[str]`).
- Age decay score `÷= (1 + alpha × age_days)` via `TAIJI_FRESHNESS_ALPHA` (default 0.0 = OFF, golden set preserved).
- `taiji_ask(include_superseded=True)` reveals deprecated + superseded chunks.
- Signature-guarded forwarding via `inspect.signature(DB.ask).parameters`.

### Added — P2 Dual-Space Poincaré–Lorentz Fusion

- Optional hyperbolic RRF branch: `TAIJI_HYP_FUSION_WEIGHT` (default 0.0 = OFF after ablation).
- Lorentz geodesic + radial-depth alignment on `[f0, f_deep]` 2-vector.
- Debug logs expose `hyp_score` when `TAIJI_DEBUG=1`.

### Added — P3 Immortal Canon & Adaptive Forgetting (taiji_prune)

- `forget_score` with `TAIJI_FORGET_BETA` (default 1.0), `TAIJI_MIN_FORGET_SCORE` (default 5.0).
- `TAIJI_USAGE_BOOST_ALPHA` (default 0.0 = OFF) — optional usage boost.
- Kind weights: `solution=1.0`, `note=0.5`, `doc=0.2`; slug bonus +0.2.
- Immortal canon: `pinned`, `kind=doc/solution` non-ephemeral, `usage≥3` — **never** touched.
- Reversible deprecation integrates with P1 `include_superseded`.

### Added — P4 Fail-Safe 1-Hop Subgraph Expansion (MemORAI)

- `_extract_links`: `[[wikilink|alias#heading]]` + relative `.md/.markdown/.mdx` → stem; `meta['links']` stored at ingest + on-the-fly legacy fallback.
- Opt-in via `expand_links` (env `TAIJI_EXPAND_LINKS`, default OFF).
- Expansion **only after** top-k primary selection **AND** top seed `MATCH_FOUND` (`resonance≤0.78 & score≥0.020`).
- 4 fail-safe guardrails:
  1. **Anti-zombie**: deprecated/superseded blocked unless `include_superseded=True`.
  2. **ACT-R fan effect**: candidate score = `combined × seed_score / len(links)` — hub/MOC pages naturally diluted.
  3. **Anti-query-drift**: neighbor must have `cos≥expand_min_cos` (default 0.10) OR `bm25>0` vs original query; 1 best chunk per target slug.
  4. **Budget+dedup**: append-only tail (never displaces primary); cap `min(remaining, max_chars×ratio)` (default 0.30); simhash hamming ≤ 3.
- Results appended with `expanded_from` provenance.
- Zero I/O, zero LLM API, 5-tool contract unchanged.

### Added — Fase 6.5 Epistemic & Anti-DoS Hardening

- **Transitive supersedes + cycle guard**: BFS with visited-set; `slug#heading_path` granularity; mutual suppression disabled.
- **Origin authority tier**: `vault` (default ingest/legacy) > `agent` (default `taiji_learn`); agent cannot suppress vault; exposed in results.
- **Gibberish early-reject**: `<2 alnum` OR `bm25_max≤0 & cos_max<0.05` → skips fastembed ONNX (anti-DoS).
- **NFKC + zero-width strip** in `_norm_text` before slug/token matching.
- **P4 link hardening**: `_extract_links` rejects `..`, leading `/`, `\`.
- **Server query cap**: `TAIJI_MAX_QUERY_CHARS=2000` on `taiji_ask`/`taiji_feel`.
- **Rate limiter**: `TAIJI_RATE_LIMIT_PER_MIN=120`/min (0=off), per-process sliding window.
- **Duplicate-query loop guard**: `TAIJI_DUPLICATE_LOOP_LIMIT=10`/5s (0=off).
- **`allow_pickle=False`** default on `np.load`; legacy `word_vecs.npz` object array falls back to `allow_pickle=True`.
- All violations raise `ValueError` in DB → mapped to structured `ToolError` by server.
- **Zero breaking changes**: 5-tool MCP contract unchanged; `TAIJI_READ_ONLY=1` preserved; golden MRR 0.7667 maintained.

### Changed

- `taiji_learn` now defaults `metadata.origin="agent"` unless caller sets explicitly (Fase 6.5).
- `taiji_ask`/`taiji_feel` enforce `TAIJI_MAX_QUERY_CHARS=2000` server-side.
- `taiji_ask` signature now includes `expand_links` param with validation (P4).
- `taiji_prune` exposes `origin` field in returned items for traceability.
- Default config: `dim=256`, `depth=12`, `top_k=5`, `use_lorentz_ip=true`.

### Verified

- Golden set (20 queries): Recall@3=0.7250, MRR=0.7667, nDCG@3=0.6942 (delta +0.0000 vs baseline).
- `run_checks.py`: **7/7 gates passed** (metric gate, MCP contract 11 cases, adaptive reranker, metamemory, gzip storage, chunker invariant, rechunk v4 cache).
- Unit tests: **18/18 passed** (including `TestP4SubgraphExpansion` 3 tests, `TestF65Hardening` 3 tests).
- Privacy scan: 0 hits.
- `py_compile`: clean.
