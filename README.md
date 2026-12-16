# local-recall-mcp

Local-first, zero-GPU memory MCP server for AI agents — hybrid BM25, Poincaré hyperbolic folding, and Bohm's Implicate Order.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![MCP](https://img.shields.io/badge/MCP-compatible-green.svg)](https://modelcontextprotocol.io/)

---

## Why local-recall-mcp?

- **100% local CPU-only** — zero external API calls, zero network, zero GPU required. Runs entirely on your machine.
- **Hybrid retrieval** — BM25×2 + Poincaré cosine (L2-normalized explicate) + on-demand multilingual semantic reranker (fastembed) when lexical signal is weak.
- **2-layer anti-hallucination gate** — `MATCH_FOUND` / `LOW_CONFIDENCE` / `NO_CONFIDENT_MATCH` status on every query, so agents know when to trust vs. fall back.

---

## 3-Minute Quickstart

```bash
# 1. Install
pip install -e .

# 2. Generate config (auto on first run — dim/depth tuned to your machine)
python hardware_probe.py

# 3. Index your first doc (optional smoke test)
python -c "from taiji_vectordb import TaijiVectorDB; db=TaijiVectorDB(); db.learn('hello local recall'); print(f'Indexed {len(db.texts)} docs')"
```

### MCP Client Config

**OpenCode** (`~\.\config\opencode\opencode.json`):
```json
{
  "mcpServers": {
    "local-recall-mcp": {
      "command": "python",
      "args": ["<LOCAL_RECALL_MCP_DIR>/thinker_mcp_server.py"],
      "env": { "TAIJI_READ_ONLY": "0", "TAIJI_MAX_CHARS": "4500" }
    }
  }
}
```

**Claude Desktop** (`claude_desktop_config.json`):
```json
{
  "mcpServers": {
    "local-recall-mcp": {
      "command": "python",
      "args": ["<LOCAL_RECALL_MCP_DIR>/thinker_mcp_server.py"],
      "env": { "TAIJI_READ_ONLY": "0", "TAIJI_MAX_CHARS": "4500" }
    }
  }
}
```

**Cursor** (`.cursor/mcp.json`):
```json
{
  "mcpServers": {
    "local-recall-mcp": {
      "command": "python",
      "args": ["<LOCAL_RECALL_MCP_DIR>/thinker_mcp_server.py"]
    }
  }
}
```

> **Note**: Set `TAIJI_READ_ONLY=1` to disable writes (query-only mode). Replace `<LOCAL_RECALL_MCP_DIR>` with the absolute path to this repo on your machine.

---

## 5 Bounded MCP Tools

| Tool | Input | Output | Status Rules |
|------|-------|--------|--------------|
| `taiji_ask` | `query` (str), `top_k` (1-20), `feel_threshold` (0-1), `max_chars`, `expand_links` (bool, opt-in) | `status`, `next_action`, `results[]` with `text`, `score`, `resonance`, `feel_score`, `created_at`, `kind`, `age_days`, `metadata` | `MATCH_FOUND` (resonance≤0.78 & score≥0.020) → cite & answer; `LOW_CONFIDENCE` (0.78<res≤0.83 or 0.018≤score<0.020) → hint only, verify source; `NO_CONFIDENT_MATCH` (res>0.83 or score<0.018) → DO NOT use chunks, fall back |
| `taiji_feel` | `text` (str) or `queries` (str[], max 10) | `feel_score` / per-query `status` + `feel_score` | Same thresholds as `taiji_ask`; lightweight existence check without chunk text |
| `taiji_learn` | `text` (str), `metadata` (dict with `slug`, `kind`, `pinned`, `ephemeral`) | `stored`, `n`, `dim` | Auto-stamps `created_at` (UTC ISO-8601) & `kind` (`doc`/`note`/`solution`); lifecycle: `doc`/`solution` = **immortal canon** (never pruned), `note` = prunable unless `pinned: true`; optional `pinned`/`ephemeral` flags; disabled when `TAIJI_READ_ONLY=1` |
| `taiji_reload` | — | `reloaded`, `n`, `dim` | Reload index from `TAIJI_DATA_DIR` into RAM after external ingest |
| `taiji_prune` | `min_forget_score` (float ≥ 0), `limit` (1-200), `dry_run` (bool, default `true`) | `dry_run`, `min_keep_effective`, `active_before`/`active_after`, `protected`, `candidates_total`, `selected`, `marked`, `items[]`, `ref_dt` | **P3 housekeeping (reversible)**: marks least-valuable active chunks `deprecated` via an **activity-relative clock** (a dormant vault never mass-forgets). **Immortal canon never touched**: `pinned=true`, `kind=doc`/`solution` (unless `ephemeral`), `usage ≥ 3` — only unused `note`/`ephemeral` working chunks are eligible; safety floor `min_keep` (default 50). `dry_run=true` preview works even under `TAIJI_READ_ONLY=1` |

> **P4 optional**: `taiji_ask(expand_links=True)` adds 1-hop context `[[wikilink]]`/slug from `MATCH_FOUND` seed (default OFF via `TAIJI_EXPAND_LINKS`; fail-safe anti-zombie, fan-effect, anti-query-drift, budget `max_chars × 0.30`; expansion results appended to tail with `expanded_from`).

---

## Architecture & Origin

**David Bohm's Implicate/Explicate Order** — every fold (vector) contains the whole; the explicate (cosine f0) unfolds from the implicate (deep Poincaré folds).  

**Poincaré ball hyperbolic folding** — vectors live on a bounded ball (`max_norm=0.98`); bidirectional resonance measures symmetry of query↔doc unfoldings. Low resonance = symmetric = better match.  

**Holographic resonance gate** — two-layer status prevents hallucination: query must have strong lexical+geometric agreement (`score≥0.020`) AND low resonance (`≤0.78`) to be `MATCH_FOUND`.  

Internal engine files retain `taiji_*` names for stability; public brand is **local-recall-mcp**.

---

## P1 Deterministic Freshness & Supersedes

**Goal**: Version-aware retrieval without breaking existing golden-set metrics. Off by default (`TAIJI_FRESHNESS_ALPHA=0.0`).

- **Metadata fields**: `status` (`active` | `deprecated`), `supersedes` (slug or list of slugs — normalized to `list[str]`).
- **Behavior**:
  - Chunks with `status=deprecated` are hidden from `taiji_ask` unless `include_superseded=True`.
  - Active chunks whose `supersedes` lists a slug suppress that older slug (and its `heading_path` variants) from results.
  - Legacy chunks without these fields are treated as `active` with empty `supersedes` — backward compatible.
- **Age decay** (opt-in): Combined score `÷= (1 + alpha × age_days)` where `alpha = TAIJI_FRESHNESS_ALPHA` (env > config > 0.0). Default 0.0 preserves golden set.
- **Query parameter**: `taiji_ask(include_superseded=True)` shows deprecated + superseded chunks for audit/rollback.

---

## P2 Dual-Space Poincaré–Lorentz Fusion

**Goal**: Optional hyperbolic geometry branch in RRF fusion. Off by default (`TAIJI_HYP_FUSION_WEIGHT=0.0` after ablation).

- **Explicate space**: Cosine on L2-normalized `f0` (Poincaré surface). Proven MRR 0.750 > Lorentz IP 0.683.
- **Implicate space**: Full Lorentz inner product on 2-vector `[f0, f_deep]` with radial-depth alignment.
- **Fusion**: Weighted RRF where `hyp_weight = TAIJI_HYP_FUSION_WEIGHT` blends hyperbolic score into Stage-1 RRF. Ablation showed no MRR gain → default 0.0.
- **Activation**: Set `TAIJI_HYP_FUSION_WEIGHT=0.15` (or via config) to enable; debug logs expose `hyp_score` when `TAIJI_DEBUG=1`.

---

## Fase 6.5 Epistemic & Anti-DoS Hardening

**Goal**: Production-grade safety without changing the 5-tool MCP contract.

### Transitive Supersedes + Cycle Guard
- `supersedes` chains resolved transitively (A→B→C = A suppresses C).
- **Cycle guard**: BFS with visited-set detects mutual suppression (A→B, B→A) and disables suppress from that cycle.
- **Granularity**: `slug#heading_path` (lowercased) — multiple headings under same slug tracked independently.

### Origin Authority Tier
- **`vault`** (default for ingest/legacy): canonical knowledge, **cannot be suppressed by agent chunks**.
- **`agent`** (default for `taiji_learn` writes): agent-authored notes; **cannot suppress `vault` chunks**.
- Exposed in `taiji_ask` results as `origin` field for traceability.

### Gibberish Early-Reject (Anti-DoS on fastembed)
- Query with `< 2` alphanumeric chars **or** `bm25_max ≤ 0.0` AND `cos_max < 0.05` → skips fastembed ONNX reranker entirely.
- Prevents malicious/empty queries from burning CPU on semantic model.

### Text Normalization Hygiene
- `_norm_text`: NFKC normalization + zero-width character strip before slug matching & tokenization.
- Prevents Unicode confusion attacks on `supersedes`/`slug` resolution.

### Link Hardening (P4)
- `_extract_links` rejects path traversal: `..`, leading `/`, leading `\`.
- Relative markdown links only; absolute URLs, `mailto:`, anchors skipped.

### Server-Side Guards
| Guard | Env Default | Behavior |
|-------|-------------|----------|
| Query length cap | `TAIJI_MAX_QUERY_CHARS=2000` | `taiji_ask` / `taiji_feel` reject longer queries with `ToolError` |
| Rate limit | `TAIJI_RATE_LIMIT_PER_MIN=120` | Per-process, 60s sliding window; `0` = off |
| Duplicate-query loop | `TAIJI_DUPLICATE_LOOP_LIMIT=10` / 5s | Same query ≥10 times in 5s → `ToolError` |
| `allow_pickle=False` | `np.load` default | Legacy `word_vecs.npz` object array falls back to `allow_pickle=True` |

All guard violations raise `ValueError` in DB → mapped to structured `ToolError` by server (proper `isError` transport).

---

## Key Environment Variables

| Variable | Default | Purpose |
|----------|---------|---------|
| `TAIJI_DATA_DIR` | `<script_dir>/data` | Texts/metas/vectors storage |
| `TAIJI_READ_ONLY` | `0` | `1`/`true`/`yes` disables writes |
| `TAIJI_MAX_CHARS` | `4500` | Total char budget across chunks |
| `TAIJI_SEMANTIC` | `auto` | `off`/`0` disables reranker |
| `TAIJI_EMBEDDING` | `auto` | `hash`/`fastembed`/`auto` |
| `TAIJI_EMBEDDING_MODEL` | `paraphrase-multilingual-MiniLM-L12-v2` | fastembed model |
| `TAIJI_COMPRESS` | `auto` | gzip storage threshold |
| `TAIJI_FRESHNESS_ALPHA` | `0.0` | P1 age decay (OFF by default) |
| `TAIJI_HYP_FUSION_WEIGHT` | `0.0` | P2 hyperbolic branch weight (OFF by default) |
| `TAIJI_USAGE_BOOST_ALPHA` | `0.0` | P3 usage boost (OFF by default) |
| `TAIJI_FORGET_BETA` | `1.0` | P3 forget score value factor |
| `TAIJI_MIN_FORGET_SCORE` | `5.0` | P3 prune threshold |
| `TAIJI_ACCESS_FLUSH_EVERY` | `0` | P3 usage flush interval (0=OFF) |
| `TAIJI_PROTECT_USAGE_MIN` | `3` | P3 immortal core threshold |
| `TAIJI_EXPAND_LINKS` | `false` | P4 1-hop expansion (OFF by default) |
| `TAIJI_EXPAND_MAX_NEIGHBORS` | `2` | P4 max neighbors per seed |
| `TAIJI_EXPAND_MIN_COS` | `0.10` | P4 neighbor relevance threshold |
| `TAIJI_EXPAND_BUDGET_RATIO` | `0.30` | P4 expansion budget ratio |
| `TAIJI_MAX_QUERY_CHARS` | `2000` | Fase 6.5 query length cap |
| `TAIJI_RATE_LIMIT_PER_MIN` | `120` | Fase 6.5 rate limit (0=OFF) |
| `TAIJI_DUPLICATE_LOOP_LIMIT` | `10` | Fase 6.5 duplicate query guard (0=OFF) |
| `TAIJI_TOP_K` | `5` | Default `top_k` for `taiji_ask` |
| `TAIJI_DEBUG` | `off` | `1`/`true`/`yes` enables debug logs |

---

## Security

- Offline-first: zero outbound network calls in core.
- No auto-execution of untrusted issue/PR text.
- `TAIJI_READ_ONLY=1` guarantees write-disabled operation.

See [`SECURITY.md`](SECURITY.md) for vulnerability reporting.

---

## License

MIT — see [`LICENSE`](LICENSE).  
Repository: https://github.com/opera-barbie/local-recall-mcp