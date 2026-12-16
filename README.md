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

> **P4 optional**: `taiji_ask(expand_links=True)` menambah konteks 1-hop `[[wikilink]]`/slug dari seed `MATCH_FOUND` (default OFF via `TAIJI_EXPAND_LINKS`; fail-safe anti-zombie, fan-effect, anti-query-drift, budget `max_chars × 0.30`; hasil ekspansi di tail dengan `expanded_from`).

---

## Architecture & Origin

**David Bohm's Implicate/Explicate Order** — every fold (vector) contains the whole; the explicate (cosine f0) unfolds from the implicate (deep Poincaré folds).  

**Poincaré ball hyperbolic folding** — vectors live on a bounded ball (`max_norm=0.98`); bidirectional resonance measures symmetry of query↔doc unfoldings. Low resonance = symmetric = better match.  

**Holographic resonance gate** — two-layer status prevents hallucination: query must have strong lexical+geometric agreement (`score≥0.020`) AND low resonance (`≤0.78`) to be `MATCH_FOUND`.  

Internal engine files retain `taiji_*` names for stability; public brand is **local-recall-mcp**.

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