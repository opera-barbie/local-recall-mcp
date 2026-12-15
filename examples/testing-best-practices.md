# Testing Best Practices

Guidelines for writing and maintaining tests. Used as neutral reference content
in the Taiji example corpus.

## Test pyramid

- Unit tests: fast, isolated, many.
- Integration tests: exercise component interactions, fewer.
- End-to-end tests: validate critical user flows, fewest.

## Taiji test gates

`python run_checks.py` runs seven verification steps:
1. `evaluate.py --gate` — retrieval metrics gate
2. `test_server.py --verbose` — MCP contract test (11 cases)
3. `tests/test_semantic_rerank.py` — adaptive reranker
4. `tests/test_metamemory.py` — provenance, budget, dedup
5. `tests/test_compression.py` — gzip storage
6. `tests/test_chunker_invariants.py` — chunker invariant checks
7. `tests/test_rechunk_cache.py` — incremental rechunk cache

All steps must exit 0 before a change is considered complete.

## Deterministic tests

Tests must produce the same result on repeated runs. Taiji uses deterministic
seeding (`crc32`) for vector generation and avoids Python's randomized `hash()`.
