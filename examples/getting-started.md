# Getting Started with Taiji

Taiji is a local-first, offline-capable memory retrieval MCP server. It indexes
text chunks into dense vectors and provides hybrid search (BM25 + cosine) with
an optional semantic reranker and a two-layer resonance gate for
anti-hallucination.

## What Taiji is

- A Model Context Protocol (MCP) server exposing four bounded tools:
  `taiji_ask`, `taiji_learn`, `taiji_feel`, `taiji_reload`.
- A retrieval layer over a local JSON/NumPy vector store.
- Designed to run CPU-only, with no outbound network calls in the core.

## What Taiji is not

- It is not a source of truth for personal facts, preferences, or decisions.
  That role belongs to gbrain (the SSOT for user memory).
- It is not a general-purpose LLM or chatbot.
- It does not require API keys, embeddings services, or cloud access.

## Quick start

```bash
pip install -e .
python hardware_probe.py   # generates taiji_config.json automatically
python run_checks.py       # verification gate, must exit 0
```

Then connect your MCP client (OpenCode or Claude Desktop) using the client
configs documented in this README.
