# Software Architecture Notes

This document outlines key principles for designing maintainable software
systems. These notes are neutral reference material used by Taiji's example
corpus.

## Single responsibility

Each module or class should have one reason to change. In Taiji, `taiji_vectordb.py`
is the canonical store for the `TaijiVectorDB` class, and the MCP server only
imports from it without duplicating logic.

## Bounded toolsets

Expose a minimal, well-defined set of tools rather than a kitchen-sink API.
Taiji exposes exactly four MCP tools: `taiji_ask`, `taiji_learn`, `taiji_feel`,
and `taiji_reload`. Internal methods (`reconstruct`, `prototype`, `config`)
are not exposed over MCP.

## Additive change

Never break existing contracts. Deprecate old behavior before removing it.
Taiji keeps legacy API methods (`learn`, `ask`, `feel`, `reconstruct`)
working alongside new features.

## Stateless by default

The MCP server is stateless per request; state is carried as opaque handles
or stored in the local data directory. Logs go to stderr; stdout is reserved
for the JSON-RPC transport.
