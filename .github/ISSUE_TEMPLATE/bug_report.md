---
name: Bug report
about: Create a report to help improve Taiji
title: "[BUG] "
labels: ["bug"]
---

## Describe the bug

A clear and concise description of what the bug is.

## To reproduce

Steps to reproduce the behavior:

1. Run `python ...` with ...
2. Call `taiji_ask` with query "..." and top_k ...
3. Observe error / incorrect result

## Expected behavior

What you expected to happen.

## Actual behavior

What actually happened. Include error messages, stack traces, or MCP response
payloads.

## Environment

- OS: [e.g. Windows 11, macOS, Linux]
- Python version: [e.g. 3.11]
- Taiji version: [e.g. v0.1.0]
- `taiji_config.json` dim/depth: [e.g. dim=128, depth=8]
- `TAIJI_READ_ONLY`: [0/1]
- `TAIJI_SEMANTIC`: [auto/off]

## MCP client (if applicable)

- Client: [e.g. OpenCode, Claude Desktop]
- Transport: stdio

## Security checklist

- [ ] This does **not** involve a security vulnerability (if it does, see
  SECURITY.md and do not post publicly)
- [ ] No secrets or personal data are included in this report
- [ ] No untrusted issue/PR text is being auto-executed

## Additional context

Add any other context, logs (stderr only), or screenshots here.
