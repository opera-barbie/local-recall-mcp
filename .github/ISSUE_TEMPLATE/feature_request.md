---
name: Feature request
about: Suggest an idea for Taiji
title: "[FEATURE] "
labels: ["enhancement"]
---

## Is your feature request related to a problem?

A clear and concise description of the problem. Example: "I'm always
frustrated when [...]"

## Describe the solution you'd like

A clear and concise description of what you want to happen.

## Bounded toolset check

Taiji exposes exactly 4 MCP tools: `taiji_ask`, `taiji_learn`, `taiji_feel`,
`taiji_reload`. If your request adds a 5th public tool, explain why it cannot
be achieved through the existing 4 tools or via the Python API.

## Offline-first check

Does this feature require any outbound network call, external API key, or
cloud service? If yes, it cannot be added to core without a design review.

## Before/after evaluation

If this affects retrieval ranking, include:

```
Before: Recall@3=X, MRR=Y, nDCG@3=Z
After:  Recall@3=A, MRR=B, nDCG@3=C
```

Run `python evaluate.py --gate` before and after.

## Additional context

Add any other context, references, or examples here.
