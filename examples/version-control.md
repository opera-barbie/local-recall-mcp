# Version Control Best Practices

Notes on using Git effectively for software projects. Reference material for
the Taiji example corpus.

## Commit messages

Write clear, concise commit messages in the imperative mood:

```
Fix BM25 dirty flag rebuild on ask()
Add two-layer resonance gate to retrieval
```

## Branching strategy

Use feature branches for all work. Protect the `main` branch with required
status checks and code review. Never push directly to `main` without approval.

## .gitcipline

Keep build artifacts, secrets, local config, and personal data out of version
control via a strict `.gitignore`. Taiji excludes `data/`, `taiji_config.json`,
`PLAN.md`, `AGENTS.md`, and all `*.bak*` files from Git.
