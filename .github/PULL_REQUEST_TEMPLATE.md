---
name: Pull request
about: Propose a change to Taiji
title: "[PR] "
---

## Summary

Brief description of the change and why it is needed.

## Related issue

Links to issue, if any.

## Change type

- [ ] Bug fix
- [ ] Feature
- [ ] Refactor (no behavior change)
- [ ] Docs
- [ ] CI / workflow
- [ ] Security

## Tests

- [ ] `python run_checks.py` exits 0 (all 7 steps)
- [ ] `python evaluate.py --gate` passes before and after (if retrieval changed)
- [ ] New or updated tests included
- [ ] MCP contract test (11 cases) still passes

## Retrieval metrics (if applicable)

```
Before: Recall@3=X, MRR=Y, nDCG@3=Z
After:  Recall@3=A, MRR=B, nDCG@3=C
```

## Security checklist

- [ ] No `pull_request_target` used in CI
- [ ] No auto-execution of untrusted issue/PR text
- [ ] No hardcoded GitHub usernames in CODEOWNERS
- [ ] No secrets, tokens, or personal data added
- [ ] No outbound network calls added to core code
- [ ] Static security check (bandit/AST scan) passes

## `run_checks.py` gate

- [ ] `run_checks.py` is unmodified
- [ ] All 7 steps exit 0

## Additional context

Add screenshots, logs (stderr only), or other context here.
