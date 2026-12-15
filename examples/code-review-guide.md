# Code Review Guide

A lightweight checklist for reviewing code changes. Neutral reference material
for the Taiji example corpus.

## Before reviewing

- Confirm the change has a clear purpose and linked issue or PR.
- Verify tests exist and pass (`python run_checks.py` exit 0).
- Check that no secrets, personal data, or local config are added.

## Security checklist

- No hardcoded credentials or tokens.
- No `pull_request_target` in CI workflows.
- No auto-execution of untrusted issue or PR text.
- No hardcoded usernames in CODEOWNERS without asking the owner.

## Quality checklist

- Single responsibility per file or function.
- No duplicated logic (one source of truth).
- Errors logged to stderr, not stdout (stdout is MCP transport).
- Docstrings on all public tools and functions.
