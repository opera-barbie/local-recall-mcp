# Project Structure

Overview of the Taiji repository layout. Neutral reference content for the
example corpus.

## Top-level layout

```
C:\Thinker\
├── taiji_vectordb.py        # Canonical vector DB (single source of truth)
├── thinker_mcp_server.py    # MCP server (4 bounded tools)
├── hardware_probe.py        # Auto-generates taiji_config.json on first run
├── evaluate.py              # Retrieval evaluation (recall, MRR, nDCG)
├── run_checks.py            # Verification gate (7 steps, exit 0 required)
├── test_server.py           # MCP contract test
├── pyproject.toml           # Project metadata + dependencies
├── .gitignore               # Strict allowlist for GitHub release
├── LICENSE                  # MIT, 2026
├── README.md                # Public documentation
├── CONTRIBUTING.md          # Contribution guidelines
├── CHANGELOG.md             # Release notes
├── SECURITY.md              # Vulnerability reporting
├── examples/                # Neutral sample docs + example golden set
│   ├── getting-started.md
│   ├── *.md
│   └── golden_set.example.jsonl
├── tests/                   # Contract + unit tests (public ones only)
├── .github/
│   ├── workflows/ci.yml     # CI: push + pull_request (never pull_request_target)
│   ├── ISSUE_TEMPLATE/      # Bug report, feature request
│   └── PULL_REQUEST_TEMPLATE.md
└── data/                    # Local MCP data (excluded from Git)
```

## Excluded from Git

`PLAN.md`, `AGENTS.md`, `taiji_config.json`, `ingest_manifest.json`,
`ingest_ignore.txt`, `data/`, `data_bak_*/`, `docs/`, private golden sets,
`*.bak*`, `*.log`, `*.out`, `*.jsonl` (except `examples/golden_set.example.jsonl`),
`__pycache__/`, `.venv/`, `dist/`, `*.egg-info/`.
