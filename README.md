# `anti-hallucination-auditor` (`ahaudit`)

Lightweight Python CLI & agentic gate that flags unsourced high-risk claims and hallucination patterns in AI-generated text, single files, or entire repositories/vaults. Zero external dependencies, zero API keys required.

## Install

```sh
pip install -e .
# or run without global install:
PYTHONPATH=src python -m ahaudit.cli --help
```

## Usage

```sh
# 1. Audit a single file (human-readable table + risk score)
ahaudit draft.md

# 2. Batch-scan a folder / repo / vault
ahaudit scan-dir ./docs --ext .md,.txt --report audit-report.md

# 3. Batch-scan as JSON with CI gate (exit code 2 if max_risk_score > 39)
ahaudit scan-dir ./docs --ext .md,.txt --json --fail-above 39

# 4. Use custom/disabled rules via JSON
ahaudit scan-dir ./docs --rules rules.json --report audit-report.md

# 5. Audit from stdin as JSON (for AI agents)
cat draft.md | ahaudit --stdin --json

# 6. Generate a ready-to-paste LLM verification prompt
ahaudit draft.md --prompt-only

# 7. Verify metrics & citations against a reference corpus (v2.0.0)
ahaudit draft.md --sources ./evidence --sources metrics.json --json

# 8. Wrap high/critical unverified claims in [NEEDS_VERIFICATION: ...]
ahaudit draft.md --redact-out draft-redacted.md

# 9. Record and apply a baseline to suppress known findings
ahaudit draft.md --write-baseline baseline.json
ahaudit draft.md --baseline baseline.json --fail-above 0
```

## RAG traces & links (v2.2.0)

```bash
ahaudit trace-jsonl traces.jsonl --min-grounding 80 --fail-above 40 [--json] [--report out.md]
ahaudit draft.md --check-links   # also on scan-dir; reports DEAD_LOCAL_REFERENCE
```

Trace lines: `{"id"?, "query"?, "context": str|[str], "answer": str}`. Detects `NUMERICAL_DRIFT` and `PHANTOM_CITATION` and computes `grounding_coverage` (0-100). Exit 2 if mean coverage < `--min-grounding` or max risk > `--fail-above`.

## Custom Rules (`--rules rules.json`)

```json
{
  "signals": [
    { "name": "internal_codename", "pattern": "\\bProject\\s+Apollo\\b", "weight": 25 }
  ],
  "disable_signals": ["date_or_year"],
  "source_patterns": ["\\(verified\\s+by\\s+QA\\)"]
}
```

## Exit Codes

| Code | Meaning |
|---|---|
| `0` | Audit completed (and risk score within `--fail-above`, if set) |
| `1` | Missing file/directory, invalid rules JSON/regex, or invalid CLI arguments |
| `2` | `risk_score` (or `max_risk_score` in `scan-dir`) exceeds `--fail-above` |

## Run Tests

```sh
PYTHONPATH=src python -m unittest discover -s tests -v
```

## License

Apache License 2.0 — Copyright 2026 Andrés Valero. See [LICENSE](LICENSE).
