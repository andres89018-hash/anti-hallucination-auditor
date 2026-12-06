# `anti-hallucination-auditor` (`ahaudit`)

Lightweight Python CLI & agentic gate that flags unsourced high-risk claims and hallucination patterns in AI-generated text. Zero external dependencies, zero API keys required.

## Why It Exists

LLMs sound equally confident when citing verified data and when inventing percentages, dates, URLs, quotes, or legal references. `ahaudit` gives humans and AI agents a fast pre-flight check before publishing reports, pitches, docs, or code summaries.

## Install

```sh
pip install -e .
# or run without global install:
uvx --from . ahaudit --help
```

## Usage

```sh
# 1. Audit a file (human-readable table + risk score)
ahaudit draft.md

# 2. Audit from stdin as JSON (for AI agents & CI gates)
cat draft.md | ahaudit --stdin --json

# 3. Fail pipeline if risk_score exceeds threshold (exit code 2)
ahaudit draft.md --json --fail-above 39

# 4. Generate a ready-to-paste LLM verification prompt (PB-004)
ahaudit draft.md --prompt-only
```

## Two Audit Modes

| Mode | Requires API Key | Output | Best For |
|---|---|---|---|
| **Offline Deterministic** *(default)* | No | `HECHO_CON_FUENTE` / `INFERENCIA` / `SUPOSICION_SIN_FUENTE`, signals, `risk_score` (`0-100`) | Fast local/CI/agent pre-flight checks |
| **LLM Prompt** (`--prompt-only`) | No (outputs prompt) | Structured PB-004 verification prompt ready for any model | Deep semantic review & rewrite with `[DATO PENDIENTE: ...]` |

## Risk Signals Detected Offline

- `numeric_metric`: percentages, currency values, large counts, performance units (`ms`, `GB`, `x`)
- `date_or_year`: explicit years (`19xx`/`20xx`) and calendar dates
- `url_or_path`: HTTP/HTTPS URLs and repo paths (`src/...`, `/api/...`)
- `direct_quote`: quoted text blocks (`"..."`, `«...»`)
- `authority_or_study`: references to studies, papers, laws, articles, ISO standards, or research firms
- `absolute_superlative`: unhedged absolutes (`100%`, `always`, `never`, `guaranteed`, `siempre`, `nunca`)

## Exit Codes

| Code | Meaning |
|---|---|
| `0` | Audit completed (and `risk_score <= --fail-above`, if set) |
| `1` | Input file missing or invalid CLI arguments |
| `2` | `risk_score > --fail-above` threshold exceeded |

## Run Tests

```sh
PYTHONPATH=src python -m unittest discover -s tests -v
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
