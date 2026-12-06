# AGENTS.md — `anti-hallucination-auditor`

## Spec
| Key | Value |
|---|---|
| Package | `anti-hallucination-auditor` (`ahaudit`), Python `>=3.10`, 0 external deps |
| License | `Apache-2.0` (`Andrés Valero`, `2026`) |
| Modes | Offline deterministic audit (`audit_text`) + LLM prompt (`--prompt-only`) |

## Files
| Path | Role |
|---|---|
| `pyproject.toml` | PEP 621 config, script `ahaudit = "ahaudit.cli:main"` |
| `src/ahaudit/auditor.py` | Claim extraction, signals, `HECHO_CON_FUENTE` / `INFERENCIA` / `SUPOSICION_SIN_FUENTE`, `risk_score` |
| `src/ahaudit/prompt.py` | `build_audit_prompt()` (PB-004 prompt generator) |
| `src/ahaudit/cli.py` | CLI flags: `<file>`, `--stdin`, `--json`, `--prompt-only`, `--fail-above <0-100>` |
| `tests/test_auditor.py` | `unittest` suite (engine + CLI) |

## CLI Contract
```sh
ahaudit draft.md --json
cat draft.md | ahaudit --stdin --json --fail-above 39
ahaudit draft.md --prompt-only
```
*(Binary name: `ahaudit`. Exit codes: `0` pass, `1` bad file/args, `2` `risk_score > --fail-above`.)*

## Test Command
```sh
PYTHONPATH=src python -m unittest discover -s tests -v
```
