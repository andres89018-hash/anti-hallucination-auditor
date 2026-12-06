# AGENTS.md

- **Stack**: Python >=3.10, stdlib only (0 external deps), Apache-2.0 (`Andrés Valero`, `2026`).
- **Layout**: `src/ahaudit/` (`auditor.py`, `prompt.py`, `cli.py`), `tests/test_auditor.py`, `.github/workflows/ci.yml`.
- **CLI**: `ahaudit <file> [--stdin] [--json] [--report out.md] [--rules rules.json] [--prompt-only] [--fail-above N]` | `ahaudit scan-dir <dir> [--ext .md,.txt] [--json] [--report out.md] [--rules rules.json] [--fail-above N]`.
- **Tests**: `PYTHONPATH=src python -m unittest discover -s tests -v`
- **Rules**: Keep 0 external dependencies; exit codes `0` pass, `1` bad input/rules, `2` threshold exceeded.
