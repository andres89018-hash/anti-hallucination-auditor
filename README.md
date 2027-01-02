# anti-hallucination-auditor (`ahaudit`)

**Agent Skill + Compuerta Determinista Anti-Alucinación (`Claude Code · Codex · Antigravity · Cursor · GitHub Actions` · Python 3.10+ · 0 Dependencias)**

**ES:** Skill para agentes de IA respaldada por un motor Python stdlib determinista. **EN:** AI agent skill backed by a deterministic stdlib Python engine (v2.2.0).

## Por qué / Why

Un LLM que "revisa su propia prosa" tiende a racionalizar sus alucinaciones. `ahaudit` (vía `run.py`) es externo y determinista: compara cifras exactas, citas, enlaces y tokens del corpus, siempre con el mismo resultado.
An LLM self-reviewing its own text rationalizes its hallucinations. `ahaudit` checks exact numbers, citations, links, and corpus tokens deterministically.

## Instalación / Install

```sh
# Claude Code
/plugin marketplace add andres89018-hash/anti-hallucination-auditor
# Codex / Antigravity (project skill)
git clone https://github.com/andres89018-hash/anti-hallucination-auditor .agents/skills/ahaudit-src
# Cursor: copy .cursor/rules/ahaudit.mdc into your project
# GitHub Actions: uses: andres89018-hash/anti-hallucination-auditor@main  (see action.yml)
# CLI without install
python run.py --help
```

Prompts naturales / natural prompts:
- "Antes de entregar, verifica este informe con ahaudit contra ./evidence."
- "Run ahaudit on draft.md with --sources ./data and fix every flagged claim."

## Uso / Usage

```sh
python run.py draft.md --sources ./evidence --check-links --json
python run.py draft.md --redact-out draft-redacted.md
python run.py scan-dir ./docs --ext .md,.txt --fail-above 39
python run.py trace-jsonl traces.jsonl --min-grounding 80 --fail-above 40
python run.py draft.md --write-baseline baseline.json
```

Exit codes: `0` OK, `1` invalid input/arguments, `2` gate failed (risk above `--fail-above`, or strict-source).

## Alcance y Veracidad Técnica

**Qué verifica con exactitud determinista**
- Contraste léxico/numérico exacto contra `--sources`.
- Citas fantasma (`PHANTOM_CITATION`) y deriva numérica (`NUMERICAL_DRIFT`).
- Enlaces locales rotos con `--check-links` (`DEAD_LOCAL_REFERENCE`).
- Trazas RAG JSONL con `trace-jsonl`, a $0.

**Límites honestos**
- No consulta internet.
- No verifica verdad enciclopédica abierta si no le pasas `--sources`.
- No entiende semántica: una paráfrasis sin cifras ni citas exactas no se contrasta.

## Tests

```sh
python -m unittest discover -s tests
```

## Custom rules

`--rules rules.json` accepts `signals`, `disable_signals`, and `source_patterns`.

## License

Apache License 2.0. Copyright 2026 Andrés Valero. See [LICENSE](LICENSE).
