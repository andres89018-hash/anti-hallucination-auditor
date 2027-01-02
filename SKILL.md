---
name: ahaudit
description: "ES: Compuerta determinista anti-alucinación para agentes de IA: verifica cifras, citas y enlaces locales contra fuentes reales (--sources), audita trazas RAG JSONL y redacta afirmaciones sin respaldo antes de entregar. EN: Deterministic anti-hallucination gate for AI agents: cross-checks numbers, citations, and local links against reference corpora, audits RAG JSONL traces, and redacts unverified claims."
---

# ahaudit (anti-hallucination gate)

Python stdlib only, no network, no API keys. Do not self-review prose: run the tool.

## Agent Workflow

1. Before delivering reports, pitches, docs, or RAG outputs, save the draft to a file.
2. Run:
   `python "<SKILL_DIR>/run.py" <draft.md> --sources <truth_dir> --check-links --json`
3. RAG traces: `python "<SKILL_DIR>/run.py" trace-jsonl traces.jsonl --min-grounding 80 --fail-above 40 --json`
4. Unsupported claims: add `--redact-out draft-redacted.md` (wraps them in `[NEEDS_VERIFICATION: ...]`).
5. Exit code 2 means the gate failed: fix or remove flagged claims (NUMERICAL_DRIFT, PHANTOM_CITATION, DEAD_LOCAL_REFERENCE, unsourced claims), then re-run until exit 0.
6. Folders: `scan-dir <dir> --ext .md,.txt --fail-above 39`.

## Limits

Only exact lexical/numeric contrast against the `--sources` you provide. Without `--sources` it cannot verify open-world truth.
