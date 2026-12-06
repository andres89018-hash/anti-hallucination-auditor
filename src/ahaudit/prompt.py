"""PB-004 verification prompt generator for optional LLM audit passes."""

from __future__ import annotations

_BASE_PROMPT = """Actúa como auditor anti-alucinación. Revisa el borrador y aplica estas reglas:
1. Extrae todas las afirmaciones verificables (cifras, fechas, nombres, URLs, citas textuales, comandos, leyes o estudios).
2. Clasifica cada una en una tabla: | Afirmación | Categoría (HECHO_CON_FUENTE / INFERENCIA / SUPOSICION_SIN_FUENTE) | Fuente real en esta sesión | Acción |.
3. Todo lo que no tenga fuente confirmada en esta sesión NO puede ir como HECHO_CON_FUENTE.
4. Reescribe el borrador eliminando el tono de certeza en las suposiciones y usando [DATO PENDIENTE: qué falta y cómo obtenerlo] donde falte evidencia.
5. Cierra con un bloque "Base de verificación" (verificado contra, pendiente de verificar, nivel de confianza: alto/medio/bajo)."""


def build_audit_prompt(draft_text: str | None = None) -> str:
    """Return the PB-004 anti-hallucination audit prompt, optionally embedding draft text."""
    cleaned = (draft_text or "").strip()
    if not cleaned:
        return _BASE_PROMPT
    return f"{_BASE_PROMPT}\n\nBorrador a auditar:\n---\n{cleaned}\n---"
